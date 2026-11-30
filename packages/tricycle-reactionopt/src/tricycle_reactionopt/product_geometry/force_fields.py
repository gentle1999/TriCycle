"""Restrained UFF, MMFF94, and GFN-FF conformer optimization."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast, overload

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.geometry import (
    get_angles,
    get_angles_derivatives,
    get_dihedrals,
    get_dihedrals_derivatives,
)
from ase.optimize import BFGS, LBFGS
from gfnff import GFNFF
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem.rdForceFieldHelpers import (
    MMFFGetMoleculeForceField,
    MMFFGetMoleculeProperties,
    MMFFOptimizeMoleculeConfs,
    UFFGetMoleculeForceField,
    UFFOptimizeMoleculeConfs,
)

from .molecules import rdkit_to_ase

ForceFieldName: TypeAlias = Literal["gfnff", "uff", "mmff94"]
GFNFFOptimizerName: TypeAlias = Literal["lbfgs", "bfgs"]
ConstraintAtoms: TypeAlias = (
    tuple[int] | tuple[int, int] | tuple[int, int, int] | tuple[int, int, int, int]
)


@dataclass(frozen=True)
class GeometricConstraint:
    atoms: ConstraintAtoms
    target: float | None = None
    lower: float | None = None
    upper: float | None = None
    tolerance: float = 0.0
    force_constant: float = 50.0

    @property
    def kind(self) -> Literal["position", "distance", "angle", "dihedral"]:
        if len(self.atoms) == 1:
            return "position"
        if len(self.atoms) == 2:
            return "distance"
        if len(self.atoms) == 3:
            return "angle"
        if len(self.atoms) == 4:
            return "dihedral"
        raise ValueError("Constraint atoms must contain 1, 2, 3, or 4 atom indices.")


ConstraintSpec: TypeAlias = GeometricConstraint | ConstraintAtoms
ForceFieldConstraints: TypeAlias = ConstraintSpec | Sequence[ConstraintSpec]


class _NullWriter:
    def write(self, value: str) -> int:
        return len(value)

    def flush(self) -> None:
        return None


@dataclass
class ForceFieldOptimizationResult:
    energy: float
    force_field: ForceFieldName
    coordinates: np.ndarray
    converged: bool = False
    conf_idx: int = 0

    def attach_conformer(self, mol: Chem.Mol) -> None:
        assert mol.GetNumAtoms() == self.coordinates.shape[0], (
            "Molecule must have the same number of atoms as coordinates coordinates."
        )
        try:
            conf = mol.GetConformer(self.conf_idx)
            conf.SetProp("ForceField", self.force_field)
            conf.SetDoubleProp("Energy", self.energy)
            conf.SetBoolProp("Converged", bool(self.converged))
            conf.SetPositions(self.coordinates)
        except Exception as _:
            conf = Chem.Conformer(mol.GetNumAtoms())
            conf.SetProp("ForceField", self.force_field)
            conf.SetDoubleProp("Energy", self.energy)
            conf.SetBoolProp("Converged", bool(self.converged))
            conf.SetPositions(self.coordinates)
            mol.AddConformer(conf, assignId=True)


@contextmanager
def suppress_stdout() -> Iterator[None]:
    with suppress_output():
        yield


@contextmanager
def suppress_output() -> Iterator[None]:
    """Suppress Python and native stdout/stderr writes from noisy force-field backends."""
    sys.stdout.flush()
    sys.stderr.flush()
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    saved_stdout_fd = os.dup(1)
    saved_stderr_fd = os.dup(2)
    with open(os.devnull, "w") as fnull:
        try:
            sys.stdout = _NullWriter()
            sys.stderr = _NullWriter()
            os.dup2(fnull.fileno(), 1)
            os.dup2(fnull.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, 1)
            os.dup2(saved_stderr_fd, 2)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)
            sys.stdout = old_stdout
            sys.stderr = old_stderr


def _normalize_constraints(
    constraints: ForceFieldConstraints | None,
) -> tuple[GeometricConstraint, ...]:
    if constraints is None:
        return ()
    if isinstance(constraints, GeometricConstraint) or _is_atom_tuple(constraints):
        constraints = [cast(ConstraintSpec, constraints)]
    normalized: list[GeometricConstraint] = []
    for constraint in constraints:
        if isinstance(constraint, GeometricConstraint):
            item = constraint
        else:
            item = GeometricConstraint(atoms=cast(ConstraintAtoms, constraint))
        _validate_constraint(item)
        normalized.append(item)
    return tuple(normalized)


def _is_atom_tuple(value: object) -> bool:
    return (
        isinstance(value, tuple)
        and 1 <= len(value) <= 4
        and all(isinstance(atom_idx, int) for atom_idx in value)
    )


def _validate_constraint(constraint: GeometricConstraint) -> None:
    kind = constraint.kind
    if constraint.force_constant < 0.0:
        raise ValueError("Constraint force_constant must be non-negative.")
    if constraint.tolerance < 0.0:
        raise ValueError("Constraint tolerance must be non-negative.")
    if kind == "position":
        return
    lower, upper = _constraint_bounds(constraint)
    if lower > upper:
        raise ValueError("Constraint lower bound must not exceed upper bound.")
    if kind in {"angle", "dihedral"} and (lower < -360.0 or upper > 360.0):
        raise ValueError("Angle and dihedral constraints must use degree values.")


def _constraint_bounds(constraint: GeometricConstraint) -> tuple[float, float]:
    if constraint.kind == "position":
        return (0.0, 0.0)
    lower = constraint.lower
    upper = constraint.upper
    if constraint.target is not None:
        if lower is None:
            lower = constraint.target - constraint.tolerance
        if upper is None:
            upper = constraint.target + constraint.tolerance
    if lower is None or upper is None:
        raise ValueError("Non-position constraints require target or lower/upper bounds.")
    return (float(lower), float(upper))


def _constraint_violation(value: float, lower: float, upper: float) -> float:
    if value < lower:
        return value - lower
    if value > upper:
        return value - upper
    return 0.0


def _dihedral_violation(value: float, lower: float, upper: float) -> float:
    candidates = [
        _constraint_violation(value + offset, lower, upper) for offset in (-360.0, 0.0, 360.0)
    ]
    return min(candidates, key=abs)


class RestrainedCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        base_calculator: Calculator,
        constraints: Sequence[GeometricConstraint],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.base_calculator = base_calculator
        self.constraints = list(constraints)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy", "forces"),
        system_changes: Sequence[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            raise ValueError("atoms must be provided for restrained calculation.")

        self.base_calculator.calculate(atoms, properties, system_changes)
        energy = float(self.base_calculator.results["energy"])
        forces = np.array(
            self.base_calculator.results.get("forces", np.zeros((len(atoms), 3))),
            dtype=float,
        )
        positions = atoms.get_positions()

        for constraint in self.constraints:
            if constraint.kind == "position":
                continue
            lower, upper = _constraint_bounds(constraint)
            if constraint.kind == "distance":
                restraint_energy, restraint_forces = _distance_restraint_energy_forces(
                    positions, constraint, lower, upper
                )
            elif constraint.kind == "angle":
                restraint_energy, restraint_forces = _angle_restraint_energy_forces(
                    positions, constraint, lower, upper
                )
            else:
                restraint_energy, restraint_forces = _dihedral_restraint_energy_forces(
                    positions, constraint, lower, upper
                )
            energy += restraint_energy
            forces += restraint_forces

        self.results["energy"] = energy
        self.results["forces"] = forces


def _distance_restraint_energy_forces(
    positions: np.ndarray,
    constraint: GeometricConstraint,
    lower: float,
    upper: float,
) -> tuple[float, np.ndarray]:
    begin, end = cast(tuple[int, int], constraint.atoms)
    forces = np.zeros_like(positions)
    vector = positions[begin] - positions[end]
    distance = float(np.linalg.norm(vector))
    if distance <= 1.0e-12:
        return (0.0, forces)
    delta = _constraint_violation(distance, lower, upper)
    if delta == 0.0:
        return (0.0, forces)
    unit = vector / distance
    energy = 0.5 * constraint.force_constant * delta * delta
    force = -constraint.force_constant * delta * unit
    forces[begin] += force
    forces[end] -= force
    return (energy, forces)


def _angle_restraint_energy_forces(
    positions: np.ndarray,
    constraint: GeometricConstraint,
    lower: float,
    upper: float,
) -> tuple[float, np.ndarray]:
    first, center, third = cast(tuple[int, int, int], constraint.atoms)
    forces = np.zeros_like(positions)
    vectors = np.array(
        [[positions[first] - positions[center], positions[third] - positions[center]]]
    )
    angle = float(get_angles(vectors[:, 0], vectors[:, 1])[0])
    delta = _constraint_violation(angle, lower, upper)
    if delta == 0.0:
        return (0.0, forces)
    derivatives = get_angles_derivatives(vectors[:, 0], vectors[:, 1])[0]
    energy = 0.5 * constraint.force_constant * delta * delta
    gradient = constraint.force_constant * delta * derivatives
    forces[first] -= gradient[0]
    forces[center] -= gradient[1]
    forces[third] -= gradient[2]
    return (energy, forces)


def _dihedral_restraint_energy_forces(
    positions: np.ndarray,
    constraint: GeometricConstraint,
    lower: float,
    upper: float,
) -> tuple[float, np.ndarray]:
    first, second, third, fourth = cast(tuple[int, int, int, int], constraint.atoms)
    forces = np.zeros_like(positions)
    vectors = np.array(
        [
            [
                positions[second] - positions[first],
                positions[third] - positions[second],
                positions[fourth] - positions[third],
            ]
        ]
    )
    dihedral = float(get_dihedrals(vectors[:, 0], vectors[:, 1], vectors[:, 2])[0])
    delta = _dihedral_violation(dihedral, lower, upper)
    if delta == 0.0:
        return (0.0, forces)
    derivatives = get_dihedrals_derivatives(vectors[:, 0], vectors[:, 1], vectors[:, 2])[0]
    energy = 0.5 * constraint.force_constant * delta * delta
    gradient = constraint.force_constant * delta * derivatives
    forces[first] -= gradient[0]
    forces[second] -= gradient[1]
    forces[third] -= gradient[2]
    forces[fourth] -= gradient[3]
    return (energy, forces)


def _fixed_atom_indices(constraints: Sequence[GeometricConstraint]) -> list[int]:
    return [
        cast(tuple[int], constraint.atoms)[0]
        for constraint in constraints
        if constraint.kind == "position"
    ]


def gfnff_optimize(
    mol: Chem.Mol,
    conf_idx: int = 0,
    fmax: float = 0.01,
    max_steps: int = 200,
    optimizer: GFNFFOptimizerName = "bfgs",
    constraints: ForceFieldConstraints | None = None,
) -> ForceFieldOptimizationResult:
    normalized_constraints = _normalize_constraints(constraints)
    total_charge = sum(
        mol.GetAtomWithIdx(idx).GetFormalCharge() for idx in range(mol.GetNumAtoms())
    )
    ase_atoms = rdkit_to_ase(mol, conf_idx)
    gfnff = GFNFF(charge=total_charge)
    if normalized_constraints:
        ase_atoms.calc = RestrainedCalculator(gfnff, normalized_constraints)
        fixed_atoms = _fixed_atom_indices(normalized_constraints)
        if fixed_atoms:
            ase_atoms.set_constraint(FixAtoms(indices=fixed_atoms))
    else:
        ase_atoms.calc = gfnff
    opt: LBFGS | BFGS
    if optimizer == "lbfgs":
        opt = LBFGS(ase_atoms, logfile=cast(Any, None))
    elif optimizer == "bfgs":
        opt = BFGS(ase_atoms, logfile=cast(Any, None))
    else:
        raise ValueError(f"Unsupported optimizer {optimizer}. Please use lbfgs or bfgs.")

    try:
        with suppress_output():
            converged = opt.run(steps=max_steps, fmax=fmax)
    except Exception as _:
        return ForceFieldOptimizationResult(
            float("inf"),
            "gfnff",
            np.asarray(ase_atoms.positions, dtype=float).copy(),
            False,
            conf_idx,
        )

    try:
        with suppress_output():
            energy = float(ase_atoms.get_potential_energy())
    except Exception:
        energy = float("inf")
        converged = False
    return ForceFieldOptimizationResult(energy, "gfnff", ase_atoms.positions, converged, conf_idx)


def gfnff_optimize_all_confs(
    mol: Chem.Mol,
    numThreads: int = 4,
    fmax: float = 0.01,
    max_steps: int = 200,
    optimizer: GFNFFOptimizerName = "bfgs",
    constraints: ForceFieldConstraints | None = None,
) -> Chem.Mol:
    new_mol = Chem.Mol(mol)
    normalized_constraints = _normalize_constraints(constraints)
    with Parallel(n_jobs=numThreads, return_as="list") as parallel:
        results: list[ForceFieldOptimizationResult] = [
            cast(ForceFieldOptimizationResult, result)
            for result in parallel(
                delayed(gfnff_optimize)(
                    new_mol,
                    conf.GetId(),
                    fmax,
                    max_steps,
                    optimizer,
                    normalized_constraints,
                )
                for conf in new_mol.GetConformers()
            )
        ]
    new_mol.RemoveAllConformers()
    for result in results:
        if result.converged:
            result.attach_conformer(new_mol)
    return new_mol


def _filter_converged_rdkit_conformers(
    mol: Chem.Mol,
    conv_energies: Sequence[tuple[int, float]],
    force_field: Literal["uff", "mmff94"],
) -> Chem.Mol:
    valid_confs: list[Chem.Conformer] = []
    for conf, (converged_flag, energy) in zip(mol.GetConformers(), conv_energies, strict=True):
        if converged_flag == 0:
            conf.SetProp("ForceField", force_field)
            conf.SetDoubleProp("Energy", energy)
            conf.SetBoolProp("Converged", True)
            valid_confs.append(conf)

    new_mol = Chem.Mol(mol)
    new_mol.RemoveAllConformers()
    for conf in valid_confs:
        new_mol.AddConformer(conf, assignId=True)
    return new_mol


def uff_optimize_all_confs(mol: Chem.Mol, numThreads: int = 4, max_steps: int = 200) -> Chem.Mol:
    new_mol = Chem.Mol(mol)
    conv_energies = UFFOptimizeMoleculeConfs(new_mol, numThreads=numThreads, maxIters=max_steps)
    return _filter_converged_rdkit_conformers(new_mol, conv_energies, "uff")


def mmff94_optimize_all_confs(mol: Chem.Mol, numThreads: int = 4, max_steps: int = 200) -> Chem.Mol:
    new_mol = Chem.Mol(mol)
    conv_energies = MMFFOptimizeMoleculeConfs(new_mol, numThreads=numThreads, maxIters=max_steps)
    return _filter_converged_rdkit_conformers(new_mol, conv_energies, "mmff94")


def _add_rdkit_constraints(
    ff: Any,
    constraints: Sequence[GeometricConstraint],
    force_field: Literal["uff", "mmff94"],
) -> None:
    prefix = "UFF" if force_field == "uff" else "MMFF"
    for constraint in constraints:
        if constraint.kind == "position":
            atom_idx = cast(tuple[int], constraint.atoms)[0]
            ff.AddFixedPoint(atom_idx)
        elif constraint.kind == "distance":
            begin, end = cast(tuple[int, int], constraint.atoms)
            lower, upper = _constraint_bounds(constraint)
            getattr(ff, f"{prefix}AddDistanceConstraint")(
                begin,
                end,
                False,
                lower,
                upper,
                constraint.force_constant,
            )
        elif constraint.kind == "angle":
            first, center, third = cast(tuple[int, int, int], constraint.atoms)
            lower, upper = _constraint_bounds(constraint)
            getattr(ff, f"{prefix}AddAngleConstraint")(
                first,
                center,
                third,
                False,
                lower,
                upper,
                constraint.force_constant,
            )
        elif constraint.kind == "dihedral":
            first, second, third, fourth = cast(tuple[int, int, int, int], constraint.atoms)
            lower, upper = _constraint_bounds(constraint)
            getattr(ff, f"{prefix}AddTorsionConstraint")(
                first,
                second,
                third,
                fourth,
                False,
                lower,
                upper,
                constraint.force_constant,
            )


def _rdkit_constrained_optimize_all_confs(
    mol: Chem.Mol,
    force_field: Literal["uff", "mmff94"],
    max_steps: int = 200,
    constraints: ForceFieldConstraints | None = None,
) -> Chem.Mol:
    normalized_constraints = _normalize_constraints(constraints)
    new_mol = Chem.Mol(mol)
    props = None
    if force_field == "mmff94":
        props = MMFFGetMoleculeProperties(new_mol)
        if props is None:
            empty = Chem.Mol(new_mol)
            empty.RemoveAllConformers()
            return empty

    valid_confs: list[Chem.Conformer] = []
    for conf in new_mol.GetConformers():
        conf_id = conf.GetId()
        if force_field == "uff":
            ff = UFFGetMoleculeForceField(new_mol, confId=conf_id)
        else:
            ff = MMFFGetMoleculeForceField(new_mol, props, confId=conf_id)
        if ff is None:
            continue
        _add_rdkit_constraints(ff, normalized_constraints, force_field)
        ff.Initialize()
        converged = ff.Minimize(maxIts=max_steps) == 0
        if converged:
            optimized_conf = Chem.Conformer(new_mol.GetConformer(conf_id))
            optimized_conf.SetProp("ForceField", force_field)
            optimized_conf.SetDoubleProp("Energy", float(ff.CalcEnergy()))
            optimized_conf.SetBoolProp("Converged", True)
            valid_confs.append(optimized_conf)

    optimized = Chem.Mol(new_mol)
    optimized.RemoveAllConformers()
    for conf in valid_confs:
        optimized.AddConformer(conf, assignId=True)
    return optimized


def force_field_optimize(
    mol: Chem.Mol,
    force_field: ForceFieldName,
    numThreads: int = 4,
    fmax: float = 0.01,
    max_steps: int = 200,
    constraints: ForceFieldConstraints | None = None,
    gfnff_optimizer: GFNFFOptimizerName = "bfgs",
) -> Chem.Mol:
    assert force_field in ["gfnff", "uff", "mmff94"], f"Force field '{force_field}' not supported."
    assert mol.GetNumConformers() > 0, "Molecule must have conformers."

    if force_field == "gfnff":
        return gfnff_optimize_all_confs(
            mol,
            numThreads,
            fmax,
            max_steps,
            optimizer=gfnff_optimizer,
            constraints=constraints,
        )
    elif force_field == "uff":
        if constraints is not None:
            return _rdkit_constrained_optimize_all_confs(
                mol,
                force_field,
                max_steps=max_steps,
                constraints=constraints,
            )
        return uff_optimize_all_confs(mol, numThreads, max_steps)
    elif force_field == "mmff94":
        if constraints is not None:
            return _rdkit_constrained_optimize_all_confs(
                mol,
                force_field,
                max_steps=max_steps,
                constraints=constraints,
            )
        return mmff94_optimize_all_confs(mol, numThreads, max_steps)


def is_conformer_optimized(conformer: Chem.Conformer) -> bool:
    prop_dict = conformer.GetPropsAsDict()
    if prop_dict.get("ForceField", None) not in ["gfnff", "uff", "mmff94"]:
        return False
    if prop_dict.get("Energy", None) is None:
        return False
    return prop_dict.get("Converged", None) is not None


def has_optimized_conformers(mol: Chem.Mol) -> bool:
    if mol is None:
        raise ValueError("mol must not be None.")
    if mol.GetNumConformers() <= 0:
        return False
    return any(is_conformer_optimized(conformer) for conformer in mol.GetConformers())


@overload
def sort_conformers_by_energy(
    mol: Chem.Mol, *, ascending: bool = True, inplace: Literal[True] = True
) -> None: ...
@overload
def sort_conformers_by_energy(
    mol: Chem.Mol, *, ascending: bool = True, inplace: Literal[False]
) -> Chem.Mol: ...
def sort_conformers_by_energy(
    mol: Chem.Mol, *, ascending: bool = True, inplace: bool = True
) -> Chem.Mol | None:
    new_confs = [
        Chem.Conformer(conf) for conf in mol.GetConformers() if is_conformer_optimized(conf)
    ]
    new_confs.sort(key=lambda conf: conf.GetDoubleProp("Energy"), reverse=not ascending)
    if inplace:
        mol.RemoveAllConformers()
        for conf in new_confs:
            mol.AddConformer(conf, assignId=True)
        return None
    else:
        new_mol = Chem.Mol(mol)
        new_mol.RemoveAllConformers()
        for conf in new_confs:
            new_mol.AddConformer(conf, assignId=True)
        return new_mol
