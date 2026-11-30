"""Constrained embedding and stereo checks."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator, Sequence
from contextvars import ContextVar
from typing import Any, cast

from rdkit import Chem, RDLogger
from rdkit.Chem.rdDistGeom import ETDG, EmbedMultipleConfs, EmbedParameters, ETDGv2

from .embedding_bounds import build_bridge_bounds

DEFAULT_PARAMS = EmbedParameters()
_RECORDS: ContextVar[list[dict[str, Any]] | None] = ContextVar("embedding_records", default=None)


@contextlib.contextmanager
def record_embedding_attempts() -> Iterator[list[dict[str, Any]]]:
    """Collect recovery evidence within one profile call, including failures."""
    records: list[dict[str, Any]] = []
    token = _RECORDS.set(records)
    try:
        yield records
    finally:
        _RECORDS.reset(token)


@contextlib.contextmanager
def suppress_rdkit_logs() -> Iterator[None]:
    rd_logger = cast(Any, RDLogger)
    disable_log = rd_logger.DisableLog
    enable_log = rd_logger.EnableLog
    disable_log("rdApp.warning")
    disable_log("rdApp.error")
    try:
        yield
    finally:
        enable_log("rdApp.warning")
        enable_log("rdApp.error")


def _set_embed_param(params: EmbedParameters, name: str, value: Any) -> None:
    setattr(params, name, value)


_set_embed_param(DEFAULT_PARAMS, "useSmallRingTorsions", True)
_set_embed_param(DEFAULT_PARAMS, "useExpTorsionAnglePrefs", True)
_set_embed_param(DEFAULT_PARAMS, "numThreads", 1)
_set_embed_param(DEFAULT_PARAMS, "useSymmetryForPruning", True)
_set_embed_param(DEFAULT_PARAMS, "pruneRmsThresh", 0.25)
_set_embed_param(DEFAULT_PARAMS, "ETversion", 2)
_set_embed_param(DEFAULT_PARAMS, "enforceChirality", True)
_set_embed_param(DEFAULT_PARAMS, "forceTransAmides", True)
_set_embed_param(DEFAULT_PARAMS, "maxIterations", 100)
_set_embed_param(DEFAULT_PARAMS, "randomSeed", 3407)
_set_embed_param(DEFAULT_PARAMS, "symmetrizeConjugatedTerminalGroupsForPruning", True)
_set_embed_param(DEFAULT_PARAMS, "useBasicKnowledge", True)
_set_embed_param(DEFAULT_PARAMS, "useExpTorsionAnglePrefs", True)
_set_embed_param(DEFAULT_PARAMS, "useMacrocycle14config", True)
_set_embed_param(DEFAULT_PARAMS, "useMacrocycleTorsions", True)
_set_embed_param(DEFAULT_PARAMS, "onlyHeavyAtomsForRMS", True)


def _copy_embed_params(params: EmbedParameters) -> EmbedParameters:
    copied = EmbedParameters()
    for name in dir(params):
        if name.startswith("_"):
            continue
        with contextlib.suppress(Exception):
            value = getattr(params, name)
            if callable(value):
                continue
            setattr(copied, name, value)
    return copied


def _embed_params_with_num_threads(
    params: EmbedParameters,
    num_threads: int | None,
) -> EmbedParameters:
    if num_threads is None:
        return params
    copied = _copy_embed_params(params)
    cast(Any, copied).numThreads = max(1, int(num_threads))
    return copied


def _copy_fallback_params(params: EmbedParameters) -> EmbedParameters:
    fallback_params = ETDGv2()
    fallback_params.pruneRmsThresh = params.pruneRmsThresh
    fallback_params.numThreads = params.numThreads
    fallback_params.randomSeed = params.randomSeed
    fallback_params.useSymmetryForPruning = params.useSymmetryForPruning
    fallback_params.symmetrizeConjugatedTerminalGroupsForPruning = (
        params.symmetrizeConjugatedTerminalGroupsForPruning
    )
    fallback_params.onlyHeavyAtomsForRMS = params.onlyHeavyAtomsForRMS
    return fallback_params


def _copy_fallback_fallback_params(params: EmbedParameters) -> EmbedParameters:
    fallback_params = ETDG()
    fallback_params.pruneRmsThresh = params.pruneRmsThresh
    fallback_params.numThreads = params.numThreads
    fallback_params.randomSeed = params.randomSeed
    fallback_params.useSymmetryForPruning = params.useSymmetryForPruning
    fallback_params.symmetrizeConjugatedTerminalGroupsForPruning = (
        params.symmetrizeConjugatedTerminalGroupsForPruning
    )
    fallback_params.onlyHeavyAtomsForRMS = params.onlyHeavyAtomsForRMS
    return fallback_params


def copy_conf(conf: Chem.Conformer) -> Chem.Conformer:
    return Chem.Conformer(conf)


def _mol_from_conformers(ref_mol: Chem.Mol, conformers: list[Chem.Conformer]) -> Chem.Mol:
    new_mol = Chem.Mol(ref_mol)
    new_mol.RemoveAllConformers()
    for conf in conformers:
        new_mol.AddConformer(copy_conf(conf), assignId=True)
    return new_mol


def fallback_embed(
    mol: Chem.Mol,
    params: EmbedParameters = DEFAULT_PARAMS,
    target_confs: int = 100,
    num_threads: int | None = None,
) -> Chem.Mol:
    min_acceptable_confs = target_confs // 10
    effective_params = _embed_params_with_num_threads(params, num_threads)
    attempts: list[tuple[str, EmbedParameters | None]] = [("default", effective_params)]
    if not effective_params.useRandomCoords:
        # Recovery uses ETDG without basic-knowledge (K) constraints, including
        # random-coordinate recovery. Keep its existing attempt budget.
        random_params = _copy_fallback_params(effective_params)
        random_params.maxIterations = effective_params.maxIterations
        _set_embed_param(random_params, "useRandomCoords", True)
        attempts.append(("etdgv2_random_coordinates", random_params))
    attempts.extend((
        ("etdgv2", _copy_fallback_params(effective_params)),
        ("etdg", _copy_fallback_fallback_params(effective_params)),
        ("etdgv2_bridge_bounds", None),
    ))

    diagnostics: list[dict[str, Any]] = []
    confs: list[Chem.Conformer] = []
    for method, attempt_params in attempts:
        # An exception must not reuse coordinates from an earlier attempt/input.
        new_mol = Chem.Mol(mol)
        new_mol.RemoveAllConformers()
        error = None
        bounds_metadata = None
        try:
            if attempt_params is None:
                attempt_params = _copy_fallback_params(effective_params)
                attempt_params.maxIterations = effective_params.maxIterations
                _set_embed_param(attempt_params, "useRandomCoords", True)
                _set_embed_param(attempt_params, "enforceChirality", True)
                correction = build_bridge_bounds(mol, attempt_params)
                if correction is None:
                    continue
                matrix, bounds_metadata = correction
                attempt_params.SetBoundsMat(matrix)
            with suppress_rdkit_logs():
                EmbedMultipleConfs(new_mol, numConfs=target_confs, params=attempt_params)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        assert attempt_params is not None
        accepted = filter_conformers_by_isomer_consistency(new_mol, mol)
        confs.extend(copy_conf(conf) for conf in accepted.GetConformers())
        diagnostics.append({
            "method": method,
            "random_coordinates": bool(attempt_params.useRandomCoords),
            "use_basic_knowledge": bool(attempt_params.useBasicKnowledge),
            "use_exp_torsion_angle_prefs": bool(attempt_params.useExpTorsionAnglePrefs),
            "torsion_version": int(attempt_params.ETversion),
            "seed": int(attempt_params.randomSeed),
            "generated": new_mol.GetNumConformers(),
            "accepted": accepted.GetNumConformers(),
            "error": error,
            **({"bounds_correction": bounds_metadata} if bounds_metadata is not None else {}),
        })
        if len(confs) > min_acceptable_confs:
            break
    result = _mol_from_conformers(mol, confs)
    result.SetProp("EmbeddingAttempts", json.dumps(diagnostics, allow_nan=False))
    records = _RECORDS.get()
    if records is not None:
        records.append({"atom_maps": [a.GetAtomMapNum() for a in mol.GetAtoms()],
                        "attempts": diagnostics})
    return result


def constrained_embed(
    mol: Chem.Mol,
    fixed_atom_indices: Sequence[int],
    *,
    params: EmbedParameters = DEFAULT_PARAMS,
    number_of_conformers: int = 100,
    num_threads: int | None = None,
    enforce_chirality: bool = False,
    ignore_smoothing_failures: bool = True,
) -> Chem.Mol:
    seed_pool = Chem.Mol(mol)
    target_confs = max(1, number_of_conformers)
    min_acceptable_confs = target_confs // 10
    confs: list[Chem.Conformer] = []

    confs.extend(
        _constrained_embed_once(
            seed_pool,
            fixed_atom_indices,
            params=params,
            number_of_conformers=target_confs,
            num_threads=num_threads,
            enforce_chirality=enforce_chirality,
            ignore_smoothing_failures=ignore_smoothing_failures,
        )
    )
    embedded_pool = _mol_from_conformers(seed_pool, confs)
    if embedded_pool.GetNumConformers() > min_acceptable_confs:
        return embedded_pool

    confs.extend(
        _constrained_embed_once(
            seed_pool,
            fixed_atom_indices,
            params=_copy_fallback_params(params),
            number_of_conformers=target_confs,
            num_threads=num_threads,
            enforce_chirality=enforce_chirality,
            ignore_smoothing_failures=ignore_smoothing_failures,
        )
    )
    embedded_pool = _mol_from_conformers(seed_pool, confs)
    if embedded_pool.GetNumConformers() > min_acceptable_confs:
        return embedded_pool

    confs.extend(
        _constrained_embed_once(
            seed_pool,
            fixed_atom_indices,
            params=_copy_fallback_fallback_params(params),
            number_of_conformers=target_confs,
            num_threads=num_threads,
            enforce_chirality=enforce_chirality,
            ignore_smoothing_failures=ignore_smoothing_failures,
        )
    )
    return _mol_from_conformers(seed_pool, confs)


def _constrained_embed_once(
    seed_pool: Chem.Mol,
    fixed_atom_indices: Sequence[int],
    *,
    params: EmbedParameters,
    number_of_conformers: int,
    num_threads: int | None,
    enforce_chirality: bool,
    ignore_smoothing_failures: bool,
) -> list[Chem.Conformer]:
    confs: list[Chem.Conformer] = []
    for seed_conf in seed_pool.GetConformers():
        embedded = Chem.Mol(seed_pool)
        embedded.RemoveAllConformers()
        with suppress_rdkit_logs(), contextlib.suppress(Exception):
            EmbedMultipleConfs(
                embedded,
                numConfs=number_of_conformers,
                randomSeed=params.randomSeed,
                clearConfs=True,
                pruneRmsThresh=params.pruneRmsThresh,
                coordMap=_conformer_coord_map(seed_conf, fixed_atom_indices),
                ignoreSmoothingFailures=ignore_smoothing_failures,
                enforceChirality=enforce_chirality,
                numThreads=params.numThreads if num_threads is None else num_threads,
                useExpTorsionAnglePrefs=params.useExpTorsionAnglePrefs,
                useBasicKnowledge=params.useBasicKnowledge,
                useSmallRingTorsions=params.useSmallRingTorsions,
                useMacrocycleTorsions=params.useMacrocycleTorsions,
                ETversion=params.ETversion,
                useMacrocycle14config=params.useMacrocycle14config,
            )
        for conf in embedded.GetConformers():
            confs.append(copy_conf(conf))
    return confs


def _conformer_coord_map(
    conf: Chem.Conformer,
    atom_indices: Sequence[int],
) -> dict[int, Any]:
    return {int(atom_idx): conf.GetAtomPosition(int(atom_idx)) for atom_idx in atom_indices}


def check_conformer_isomer_consistency(conf: Chem.Conformer, ref_mol: Chem.Mol) -> bool:
    temp_mol = Chem.Mol(ref_mol)
    temp_mol.RemoveAllConformers()
    temp_mol.AddConformer(conf)
    with suppress_rdkit_logs():
        Chem.Cleanup(temp_mol)
        Chem.SanitizeMol(temp_mol)
        Chem.AssignAtomChiralTagsFromStructure(temp_mol)
        Chem.DetectBondStereochemistry(temp_mol)
        Chem.AssignChiralTypesFromBondDirs(temp_mol)
        Chem.AssignStereochemistryFrom3D(temp_mol)
    # Chem.AssignCIPLabels(temp_mol)

    for atom_idx in range(ref_mol.GetNumAtoms()):
        ref_atom = ref_mol.GetAtomWithIdx(atom_idx)
        temp_atom = temp_mol.GetAtomWithIdx(atom_idx)
        if (
            ref_atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
            and temp_atom.GetChiralTag() != ref_atom.GetChiralTag()
        ):
            return False
    for ref_bond in ref_mol.GetBonds():
        ref_stereo = ref_bond.GetStereo()
        if ref_stereo in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            continue
        temp_bond = temp_mol.GetBondWithIdx(ref_bond.GetIdx())
        if temp_bond.GetStereo() != ref_stereo:
            return False
    return True


def filter_conformers_by_isomer_consistency(mol: Chem.Mol, ref_mol: Chem.Mol) -> Chem.Mol:
    new_mol = Chem.Mol(mol)
    new_mol.RemoveAllConformers()
    for conf, consistent in zip(
        mol.GetConformers(),
        (check_conformer_isomer_consistency(conf, ref_mol) for conf in mol.GetConformers()),
        strict=True,
    ):
        if consistent:
            new_mol.AddConformer(conf, assignId=True)
    return new_mol
