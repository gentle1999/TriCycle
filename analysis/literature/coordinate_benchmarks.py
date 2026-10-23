"""Recover observed DA endpoints from a checksum-bound coordinate benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds

from .da_space import canonical, connectivity, dump_jsonl, resonance_forms
from .reaction_table import csv_table

RING = Chem.MolFromSmarts("[!#1]1=[!#1]-[!#1]-[!#1]~[!#1]-[!#1]-1")


def projection(smiles: str) -> str:
    """Remove stereo, then ordinary H retained only to specify imine stereo."""
    return canonical(connectivity(smiles))


def observed_da_match(reactants: list[str], product: str) -> list[dict]:
    """Check a DA graph change between existing endpoint graphs.

    Candidate cuts are internal classification hypotheses. Only exact matches
    to the independently observed reactant composition survive. The product
    always comes from its source coordinates, never from these edits.
    """
    observed = Chem.MolFromSmiles(".".join(reactants))
    endpoint = Chem.MolFromSmiles(product)
    if observed is None or endpoint is None:
        raise ValueError("invalid_observed_endpoint")
    actual = {projection(Chem.MolToSmiles(form)) for form in resonance_forms(observed)}
    hits = {}
    for form in resonance_forms(endpoint):
        matches = form.GetSubstructMatches(RING, uniquify=False, maxMatches=1000)
        if len(matches) == 1000:
            raise ValueError("ring_match_enumeration_limit")
        for a, b, c, d, e, f in matches:
            order = form.GetBondBetweenAtoms(d, e).GetBondTypeAsDouble()
            if order not in (1, 2):
                continue
            edit = Chem.RWMol(form)
            edit.RemoveBond(c, d)
            edit.RemoveBond(e, f)
            edit.GetBondBetweenAtoms(a, b).SetBondType(Chem.BondType.SINGLE)
            edit.GetBondBetweenAtoms(b, c).SetBondType(Chem.BondType.DOUBLE)
            edit.GetBondBetweenAtoms(f, a).SetBondType(Chem.BondType.DOUBLE)
            edit.GetBondBetweenAtoms(d, e).SetBondType(
                Chem.BondType.DOUBLE if order == 1 else Chem.BondType.TRIPLE,
            )
            candidate = edit.GetMol()
            Chem.RemoveStereochemistry(candidate)
            try:
                Chem.SanitizeMol(candidate)
                smiles = canonical(Chem.MolToSmiles(candidate))
            except (ValueError, RuntimeError):
                continue
            if projection(smiles) not in actual:
                continue
            groups = Chem.GetMolFrags(candidate)
            if len(groups) not in (1, 2):
                continue
            roles = {}
            if len(groups) == 2:
                for indexes in groups:
                    fragment = projection(Chem.MolFragmentToSmiles(candidate, atomsToUse=list(indexes)))
                    if {d, e} <= set(indexes):
                        roles["ene_connectivity"] = fragment
                    if {c, b, a, f} <= set(indexes):
                        roles["diene_connectivity"] = fragment
                if len(roles) != 2:
                    continue
            cuts = tuple(sorted((tuple(sorted((c, d))), tuple(sorted((e, f))))))
            key = cuts, tuple(sorted(roles.items()))
            hits[key] = {
                # Indices refer to the supplied product SMILES, not native XYZ order.
                **roles, "product_cut_atom_indices": cuts,
                "reactant_connectivity_projection": smiles,
                "topology": "intramolecular" if len(groups) == 1 else "intermolecular",
            }
    return list(hits.values())


def geometry(text: str) -> tuple:
    """Retain all source coordinates for equality and DB-file binding checks."""
    lines = text.splitlines()
    charge, multiplicity = map(int, lines[1].split())
    atoms = [line.split() for line in lines[2:] if line.strip()]
    if len(atoms) != int(lines[0]) or any(len(row) != 4 for row in atoms):
        raise ValueError("invalid_XYZ_atom_count")
    return charge, multiplicity, tuple((r[0], *map(float, r[1:])) for r in atoms)


def coordinate_graph(text: str, factors: list[float]) -> dict:
    charge, multiplicity, atoms = geometry(text)
    if multiplicity != 1:
        raise ValueError("source_not_singlet")
    if len(set(factors)) < 2:
        raise ValueError("multiple_distinct_connectivity_cutoffs_required")
    candidates = []
    for factor in factors:
        mol = Chem.MolFromXYZBlock(text)
        rdDetermineBonds.DetermineBonds(
            mol, charge=charge, useVdw=True, covFactor=factor, embedChiral=True,
        )
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            raise ValueError("radical_endpoint_graph")
        if Chem.GetFormalCharge(mol) != charge:
            raise ValueError("coordinate_charge_mismatch")
        candidates.append(canonical(Chem.MolToSmiles(mol)))
    if len(set(candidates)) != 1:
        raise ValueError("connectivity_cutoff_sensitive")
    return {"charge": charge, "multiplicity": multiplicity,
            "atom_count": len(atoms), "smiles": candidates[0]}


def db_record(text: str) -> tuple[float, Counter]:
    lines = text.splitlines()
    if not lines[0].startswith("ref "):
        raise ValueError("missing_DB_reference_energy")
    molecules = Counter()
    index = 1
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        tag, coefficient, charge, multiplicity = lines[index].split()
        if tag != "molc":
            raise ValueError("unsupported_DB_directive")
        index += 1
        atoms = []
        while index < len(lines) and lines[index].strip() != "end":
            element, *coordinates = lines[index].split()
            atoms.append((element, *map(float, coordinates)))
            index += 1
        if index == len(lines):
            raise ValueError("unterminated_DB_molecule")
        molecules[(int(charge), int(multiplicity), tuple(atoms))] += float(coefficient)
        index += 1
    return float(lines[0].split()[1]), molecules


def inventory(archive: Path, metadata: Path, review: Path, out: Path) -> dict:
    spec = json.loads(review.read_text())
    file = next(f for f in json.loads(metadata.read_text())["files"] if f["name"] == archive.name)
    if archive.stat().st_size != file["size"] or hashlib.md5(archive.read_bytes()).hexdigest() != file["computed_md5"]:
        raise ValueError("source_archive_publisher_checksum_mismatch")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != spec["archive_sha256"]:
        raise ValueError("source_archive_review_binding_mismatch")
    out.mkdir(parents=True, exist_ok=False)
    (out / "coordinates").mkdir()
    observations, rows, shared = [], [], defaultdict(list)
    with zipfile.ZipFile(archive) as source:
        if source.testzip() is not None:
            raise ValueError("source_archive_CRC_failure")
        for line in source.read(spec["reference_member"]).decode().splitlines()[1:]:
            fields = [s.strip() for s in line.split("|")[1:-1]]
            if len(fields) != 7:
                continue
            row = dict(zip(("global_id", "type", "subtype", "system", "forward_barrier",
                            "reverse_barrier", "reaction_energy"), fields, strict=True))
            prefix = spec["coordinate_prefix"] + row["system"]
            row["files"] = {role: sorted(n for n in source.namelist()
                                         if re.fullmatch(re.escape(prefix) + role + r"\d*\.xyz", n))
                            for role in ("R", "P", "TS")}
            if len(row["files"]["TS"]) == 1:
                row["TS_sha256"] = hashlib.sha256(source.read(row["files"]["TS"][0])).hexdigest()
                shared[row["TS_sha256"]].append(row["system"])
            try:
                with rdBase.BlockLogs():
                    for role, name in (("R", "reactants"), ("P", "products")):
                        row[name] = [{"source_file": n, **coordinate_graph(source.read(n).decode(), spec["connectivity_cutoffs"])}
                                     for n in row["files"][role]]
                    if len(row["products"]) != 1 or len(row["reactants"]) not in (1, 2):
                        raise ValueError("molecularity_not_DA_addition")
                    row["DA_graph_matches"] = observed_da_match(
                        [r["smiles"] for r in row["reactants"]], row["products"][0]["smiles"],
                    )
            except (ValueError, RuntimeError) as error:
                row["recovery_error"] = str(error)
            rows.append(row)
        if len(rows) != spec["expected_source_reactions"]:
            raise ValueError("source_reference_row_accounting_mismatch")
        by_id = {r["system"]: r for r in rows}
        for row in rows:
            if not row.get("DA_graph_matches"):
                continue
            if row["subtype"] not in spec["allowed_source_subtypes"]:
                raise ValueError("unreviewed_source_reaction_class")
            rid, system = row["global_id"], row["system"]
            if len(row["files"]["TS"]) != 1:
                raise ValueError("missing_unique_source_TS")
            energies = {}
            for kind, value, positive, negative in (
                ("RE", "reaction_energy", "P", "R"),
                ("forward", "forward_barrier", "TS", "R"),
                ("reverse", "reverse_barrier", "TS", "P"),
            ):
                path = spec["reaction_energy_prefix"] + rid + ".db" if kind == "RE" else spec["barrier_prefix"] + rid + "_" + kind + ".db"
                reference, molecules = db_record(source.read(path).decode())
                expected = Counter()
                for role, coefficient in ((positive, 1), (negative, -1)):
                    for name in row["files"][role]:
                        expected[geometry(source.read(name).decode())] += coefficient
                if molecules != expected or reference != float(row[value]):
                    raise ValueError("DB_energy_or_geometry_binding_mismatch")
                energies[kind] = reference
            if abs(energies["forward"] - energies["reverse"] - energies["RE"]) > 0.021:
                raise ValueError("inconsistent_rounded_forward_reverse_energies")
            partners = [s for s in shared[row["TS_sha256"]] if s != system]
            different_class = [s for s in partners if by_id[s]["subtype"] not in spec["allowed_source_subtypes"]]
            topology = row["DA_graph_matches"][0]["topology"]
            observation = {
                "dataset": spec["dataset"], "source_locator": "BH9 corrected: " + system + "; global_id=" + rid,
                "sources": spec["sources"], "papers": [spec["primary_paper"]],
                "scope_status": "pending_shared_TS_multiple_product_pathways" if different_class else "reported_concerted_uncatalyzed",
                "scope_evidence": spec["scope_evidence"],
                "identity_resolution": "coordinate_derived_stereochemistry",
                "product_status": "source_coordinate_structure", "topology": topology,
                "ene_smiles": "", "diene_smiles": "", "product_smiles": row["products"][0]["smiles"],
                "method": spec["method"], "activation_value": energies["forward"],
                "reverse_activation_value": energies["reverse"], "reaction_energy_value": energies["RE"],
                "energy_units": "kcal/mol", "energy_reference": spec["energy_reference"],
                "solvent": "Gas phase", "pathway": system,
                "ene_source_label": system + " ene site", "diene_source_label": system + " diene site",
                "source_reactant_smiles": [r["smiles"] for r in row["reactants"]],
                "source_graph_match": True, "shared_TS_other_channels": partners,
                "notes": "Observed endpoint graphs independently recovered from source XYZ with reported charges. "
                         "Classification compares resonance descriptions without generating products. Source TS protocol "
                         "checks one imaginary mode and its eigenvector; numerical logs and individual IRCs were not re-audited. "
                         "Uncatalyzed gas-phase benchmark model, not an enzymatic/catalytic experimental result.",
                "raw_source_record": row,
            }
            if topology == "intramolecular":
                observation["tethered_reactant_smiles"] = row["reactants"][0]["smiles"]
            else:
                roles = {(m["ene_connectivity"], m["diene_connectivity"]) for m in row["DA_graph_matches"]}
                if len(roles) != 1:
                    raise ValueError("ambiguous_observed_substrate_roles")
                ene, diene = next(iter(roles))
                for key, identity in (("ene_smiles", ene), ("diene_smiles", diene)):
                    identities = {r["smiles"] for r in row["reactants"] if projection(r["smiles"]) == identity}
                    if len(identities) != 1:
                        raise ValueError("ambiguous_source_fragment_identity")
                    observation[key] = identities.pop()
            if different_class:
                observation["notes"] += " Exact same source TS coordinates are reused for non-[4+2] product channels: " + ", ".join(different_class) + ". Mechanism review remains pending."
            for names in row["files"].values():
                for name in names:
                    (out / "coordinates" / Path(name).name).write_bytes(source.read(name))
            observations.append(observation)
    dump_jsonl(out / "observations.jsonl", observations)
    dump_jsonl(out / "all-source-reaction-audit.jsonl", rows)
    rejected_labels = [r for r in rows if r["subtype"] in spec["allowed_source_subtypes"] and not r.get("DA_graph_matches")]
    dump_jsonl(out / "source-labelled-DA-not-matched.jsonl", rejected_labels)
    csv_table(out / "da-observations.csv", observations, [
        "ene_smiles", "diene_smiles", "product_smiles", "sources", "source_locator", "scope_status",
        "tethered_reactant_smiles", "activation_value", "reverse_activation_value", "reaction_energy_value",
        "energy_units", "energy_reference", "method", "shared_TS_other_channels", "notes",
    ])
    summary = {
        "source_reactions_audited": len(rows), "DA_endpoint_matches": len(observations),
        "source_labelled_DA_not_matching": len(rejected_labels),
        "observation_statuses": dict(Counter(r["scope_status"] for r in observations)),
        "all_selected_DB_energy_and_coordinate_bindings_match": True,
        "correction_is_not_independent_chemical_space": True,
        "source_bindings": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                            for p in (archive, metadata, review)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "metadata", "review", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inventory(args.archive, args.metadata, args.review, args.out), indent=2))
