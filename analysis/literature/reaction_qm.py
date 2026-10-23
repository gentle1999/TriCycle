"""Identify isolated forward/retro DA records in the published Reaction-QM CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from rdkit import Chem, RDLogger

from analysis.literature.da_space import canonical, dump_jsonl, resonance_forms


def addition_energies(raw: dict, direction: str) -> dict:
    """Orient all source thermochemical quantities toward the DA adduct."""
    result = {}
    for quantity in ("dE", "dH", "dG"):
        energy = float(raw[quantity])
        barrier = float(raw[quantity + "_dagger"])
        result[quantity] = -energy if direction == "reverse" else energy
        result[quantity + "_dagger"] = barrier - energy if direction == "reverse" else barrier
    return result


def isolated_da(reaction: str) -> dict:
    """Classify an isolated six-center 4+2 graph change, including tethered DA.

    This identifies graph topology only. Mechanism evidence comes separately
    from the source's reported single-TS frequency/IRC validation.
    """
    left, right = reaction.split(">>")
    reactant, product = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if reactant is None or product is None:
        raise ValueError("invalid_smiles")
    ra = {a.GetAtomMapNum(): a for a in reactant.GetAtoms()}
    pa = {a.GetAtomMapNum(): a for a in product.GetAtoms()}
    if (
        0 in ra or 0 in pa or len(ra) != reactant.GetNumAtoms()
        or len(pa) != product.GetNumAtoms() or set(ra) != set(pa)
    ):
        raise ValueError("atom_mapping_mismatch")
    for key in ra:
        a, b = ra[key], pa[key]
        if (a.GetAtomicNum(), a.GetIsotope(), a.GetTotalNumHs()) != (
            b.GetAtomicNum(), b.GetIsotope(), b.GetTotalNumHs()
        ):
            raise ValueError("atom_or_hydrogen_change")
    if any(a.GetNumRadicalElectrons() for m in (reactant, product) for a in m.GetAtoms()):
        raise ValueError("radical_endpoint")

    def bonds(mol):
        return {
            tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))):
                b.GetBondTypeAsDouble()
            for b in mol.GetBonds()
        }

    before, after = bonds(reactant), bonds(product)
    if len(set(after) - set(before)) != 2 or set(before) - set(after):
        raise ValueError("not_two_bond_addition")
    if len(Chem.GetMolFrags(product)) != 1:
        raise ValueError("product_not_single_adduct")
    added = set(after) - set(before)
    if any(after[edge] != 1 for edge in added):
        raise ValueError("new_bond_not_single")
    endpoints = set().union(*map(set, added))
    if len(endpoints) != 4:
        raise ValueError("non_distinct_endpoints")
    fragments = Chem.GetMolFrags(reactant, asMols=True)
    if len(fragments) not in (1, 2):
        raise ValueError("spectator_or_extra_reactant")

    # Kekule alternatives avoid losing aromatic dienes due to arbitrary
    # resonance bond placement. Candidate connectivity is already restricted.
    def forms(mol):
        return resonance_forms(mol, max_structures=32, aromatic_only=True)

    matches = set()
    for rm in forms(reactant):
        old = bonds(rm)
        neighbors = {}
        for a, b in old:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
        paths = []

        def walk(path, neighbors, paths):
            if len(path) == 4:
                if path[-1] in endpoints and path[0] < path[-1]:
                    paths.append(path)
                return
            for nxt in neighbors.get(path[-1], ()):
                if nxt not in path:
                    walk((*path, nxt), neighbors, paths)

        for start in endpoints:
            walk((start,), neighbors, paths)
        for pm in forms(product):
            new = bonds(pm)
            changed = {edge for edge in old.keys() | new.keys() if old.get(edge) != new.get(edge)}
            for diene in paths:
                d_edges = [tuple(sorted(e)) for e in zip(diene, diene[1:], strict=False)]
                if [old[e] for e in d_edges] != [2, 1, 2]:
                    continue
                if [new.get(e) for e in d_edges] != [1, 2, 1]:
                    continue
                ene = tuple(sorted(endpoints - {diene[0], diene[-1]}))
                if len(ene) != 2 or set(ene) & set(diene) or old.get(ene) not in (2, 3):
                    continue
                if new.get(ene) != old[ene] - 1:
                    continue
                if any(len(set(edge) & set(ene)) != 1 for edge in added):
                    continue
                if changed != added | set(d_edges) | {ene}:
                    continue
                matches.add((ene, diene))
    if len(matches) != 1:
        raise ValueError("no_unique_six_center_4plus2")
    ene, diene = next(iter(matches))
    result = {
        "product_smiles": canonical(right),
        "ene_reactive_atom_maps": list(ene), "diene_reactive_atom_maps": list(diene),
        "topology": "intramolecular" if len(fragments) == 1 else "intermolecular",
    }
    if len(fragments) == 1:
        result["tethered_reactant_smiles"] = canonical(left)
    else:
        roles = {}
        for frag in fragments:
            maps = {a.GetAtomMapNum() for a in frag.GetAtoms()}
            if set(ene) <= maps and not set(diene) & maps:
                roles["ene_smiles"] = canonical(Chem.MolToSmiles(frag))
            elif set(diene) <= maps and not set(ene) & maps:
                roles["diene_smiles"] = canonical(Chem.MolToSmiles(frag))
        if len(roles) != 2:
            raise ValueError("reactive_sites_do_not_match_components")
        result.update(roles)
    return result


def classify_batch(rows: list[tuple[int, dict]]) -> tuple[list[dict], dict]:
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")
    accepted, rejected = [], Counter()
    for n, raw in rows:
        reaction = raw["reaction_smiles"]
        left, right = reaction.split(">>")
        found = []
        reasons = []
        for direction, lhs, rhs in (("forward", left, right), ("reverse", right, left)):
            if rhs.count(".") != 0 or lhs.count(".") > 1:
                reasons.append("molecularity_not_DA")
                continue
            try:
                fields = isolated_da(lhs + ">>" + rhs)
                found.append({
                    **fields, "source_row": n, "source_id": raw["reaction_id"],
                    "source_direction_for_DA": direction,
                    "source_reaction_smiles": reaction, "reaction_smiles": lhs + ">>" + rhs,
                    "raw_source_record": raw,
                })
            except ValueError as error:
                reasons.append(str(error))
        if len(found) == 1:
            accepted.extend(found)
        else:
            rejected[";".join(sorted(set(reasons))) or "ambiguous_both_directions"] += 1
    return accepted, dict(rejected)


def extract(source: Path, metadata: Path, out: Path, workers: int) -> dict:
    manifest = json.loads(metadata.read_text())
    expected = next(x for x in manifest["files"] if x["key"] == source.name)
    if source.stat().st_size != expected["size"]:
        raise ValueError("Refusing to scan a partial source")
    if hashlib.md5(source.read_bytes()).hexdigest() != expected["checksum"].split(":")[1]:
        raise ValueError("Source checksum does not match Zenodo metadata")
    out.mkdir(parents=True, exist_ok=False)
    records, reasons = [], Counter()
    count = 0
    with source.open() as handle, ProcessPoolExecutor(max_workers=workers) as pool:
        rows = enumerate(csv.DictReader(handle), 2)

        def batches():
            while batch := list(islice(rows, 1000)):
                yield batch

        batches_iter = batches()
        # Bound queued source dictionaries when scanning multi-million-row assets.
        while window := list(islice(batches_iter, workers * 4)):
            for result, rejected in pool.map(classify_batch, window, chunksize=1):
                records.extend(result)
                reasons.update(rejected)
                count += len(result) + sum(rejected.values())
                if count % 20000 == 0:
                    print(json.dumps({"scanned": count, "DA_records": len(records)}), flush=True)
    for row in records:
        row.update({
            "dataset": "reaction_qm_b3lyp" if source.name.startswith("B3LYP") else "reaction_qm_gfn2",
            "source_file": source.name,
            "paper_doi": "10.1038/s41597-026-07325-w",
            "dataset_doi": manifest["doi"],
            "mechanism_evidence": "Source reports one imaginary mode and IRC-linked endpoints. "
                                  "Individual trajectories not independently re-audited.",
        })
    dump_jsonl(out / "observations.jsonl", records)
    summary = {
        "source_file": source.name, "source_records": count,
        "identified_isolated_DA_records": len(records),
        "topologies": dict(Counter(r["topology"] for r in records)),
        "source_directions": dict(Counter(r["source_direction_for_DA"] for r in records)),
        "nonmatching_rows_by_reason": dict(reasons),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "classification": "Exact isolated 4+2 changes with six distinct reactive atoms, no "
                          "spectators, atom inventory or H migration; both source directions scanned.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.metadata, args.out, args.workers), indent=2))
