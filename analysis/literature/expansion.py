"""Inventory additional DA archives without promoting unresolved mechanisms.

Gaussian ground states, enumerated retro-DA inputs, and printed energy tables
are different evidence types. None alone proves a concerted reaction pathway.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import rdDetermineBonds

from .da_space import canonical, connectivity, da_roles, dump_jsonl


def gaussian_ground_state(text: str) -> dict:
    """Recover connectivity from a normally terminated closed-shell minimum."""
    if "Normal termination of Gaussian" not in text[-2000:]:
        raise ValueError("No final normal termination")
    charge, multiplicity = [
        tuple(map(int, m))
        for m in re.findall(r"Charge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", text)
    ][-1]
    if multiplicity != 1:
        raise ValueError("Not a closed-shell singlet")
    blocks = re.findall(
        r"(?:Standard|Input) orientation:\s*\n\s*-+\n.*?\n.*?\n\s*-+\n(.*?)\n\s*-+",
        text,
        re.S,
    )
    if not blocks:
        raise ValueError("No Cartesian orientation")
    lines = [line.split() for line in blocks[-1].splitlines()]
    if any(len(line) != 6 for line in lines):
        raise ValueError("Malformed Cartesian orientation")
    atoms = [
        f"{Chem.GetPeriodicTable().GetElementSymbol(int(row[1]))} "
        + " ".join(row[3:])
        for row in lines
    ]
    frequencies = [
        float(value)
        for line in re.findall(r"Frequencies --([^\n]+)", text)
        for value in line.split()
    ]
    if not frequencies or min(frequencies) < 0:
        raise ValueError("Absent frequencies or imaginary frequency in ground state")
    mol = Chem.MolFromXYZBlock(f"{len(atoms)}\n\n" + "\n".join(atoms) + "\n")
    # Use the reported charge; do not assume neutral molecules.
    rdDetermineBonds.DetermineBonds(mol, charge=charge, embedChiral=False)
    if Chem.GetFormalCharge(mol) != charge or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Charge mismatch or disconnected ground state")
    smiles = connectivity(canonical(Chem.MolToSmiles(mol)))
    return {
        "connectivity_smiles": smiles,
        "charge": charge,
        "multiplicity": multiplicity,
        "minimum_frequency_cm-1": min(frequencies),
        "identity_resolution": "coordinate_derived_connectivity_only",
    }


def retro_candidates(smiles: str) -> list[dict]:
    """Enumerate cyclohexene cuts, retaining atom correspondence and roles.

    These are reconstructed candidates, not evidence of successful calculations.
    Intramolecular cuts stay intact instead of being split into fake substrates.
    """
    product = Chem.MolFromSmiles(smiles)
    if product is None:
        raise ValueError("Invalid source SMILES")
    for atom in product.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
    query = Chem.MolFromSmarts("C1=CCCCC1")
    records = []
    for match in product.GetSubstructMatches(query, useChirality=True):
        a, b, c, d, e, f = match
        reactant = Chem.RWMol(product)
        reactant.RemoveBond(c, d)
        reactant.RemoveBond(e, f)
        reactant.GetBondBetweenAtoms(a, b).SetBondType(Chem.BondType.SINGLE)
        for i, j in ((b, c), (d, e), (f, a)):
            reactant.GetBondBetweenAtoms(i, j).SetBondType(Chem.BondType.DOUBLE)
        # Retain untouched stereocentres, clear centres that become sp2.
        for index in match:
            reactant.GetAtomWithIdx(index).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        Chem.SanitizeMol(reactant)
        reaction = Chem.MolToSmiles(reactant) + ">>" + Chem.MolToSmiles(product)
        row = {"reaction_smiles": reaction, "source_ring_atom_indices": list(match)}
        if len(Chem.GetMolFrags(reactant)) == 1:
            row.update(
                topology="intramolecular",
                reactant_connectivity=connectivity(canonical(Chem.MolToSmiles(reactant))),
            )
        else:
            ene, diene = da_roles(reaction)
            row.update(
                topology="intermolecular",
                ene_connectivity=connectivity(ene),
                diene_connectivity=connectivity(diene),
            )
        records.append(row)
    return records


def bath_inventory(source: Path, out: Path) -> dict:
    root = source / "bath2023"
    geometries, errors, records = [], [], []
    by_enum = {}
    for path in sorted(root.glob("data_archive/wb97xd_def2tzvp/*/gs*/*.out")):
        row = {"source_file": str(path.relative_to(source)), "source_id": path.stem}
        try:
            row.update(gaussian_ground_state(path.read_text()))
            # Reoptimization suffixes do not change the source's base identifier.
            key = re.sub(r"_reopt\d*$", "", path.stem)
            by_enum.setdefault((path.parts[-3], key), []).append(row)
            geometries.append(row)
        except Exception as error:
            errors.append({**row, "reason": str(error)})
    members = json.loads((root / "archive-index.json").read_text())["members"]
    dft_ts = {
        (item["name"].split("/")[2], re.sub(r"_reopt\d*$", "", Path(item["name"]).stem))
        for item in members
        if "/wb97xd_def2tzvp/" in item["name"] and "/ts" in item["name"]
        and item["name"].endswith(".out")
    }
    for path in sorted((root / "data_archive/dictionaries").glob("*.csv")):
        enum = path.stem.split("_")[0]
        for line, raw in enumerate(csv.DictReader(path.open(encoding="utf-8-sig")), 2):
            row = {
                "dataset": "espley_2023_archive",
                "source_file": str(path.relative_to(source)),
                "source_row": line,
                "source_fields": raw,
                "source_doi": "10.1039/D3DD00085K",
                "evidence": "pending_curated_subset_and_pathway_match",
                "topology": "intramolecular" if "GS" in raw else "intermolecular",
                "dft_ts_members_present": {
                    k: (enum, v) in dft_ts for k, v in raw.items() if k.startswith("TS")
                },
            }
            for role, field in (
                [("reactant", "GS")] if "GS" in raw
                else [("ene", "GS_dp"), ("diene", "GS_di")]
            ):
                matches = by_enum.get((enum, raw[field]), [])
                if not matches and enum == "enum2" and "_gs_" in raw[field]:
                    # This enumeration's dictionary inserts "_gs_" but its
                    # deposited minimum filenames omit it. Preserve both IDs.
                    filename_id = raw[field].replace("_gs_", "_")
                    matches = by_enum.get((enum, filename_id), [])
                    row[f"{role}_filename_id"] = filename_id
                    row[f"{role}_join_rule"] = "enum2_dictionary_gs_marker_omitted_in_filename"
                identities = {m["connectivity_smiles"] for m in matches}
                if len(identities) == 1:
                    row[f"{role}_connectivity"] = next(iter(identities))
                    row[f"{role}_geometry_files"] = [m["source_file"] for m in matches]
                else:
                    row[f"{role}_identity_issue"] = (
                        "missing minimum" if not identities else "conflicting ground-state graphs"
                    )
            records.append(row)
    dump_jsonl(out / "bath-ground-states.jsonl", geometries)
    dump_jsonl(out / "bath-observations-pending.jsonl", records)
    dump_jsonl(out / "bath-geometry-exceptions.jsonl", errors)
    complete = [
        r for r in records if "ene_connectivity" in r and "diene_connectivity" in r
    ]
    return {
        "dictionary_rows": len(records),
        "ground_state_files_parsed": len(geometries),
        "ground_state_exceptions": len(errors),
        "intermolecular_rows_with_both_graphs": len(complete),
        "intermolecular_connectivity_pairs": len({
            (r["ene_connectivity"], r["diene_connectivity"]) for r in complete
        }),
        "ene_connectivities": len({r["ene_connectivity"] for r in complete}),
        "diene_connectivities": len({r["diene_connectivity"] for r in complete}),
        "intramolecular_rows": sum(r["topology"] == "intramolecular" for r in records),
        "intramolecular_connectivities": len({
            r["reactant_connectivity"] for r in records if "reactant_connectivity" in r
        }),
        "status": "Pending: archive membership does not identify the final concerted training subset.",
    }


def amadar_inventory(source: Path, out: Path) -> dict:
    records, errors = [], []
    rows = list(csv.DictReader((source / "amadar-adducts.csv").open()))
    for line, raw in enumerate(rows, 2):
        try:
            for index, candidate in enumerate(retro_candidates(raw["smiles"]), 1):
                records.append({
                    "dataset": "amadar_2022_input_reconstruction",
                    "source_doi": "10.1186/s13321-022-00618-3",
                    "source_file": "amadar-adducts.csv",
                    "source_row": line,
                    "source_zinc_id": raw["zincid"],
                    "source_product_smiles": raw["smiles"],
                    "local_cut_index": index,
                    "evidence": "enumerated_input_pending_TS_and_mechanism_match",
                    **candidate,
                })
        except Exception as error:
            errors.append({"source_row": line, "source_fields": raw, "reason": str(error)})
    dump_jsonl(out / "amadar-reconstructed-inputs.jsonl", records)
    dump_jsonl(out / "amadar-exceptions.jsonl", errors)
    inter = [r for r in records if r["topology"] == "intermolecular"]
    return {
        "source_adduct_rows": len(rows),
        "reconstructed_cuts": len(records),
        "exceptions": len(errors),
        "topologies": dict(Counter(r["topology"] for r in records)),
        "ene_connectivities": len({r["ene_connectivity"] for r in inter}),
        "diene_connectivities": len({r["diene_connectivity"] for r in inter}),
        "intermolecular_connectivity_pairs": len({
            (r["ene_connectivity"], r["diene_connectivity"]) for r in inter
        }),
        "status": "Input reconstruction only; not 1912 validated concerted calculations.",
    }


def macromol_inventory(source: Path, out: Path) -> dict:
    records = []
    tables = json.loads((source / "macromol2025-tables.json").read_text())
    for table in tables:
        for index, row in enumerate(table["rows"]):
            if row[0] == "Dienophile" or not row[0]:
                continue
            name = row[1]
            # A single wrapped source label was split across three PDF table rows.
            if table["pdf_page"] == 10 and index == 25 and name == "Aminotetrahydroind":
                name = "7-Aminotetrahydro-indolizine"
            stepwise = "(part " in row[2]
            records.append({
                "dataset": "vermeersch_2025",
                "source_doi": "10.1021/acs.macromol.4c01748",
                "source_file": "macromol2025-si.pdf",
                "pdf_page": table["pdf_page"],
                "extracted_table_row": index,
                "ene_source_name": row[0],
                "diene_source_name": name,
                "pathway_source_label": row[2],
                "source_cells": row,
                "energy_units": "kcal/mol",
                "energies": dict(zip(
                    ("complex", "TS", "product", "TS_minus_complex",
                     "TS_minus_product", "product_minus_complex"),
                    map(float, row[3:]), strict=True,
                )),
                "evidence": (
                    "excluded_multistep_entries" if stepwise
                    else "pending_structure_and_mechanism_audit"
                ),
            })
    dump_jsonl(out / "macromol-source-observations.jsonl", records)
    return {
        "printed_energy_rows": len(records),
        "source_named_pairs": len({
            (r["ene_source_name"], r["diene_source_name"]) for r in records
        }),
        "ene_source_labels": len({r["ene_source_name"] for r in records}),
        "diene_source_labels": len({r["diene_source_name"] for r in records}),
        "excluded_multistep_rows": sum(
            r["evidence"] == "excluded_multistep_entries" for r in records
        ),
        "status": "Named rows, not structure-deduplicated identities; abstract reports 130 reactions.",
    }


def extract(source: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    summary = {
        "scope": "Uncatalyzed concerted DA only in accepted space; unresolved additions remain separate.",
        "rdkit_version": rdBase.rdkitVersion,
        "bath_2023": bath_inventory(source, out),
        "amadar_2022": amadar_inventory(source, out),
        "macromol_2025": macromol_inventory(source, out),
        "accepted_space_unchanged": True,
    }
    main_space = source.parent / "space"
    for key, filename in (
        ("bath_2023", "bath-observations-pending.jsonl"),
        ("amadar_2022", "amadar-reconstructed-inputs.jsonl"),
    ):
        rows = [json.loads(line) for line in (out / filename).read_text().splitlines()]
        overlaps = {}
        for role in ("ene", "diene"):
            smiles = sorted({r[f"{role}_connectivity"] for r in rows if f"{role}_connectivity" in r})
            (out / f"{key}-pending-{role}.smi").write_text(
                "".join(f"{s}\t{key}_{role}_{i}\n" for i, s in enumerate(smiles, 1))
            )
            main_file = main_space / f"reported-connectivity-{role}.smi"
            if main_file.exists():
                previous = {line.split()[0] for line in main_file.read_text().splitlines()}
                overlaps[role] = {
                    "overlap_with_accepted_connectivities": len(set(smiles) & previous),
                    "additional_pending_connectivities": len(set(smiles) - previous),
                }
        summary[key]["overlap_with_existing_space"] = overlaps
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    paths = [
        *source.glob("bath2023/**/*.csv"),
        *source.glob("bath2023/**/*.out"),
        source / "bath2023/archive-index.json",
        source / "amadar-adducts.csv",
        source / "macromol2025-tables.json",
        source / "macromol2025-si.pdf",
    ]
    (out / "provenance.json").write_text(json.dumps({
        "extractor_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_hashes": {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.out), indent=2))
