"""Recover source-coded iEDDA observations and provisional geometry identities."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds


def extract(source: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    text = (
        (source / "ravasco-si.txt")
        .read_text()
        .split("8. Cartesian coordinates")[-1]
        .split("9. References")[0]
    )
    label_pattern = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]*-\d+|sTz|sTri)$")
    blocks, block, role, page = [], None, "ene", 40
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("8.2"):
            role = "diene"
        if re.fullmatch(r"S\d+", line):
            page = int(line[1:])
        if label_pattern.fullmatch(line):
            block = {"source_id": line, "role": role, "pdf_page": page, "xyz": []}
            blocks.append(block)
        elif block is not None and re.fullmatch(
            r"\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+", line
        ):
            z, *coords = line.split()
            block["xyz"].append(
                Chem.GetPeriodicTable().GetElementSymbol(int(z)) + " " + " ".join(coords)
            )
    duplicates = {k for k, n in Counter(b["source_id"] for b in blocks).items() if n > 1}
    for index, block in enumerate(blocks):
        block["geometry_id"] = f"ravasco_geometry_{index + 1}"
        xyz = f"{len(block['xyz'])}\n{block['source_id']}\n" + "\n".join(block.pop("xyz")) + "\n"
        block["xyz_block"] = xyz
        block["status"] = "provisional_neutral_geometry_reconstruction"
        if block["source_id"] in duplicates:
            block["ambiguous_source_label"] = True
        try:
            mol = Chem.MolFromXYZBlock(xyz)
            rdDetermineBonds.DetermineBonds(mol, charge=0)
            block["smiles"] = Chem.MolToSmiles(Chem.RemoveHs(mol))
            block["assumed_total_charge"] = 0
        except Exception as error:
            block["error"] = str(error)
    table_rows = []
    numeric_errors = []
    for table in json.loads((source / "ravasco-tables-positioned.json").read_text()):
        for index, row in enumerate(table["rows"]):
            if len(row) != 11:
                continue
            ene, diene = (re.sub(r"\s", "", x) for x in row[:2])
            if not label_pattern.fullmatch(ene) or not label_pattern.fullmatch(diene):
                continue
            record = {
                "ene_source_id": ene,
                "diene_source_id": diene,
                "solvent": row[2].strip(),
                "temperature_C": row[3].strip(),
                "k2_M-1_s-1": row[4].strip(),
                "activation_kcal_mol": row[5].strip(),
                "primary_reference_as_printed": row[9].strip(),
                "model_split_as_printed": row[10].strip(),
                "pdf_page": table["pdf_page"],
                "table_row": index + 1,
            }
            try:
                for column in ("temperature_C", "k2_M-1_s-1", "activation_kcal_mol"):
                    float(record[column])
            except ValueError:
                numeric_errors.append(record)
            table_rows.append(record)
    dedup = defaultdict(list)
    for record in table_rows:
        # Repeated observations across figures are not new measurements.
        key = tuple(
            record[c]
            for c in (
                "ene_source_id",
                "diene_source_id",
                "solvent",
                "temperature_C",
                "k2_M-1_s-1",
                "activation_kcal_mol",
                "primary_reference_as_printed",
            )
        )
        dedup[key].append(record)
    unique = []
    for group in dedup.values():
        record = dict(group[0])
        record["all_occurrences"] = [
            {"pdf_page": r["pdf_page"], "table_row": r["table_row"]} for r in group
        ]
        record["status"] = "source_coded_observation_pending_mechanism_and_structure_audit"
        temperature = float(record["temperature_C"]) + 273.15
        rate = float(record["k2_M-1_s-1"])
        calculated = (
            0.00198720425864083
            * temperature
            * math.log(1.380649e-23 * temperature / (6.62607015e-34 * rate))
        )
        record["eyring_delta_kcal_mol"] = calculated - float(record["activation_kcal_mol"])
        record["eyring_inconsistent_above_0p03"] = abs(record["eyring_delta_kcal_mol"]) > 0.03
        unique.append(record)
    ids = {b["source_id"] for b in blocks}
    unresolved = sorted(
        {
            r[k]
            for r in table_rows
            for k in ("ene_source_id", "diene_source_id")
            if r[k] not in ids or r[k] in duplicates
        }
    )
    summary = {
        "geometry_entries": len(blocks),
        "ene_geometry_entries": sum(b["role"] == "ene" for b in blocks),
        "diene_geometry_entries": sum(b["role"] == "diene" for b in blocks),
        "geometry_conversion_failures": sum("error" in b for b in blocks),
        "ambiguous_geometry_labels": sorted(duplicates),
        "table_rows_across_figures": len(table_rows),
        "deduplicated_source_coded_observations": len(unique),
        "source_coded_ene": len({r["ene_source_id"] for r in unique}),
        "source_coded_diene": len({r["diene_source_id"] for r in unique}),
        "source_coded_pairs": len({(r["ene_source_id"], r["diene_source_id"]) for r in unique}),
        "unresolved_geometry_labels": unresolved,
        "numeric_parse_failures": len(numeric_errors),
        "eyring_inconsistencies_above_0p03_kcal_mol": sum(
            r["eyring_inconsistent_above_0p03"] for r in unique
        ),
        "source_doi": "10.1021/jacs.9b11948",
        "geometry_policy": "Neutral charge is provisional. No failed/ambiguous identity is imputed.",
        "scope_policy": "Excluded from the mechanism-qualified molecular union pending audit.",
        "label_policy": "TCH-01/02 versus TCH-1/2 are preserved as printed; "
        "Tri-15 and duplicated Tri-25 remain unresolved.",
        "kinetic_policy": "Preserve printed rate and barrier independently. "
        "Eyring discrepancies are flagged, never corrected automatically.",
    }
    for name, data in (
        ("geometries-provisional.json", blocks),
        ("source-coded-observations.json", unique),
        ("numeric-exceptions.json", numeric_errors),
        ("summary.json", summary),
    ):
        (out / name).write_text(json.dumps(data, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.out), indent=2))
