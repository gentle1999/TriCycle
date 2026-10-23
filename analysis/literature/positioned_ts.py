"""Recover multi-column TS evidence without completing missing products."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from .da_space import dump_jsonl
from .reaction_table import csv_table
from .ts_inventory import reactant_graph, xyz_text

ENERGY = re.compile(r"^(?:HF|Energy)\s*=\s*(-?\d+\.\d+)\s*$")
COORDINATE = re.compile(
    r"^([A-Z][a-z]?|\d+)\s+([-+]?\d*\.\d+)\s+"
    r"([-+]?\d*\.\d+)\s+([-+]?\d*\.\d+)\s*$"
)


def lane_text(line: dict, bounds: list[float], gap: float) -> str:
    """Rejoin PDF characters, retaining physical word gaps within one column."""
    result, previous = "", None
    for text, left, right in sorted(line["chars"], key=lambda c: c[1]):
        if not bounds[0] <= left < bounds[1]:
            continue
        if previous is not None and left - previous > gap:
            result += " "
        result += text
        previous = right
    return result.strip()


def parse_positioned(payload: dict, specification: dict) -> list[dict]:
    """Recover independently counted blocks and their spatial source labels.

    Layout bindings and any reviewed digit-preserving joins are explicit input
    evidence. Missing coordinates, ambiguous labels and unmatched repairs fail.
    The source's abstract count is not used to truncate the literal inventory.
    """
    records, events = [], []
    current, labels = {}, {}
    section = None
    applied = Counter()
    for page in payload["pages"]:
        number = page["page"]
        for line in page["lines"]:
            if line["top"] > specification["max_top"]:
                continue
            match = re.match(r"SECTION (\d+)\.", line["text"])
            if match:
                section = match[1]
                labels = {}
            if section not in specification["sections"]:
                continue
            config = specification["sections"][section]
            if "case_bounds" in config:
                text = lane_text(line, config["case_bounds"], specification["character_gap"])
                match = re.match(config["case_pattern"], text)
                if match and not re.search(specification["ignored_label_pattern"], line["text"]):
                    events.append({"section": section, "position": number * 1000 + line["top"],
                                   "case": match[1]})
            for lane, bounds in enumerate(config["columns"]):
                text = lane_text(line, bounds, specification["character_gap"])
                if "direct_label_pattern" in config and re.fullmatch(config["direct_label_pattern"], text):
                    labels[lane] = text
                match = ENERGY.fullmatch(text)
                if match:
                    record = {
                        "source_section": int(section), "source_lane": lane,
                        "page_start": number, "page_end": number, "top": line["top"],
                        "electronic_energy_hartree": float(match[1]),
                        "coordinates": [], "coordinate_units": "angstrom",
                        "source_label": labels.get(lane, ""),
                        "pathway": config["pathways"][lane],
                    }
                    if "direct_label_pattern" in config:
                        if not record["source_label"]:
                            raise ValueError("A direct TS label is missing")
                        record["pathway"] = record["source_label"].split("-")[0]
                    records.append(record)
                    current[lane] = record
                record = current.get(lane)
                if record is None:
                    continue
                for index, repair in enumerate(specification["numeric_token_joins"]):
                    if number == repair["page"] and lane == repair["lane"] and repair["before"] in text:
                        if re.sub(r"\s", "", repair["before"]) != repair["after"]:
                            raise ValueError("A numeric join changes source digits")
                        record.setdefault("transcription_notes", []).append(text)
                        text = text.replace(repair["before"], repair["after"])
                        applied[index] += 1
                match = COORDINATE.fullmatch(text)
                if match:
                    atom, *coordinates = match.groups()
                    if atom.isdigit():
                        number_atom = int(atom)
                        if not 1 <= number_atom <= 118:
                            raise ValueError("Invalid source atomic number")
                        atom = Chem.GetPeriodicTable().GetElementSymbol(number_atom)
                    record["coordinates"].append([atom, *coordinates])
                    record["page_end"] = number
                elif text.isdigit() and "atom_count" not in record:
                    record["atom_count"] = int(text)
                match = re.fullmatch(r"ZPVE\s*=\s*(\d+\.\d+)", text)
                if match:
                    record["zpve_hartree"] = float(match[1])

    for section, config in specification["sections"].items():
        groups = []
        for record in (r for r in records if r["source_section"] == int(section)):
            position = record["page_start"] * 1000 + record["top"]
            if not groups or abs(groups[-1]["position"] - position) > specification["row_tolerance"]:
                groups.append({"position": position, "records": [], "labels": []})
            groups[-1]["records"].append(record)
        if "case_bounds" not in config:
            continue
        for event in (e for e in events if e["section"] == section):
            matches = [g for g in groups if g["position"] <= event["position"] + specification["row_tolerance"]]
            if not matches:
                raise ValueError("Source case label has no preceding TS row")
            matches[-1]["labels"].append(event["case"])
        for group in groups:
            if len(group["labels"]) != 1:
                raise ValueError("Source TS row has an ambiguous case label")
            for record in group["records"]:
                record["source_case"] = group["labels"][0]
                record["source_label"] = group["labels"][0] + " " + record["pathway"]
    actual = Counter(str(r["source_section"]) for r in records)
    if dict(actual) != specification["expected_counts_by_section"]:
        raise ValueError("Literal coordinate block accounting differs from the reviewed source")
    if any(applied[i] != 1 for i in range(len(specification["numeric_token_joins"]))):
        raise ValueError("A reviewed numeric token join was not applied exactly once")
    for index, record in enumerate(records, 1):
        if len(record["coordinates"]) != record.get("atom_count") or "zpve_hartree" not in record:
            raise ValueError(f"Incomplete source TS block {index}")
        record["source_block"] = index
    return records


def build(positioned: Path, pdf: Path, spec: Path, out: Path) -> dict:
    specification = json.loads(spec.read_text())
    payload = json.loads(positioned.read_text())
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    if digest != specification["source_pdf_sha256"] or digest != payload["pdf_sha256"]:
        raise ValueError("Source PDF checksum binding differs")
    records = parse_positioned(payload, specification)
    out.mkdir(parents=True, exist_ok=False)
    (out / "coordinates").mkdir()
    for record in records:
        section = str(record["source_section"])
        config = specification["sections"][section]
        label = config["case_prefix"] + record["source_label"]
        record.update(
            ene=config["ene_label"] + " " + label,
            diene=config["diene_label"],
            product="Unresolved product graph; source TS: " + label,
            sources=specification["sources"], method=specification["method"],
            topology=config["topology"],
            product_status="source_pathway_label_product_graph_not_transcribed",
            scope_status="reported_concerted_product_unresolved",
            reactant_smiles="", ene_smiles="", diene_smiles="", formula="",
            graph_status="unresolved", notes="Absolute TS electronic E and ZPVE in hartree; "
            "no activation barrier inferred. Source product graph, product stereo and "
            "individual frequency count not recovered. Whole intramolecular substrate retained.",
        )
        record["coordinate_file"] = f"coordinates/ts-{record['source_block']:03d}.xyz"
        (out / record["coordinate_file"]).write_text(xyz_text(record))
        try:
            mol, smiles = reactant_graph(record, specification["connectivity_cutoffs"])
        except (ValueError, RuntimeError) as error:
            record["graph_error"] = str(error)
        else:
            record.update(reactant_smiles=smiles, formula=rdMolDescriptors.CalcMolFormula(mol),
                          graph_status="neutral_connectivity_cutoff_agreement_stereo_unresolved")
            if config["topology"] == "intermolecular":
                fragments = smiles.split(".")
                if len(fragments) == 2 and "C=CC=C" in fragments:
                    fragments.remove("C=CC=C")
                    record.update(ene_smiles=fragments[0], diene_smiles="C=CC=C",
                                  ene=fragments[0], diene="C=CC=C")
    dump_jsonl(out / "ts-records.jsonl", records)
    columns = ["ene", "diene", "product", "sources", "source_section", "source_label",
               "page_start", "page_end", "source_block", "pathway", "electronic_energy_hartree",
               "zpve_hartree", "method", "atom_count", "reactant_smiles", "ene_smiles",
               "diene_smiles", "formula", "graph_status", "product_status", "scope_status",
               "coordinate_file", "notes"]
    csv_table(out / "ts-records.csv", records, columns)
    summary = {
        "literal_coordinate_blocks": len(records), "blocks_by_section": dict(Counter(r["source_section"] for r in records)),
        "source_reported_TS_count": specification["source_reported_TS_count"],
        "count_difference_status": "Unreconciled; literal SI blocks are not unique reactions or an abstract-count correction.",
        "source_reuse_references": specification["source_reuse_references"],
        "graph_statuses": dict(Counter(r["graph_status"] for r in records)),
        "unique_reactant_connectivity_projections": len({r["reactant_smiles"] for r in records if r["reactant_smiles"]}),
        "product_graphs_transcribed": 0, "eligible_main_rows_added": 0,
        "source_bindings": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in [positioned, pdf, spec]],
        "energy_policy": "Absolute DFT electronic TS energy and separate ZPVE, both hartree. Gaussian HF labels do not change the B3LYP method. No inferred barrier.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "workbook-data.json").write_text(json.dumps({"sheets": [{"name": "TSrecords", "columns": columns, "rows": records}]}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["positioned", "pdf", "spec", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(build(arguments.positioned, arguments.pdf, arguments.spec, arguments.out), indent=2))
