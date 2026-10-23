"""Transcribe source TS blocks and explicitly documented scheme connectivity."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds, rdMolDescriptors

from .da_space import dump_jsonl
from .reaction_table import csv_table

COORDINATE = re.compile(
    r"^\s*([A-Z][a-z]?)\s+([-+]?\d*\.\d+)\s+([-+]?\d*\.\d+)\s+([-+]?\d*\.\d+)\s*$"
)


def parse_blocks(text: str) -> list[dict]:
    """Keep repeated source labels distinct and never interpret total E as a barrier."""
    records = []
    current = None
    page, context = 0, ""
    for line in text.splitlines():
        if line.startswith("PDF PAGE "):
            page = int(line.split()[-1])
        if re.match(r"^R[1-4] Substituent", line.strip()):
            context = line.strip()
        if line.startswith("TS_"):
            if current is not None:
                records.append(current)
            current = {
                "source_label": line.strip(), "source_section": context,
                "page_start": page, "page_end": page, "coordinates": [],
            }
        elif current is not None:
            match = COORDINATE.fullmatch(line)
            if match:
                current["coordinates"].append(list(match.groups()))
                current["page_end"] = page
            match = re.search(r"E\(RM062X\)=\s*([-\d.]+)", line)
            if match:
                if "electronic_energy_hartree" in current:
                    raise ValueError("Multiple electronic energies in one TS block")
                current["electronic_energy_hartree"] = float(match[1])
            match = re.search(r"Imaginary Freq\s*=\s*(\d+)", line)
            if match:
                current["reported_imaginary_frequency_count"] = int(match[1])
    if current is not None:
        records.append(current)
    for index, record in enumerate(records, 1):
        if not record["coordinates"] or "electronic_energy_hartree" not in record:
            raise ValueError(f"Incomplete TS block {index}")
        if record.get("reported_imaginary_frequency_count") != 1:
            raise ValueError(f"Source does not report a single imaginary mode: block {index}")
        record["source_block"] = index
        record["coordinate_units"] = "angstrom"
    return records


def xyz_text(record: dict) -> str:
    return (
        str(len(record["coordinates"])) + "\n" + record["source_label"] + "\n"
        + "\n".join(" ".join(row) for row in record["coordinates"]) + "\n"
    )


def reactant_graph(record: dict, factors: list[float]) -> tuple[Chem.Mol, str]:
    """Require identical neutral reactant connectivity over all supplied cutoffs.

    A TS geometry is not an equilibrium reactant geometry. This operation only
    transcribes its intact covalent graph; stereochemistry is left unresolved.
    """
    if len(factors) < 2 or len(set(factors)) != len(factors):
        raise ValueError("At least two distinct connectivity cutoffs are required")
    candidates = []
    for factor in factors:
        mol = Chem.MolFromXYZBlock(xyz_text(record))
        if mol is None:
            raise ValueError("Invalid source coordinates")
        rdDetermineBonds.DetermineBonds(
            mol, charge=0, covFactor=factor, useVdw=True, embedChiral=False,
        )
        if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            raise ValueError("Neutral closed-shell transcription failed")
        candidates.append((mol, Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=True)))
    if len({smiles for _, smiles in candidates}) != 1:
        raise ValueError("Connectivity is sensitive to the supplied cutoffs")
    return candidates[0]


def scheme_product(reactant: Chem.Mol, specification: dict) -> str:
    """Apply only atom-indexed bond transcription supplied by a reviewed scheme.

    This is not product enumeration or endpoint optimization. The source scheme,
    selected source blocks, element order, and edits are external evidence.
    """
    prefix = [a.GetSymbol() for a in reactant.GetAtoms()][:len(specification["element_prefix"])]
    if prefix != specification["element_prefix"]:
        raise ValueError("Source atom order differs from the reviewed scheme")
    before = rdMolDescriptors.CalcMolFormula(reactant)
    mol = Chem.RWMol(reactant)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE}
    for first, second, order in specification["set_bonds"]:
        bond = mol.GetBondBetweenAtoms(first, second)
        if bond is None:
            raise ValueError("Scheme edit references a missing source bond")
        bond.SetBondType(orders[order])
    for first, second in specification["add_bonds"]:
        if mol.GetBondBetweenAtoms(first, second) is not None:
            raise ValueError("Scheme new bond is already present")
        mol.AddBond(first, second, Chem.BondType.SINGLE)
    product = mol.GetMol()
    Chem.SanitizeMol(product)
    Chem.RemoveStereochemistry(product)
    if rdMolDescriptors.CalcMolFormula(product) != before:
        raise ValueError("Scheme transcription changes the molecular formula")
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in product.GetAtoms()):
        raise ValueError("Scheme transcription violates neutral closed-shell valence")
    return Chem.MolToSmiles(Chem.RemoveHs(product), isomericSmiles=True)


def build(source: Path, pdf: Path, spec_path: Path, out: Path) -> dict:
    specification = json.loads(spec_path.read_text())
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != specification["source_pdf_sha256"]:
        raise ValueError("Source PDF checksum differs from the reviewed scheme binding")
    records = parse_blocks(source.read_text())
    if len(records) != specification["expected_source_blocks"]:
        raise ValueError("TS block accounting differs from the reviewed source")
    out.mkdir(parents=True, exist_ok=False)
    (out / "coordinates").mkdir()
    observations = []
    for record in records:
        block = record["source_block"]
        coordinate_path = f"coordinates/ts-{block:03d}.xyz"
        (out / coordinate_path).write_text(xyz_text(record))
        record["coordinate_file"] = coordinate_path
        record["scope_status"] = "source_TS_comparator_product_not_transcribed"
        record.update(specification.get("comparator_roles", {}).get(str(block), {}))
        record["sources"] = specification["sources"]
        mol, smiles = reactant_graph(record, specification["connectivity_cutoffs"])
        record["reactant_smiles"] = smiles
        record["formula"] = rdMolDescriptors.CalcMolFormula(mol)
        record["atom_count"] = mol.GetNumAtoms()
        if block not in specification["scheme_blocks"]:
            continue
        product = scheme_product(mol, specification["scheme_transcription"])
        record.update(
            reactant_smiles=smiles, product_smiles=product,
            scope_status="reported_concerted_uncatalyzed",
            ene="Allene site in " + record["source_label"],
            diene="Arene site in " + record["source_label"], product=product,
        )
        observations.append({
            "dataset": specification["dataset"],
            "source_locator": f"SI:page={record['page_start']}-{record['page_end']}:block={block}",
            "sources": specification["sources"],
            "papers": ["https://doi.org/" + specification["paper_doi"]],
            "topology": "intramolecular", "ene_smiles": "", "diene_smiles": "",
            "tethered_reactant_smiles": smiles, "product_smiles": product,
            "product_status": "source_scheme_connectivity_not_optimized_endpoint",
            "identity_resolution": "source_scheme_connectivity_stereochemistry_not_digitized",
            "scope_status": "reported_concerted_uncatalyzed",
            "ene_source_label": "Allene alkene in " + record["source_label"],
            "diene_source_label": "Arene four-carbon path in " + record["source_label"],
            "method": specification["method"], "pathway": record["source_label"],
            "scope_evidence": specification["scope_evidence"],
            "notes": "Reactant intact covalent graph from source TS coordinates; product "
                     "connectivity transcribed from SI Scheme S1 using documented atom indices. "
                     "No optimized endpoint supplied and no product stereochemistry inferred. "
                     "SI electronic energy is an absolute TS energy, not an activation barrier. "
                     "Source label/section inconsistencies are preserved in the TS ledger.",
            "ts_electronic_energy_hartree": record["electronic_energy_hartree"],
            "ts_coordinate_file": str(out / coordinate_path),
            "ts_imaginary_frequency_count": record["reported_imaginary_frequency_count"],
            "raw_source_record": record,
        })
    dump_jsonl(out / "ts-records.jsonl", records)
    dump_jsonl(out / "observations.jsonl", observations)
    csv_table(out / "ts-records.csv", records, [
        "ene", "diene", "product", "sources",
        "source_label", "source_section", "page_start", "page_end", "source_block",
        "electronic_energy_hartree", "reported_imaginary_frequency_count",
        "scope_status", "reactant_smiles", "product_smiles", "formula", "atom_count", "coordinate_file",
    ])
    summary = {
        "source_TS_blocks": len(records), "scheme_transcribed_observations": len(observations),
        "unique_scheme_reactants": len({r["tethered_reactant_smiles"] for r in observations}),
        "record_statuses": dict(Counter(r["scope_status"] for r in records)),
        "source_bindings": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                            for p in (source, pdf, spec_path)],
        "energy_policy": "Absolute electronic TS energies in hartree; no barriers inferred.",
        "identity_policy": "Source Scheme S1 connectivity; endpoint geometry and product stereo unresolved.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.pdf, args.spec, args.out), indent=2))
