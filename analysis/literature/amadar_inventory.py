"""Join native AMADAR TS blocks to source-numbered, independently supplied endpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from .coordinate_benchmarks import observed_da_match, projection
from .da_space import canonical, dump_jsonl
from .reaction_table import csv_table

HEADER = re.compile(r"^TS (\d+)\s+Imaginary frequency\s*=\s*(\d+(?:\.\d+)?)i\s*$")
NUMBER = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
COORD = re.compile(r"^\s*([A-Z][a-z]?)\s+" + NUMBER + r"\s+" + NUMBER + r"\s+" + NUMBER + r"\s*$")


def parse_ts(text: str) -> list[dict]:
    """Preserve every literal coordinate and reject malformed or duplicate blocks."""
    records = []
    current = None
    for line_number, line in enumerate(text.splitlines(), 1):
        match = HEADER.fullmatch(line)
        if match:
            current = {"source_TS_number": int(match[1]), "imaginary_frequency_magnitude": float(match[2]),
                       "coordinates": [], "header_line": line_number}
            records.append(current)
        elif current is not None and (match := COORD.fullmatch(line)):
            values = list(match.groups())
            if not Chem.GetPeriodicTable().GetAtomicNumber(values[0]) or not all(math.isfinite(float(v)) for v in values[1:]):
                raise ValueError("Invalid TS coordinate")
            current["coordinates"].append(values)
        elif current is not None and line.strip() and line.strip() != "Geometry" and set(line.strip()) != {"."}:
            raise ValueError(f"Unparsed TS content at line {line_number}")
    numbers = [r["source_TS_number"] for r in records]
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError("Empty or duplicate TS numbering")
    if any(not r["coordinates"] or r["imaginary_frequency_magnitude"] <= 0 for r in records):
        raise ValueError("Incomplete TS geometry/frequency")
    return records


def numbering(text: str) -> dict[int, str]:
    rows = [line.split() for line in text.splitlines()[1:] if line.strip()]
    if any(len(row) != 2 or not re.fullmatch(r"Rx\d+p\d+", row[1]) for row in rows):
        raise ValueError("Malformed native numbering table")
    result = {int(n): label for n, label in rows}
    if len(result) != len(rows) or len(set(result.values())) != len(rows):
        raise ValueError("Duplicate native numbering join")
    return result


def inventory(mol: Chem.Mol) -> Counter:
    return Counter(a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms())


def plain_graph(mol: Chem.Mol, *, explicit_hydrogens: bool = False) -> Chem.Mol:
    """Match heavy connectivity and attached-H counts without assigning TS bond orders."""
    out = Chem.RWMol()
    indexes = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        node = Chem.Atom(atom.GetAtomicNum())
        node.SetNoImplicit(True)
        hydrogen_count = (sum(n.GetAtomicNum() == 1 for n in atom.GetNeighbors())
                          if explicit_hydrogens else atom.GetTotalNumHs(includeNeighbors=True))
        # Nonzero isotope labels are internal graph colors, never exported as
        # molecular isotope assignments. They prevent swapping CH and CH2 sites.
        node.SetIsotope(100 + hydrogen_count)
        indexes[atom.GetIdx()] = out.AddAtom(node)
    for bond in mol.GetBonds():
        if bond.GetBeginAtomIdx() in indexes and bond.GetEndAtomIdx() in indexes:
            out.AddBond(indexes[bond.GetBeginAtomIdx()], indexes[bond.GetEndAtomIdx()], Chem.BondType.SINGLE)
    return out.GetMol()


def geometry_match(record: dict, product: str, hits: list[dict], factors: list[float],
                   source_synchronicity: float | None = None) -> dict:
    """Match source graph minus its forming bonds; never create a product record.

    Partial forming bonds can be present under one cutoff and absent under
    another. All other source product edges must match the TS covalent graph.
    Multiple graph mappings or distances remain explicit rather than selected.
    """
    if len(set(factors)) < 2:
        raise ValueError("At least two distinct geometry audit cutoffs required")
    heavy = [r for r in record["coordinates"] if r[0] != "H"]
    # RDKit's XYZ reader rejects some otherwise valid exponent tokens. Original
    # source strings stay untouched in the inventory and exported coordinates.
    xyz = f"{len(record['coordinates'])}\n\n" + "\n".join(
        r[0] + ' ' + ' '.join(format(float(v), '.15f') for v in r[1:]) for r in record['coordinates']
    ) + "\n"
    endpoint = Chem.MolFromSmiles(product)
    results = []
    for factor in factors:
        ts = Chem.MolFromXYZBlock(xyz)
        if ts is None:
            raise ValueError("Invalid coordinate parsing for geometry audit")
        rdDetermineBonds.DetermineConnectivity(ts, useVdw=True, covFactor=factor)
        target = plain_graph(ts, explicit_hydrogens=True)
        matches = []
        for hit in hits:
            cuts = hit["product_cut_atom_indices"]
            for mask in range(4):
                candidate = Chem.RWMol(plain_graph(endpoint))
                for i, (a, b) in enumerate(cuts):
                    if not mask & (1 << i):
                        candidate.RemoveBond(a, b)
                query = candidate.GetMol()
                if target.GetNumAtoms() != query.GetNumAtoms() or target.GetNumBonds() != query.GetNumBonds():
                    continue
                maps = target.GetSubstructMatches(query, uniquify=False, maxMatches=1000)
                if len(maps) == 1000:
                    raise ValueError("Geometry mapping enumeration limit")
                for mapping in maps:
                    distances = sorted(math.dist(
                        list(map(float, heavy[mapping[a]][1:])), list(map(float, heavy[mapping[b]][1:])),
                    ) for a, b in cuts)
                    matches.append((tuple(round(d, 10) for d in distances), abs(distances[0] - distances[1])))
        unique = sorted(set(matches))
        all_candidates = unique
        if source_synchronicity is not None:
            unique = [r for r in unique if abs(r[1] - source_synchronicity) <= 0.0051]
        if len(unique) != 1:
            raise ValueError(f"Missing or ambiguous source endpoint/TS geometry match: {unique[:8]}")
        results.append({"cutoff": factor, "forming_distances": list(unique[0][0]), "synchronicity": unique[0][1],
                        "all_candidate_distance_pairs": [list(r[0]) for r in all_candidates],
                        "source_S_selection_reference": source_synchronicity})
    if len({tuple(r["forming_distances"]) for r in results}) != 1:
        raise ValueError("Source TS mapping changes across audit cutoffs")
    return {"forming_distances": results[0]["forming_distances"], "synchronicity": results[0]["synchronicity"],
            "coordinate_unit_status": "Unit not printed in TS file; Angstrom convention, checked against source Table 1 S where available", "cutoff_audits": results}


def build(source: Path, review: Path, out: Path) -> dict:
    spec = json.loads(review.read_text())
    for name, expected in spec["source_sha256"].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != expected:
            raise ValueError("Reviewed source checksum mismatch")
    with zipfile.ZipFile(source/spec["molecules_archive"]) as archive:
        if archive.testzip() is not None:
            raise ValueError("Source archive CRC failure")
        ts = parse_ts(archive.read("TS.txt").decode())
        joins = numbering(archive.read("Rx_numbering.txt").decode())
        endpoints = list(csv.DictReader(io.StringIO(archive.read("smiles_cycloadducts_and_reactants.csv").decode())))
    with zipfile.ZipFile(source/spec["amadar_archive"]) as archive:
        other = parse_ts(archive.read("TS_geometries.txt").decode())
        def normalize(rows):
            return [{k:v for k,v in r.items() if k != 'header_line'} for r in rows]
        if archive.testzip() is not None or normalize(other) != normalize(ts):
            raise ValueError("Two published TS snapshots are not identical")
    if (len(ts), len(joins), len(endpoints)) != tuple(spec["expected_counts"]):
        raise ValueError("Native source accounting mismatch")
    if set(joins) != {r["source_TS_number"] for r in ts}:
        raise ValueError("TS/numbering coverage mismatch")
    by_id = {r["ID"]: r for r in endpoints}
    if len(by_id) != len(endpoints) or not set(joins.values()) <= by_id.keys():
        raise ValueError("Endpoint IDs do not uniquely join")
    primary = ET.parse(source/spec["mechanism_xml"]).getroot()
    table = primary.find('.//table-wrap[@id="molecules-27-01546-t001"]')
    table_rows = {}
    for tr in table.findall('.//tr')[1:]:
        cells = ["".join(c.itertext()).strip() for c in tr]
        table_rows[int(cells[0][1:])] = dict(zip(
            ("source_reaction_label", "GEDT_e", "reported_S_Angstrom", "activation_value", "Eact1", "Eact2"),
            (cells[0], *map(float, cells[1:])), strict=True,
        ))
    out.mkdir(parents=True, exist_ok=False)
    (out/"coordinates").mkdir()
    observations = []
    for record in ts:
        number = record["source_TS_number"]
        native = joins[number]
        raw = by_id[native]
        inputs = [canonical(raw[k]) for k in ("SMILES(Reactant1)", "SMILES(Reactant2)") if raw[k]]
        product = canonical(raw["SMILES(Cycloadduct)"])
        pmol = Chem.MolFromSmiles(product)
        if inventory(pmol) != Counter(c[0] for c in record["coordinates"]):
            raise ValueError(f"TS/endpoint atom composition mismatch: {native}")
        counts = Counter()
        for s in inputs:
            counts.update(inventory(Chem.MolFromSmiles(s)))
        if counts != inventory(pmol) or sum(Chem.GetFormalCharge(Chem.MolFromSmiles(s)) for s in inputs) != Chem.GetFormalCharge(pmol):
            raise ValueError(f"Unbalanced source endpoint: {native}")
        hits = observed_da_match(inputs, product)
        row = {"dataset": spec["dataset"], "source_TS_number": number, "source_native_ID": native,
               "source_locator": f'TS.txt:TS={number}; Rx_numbering.txt:{native}; source endpoints CSV:row={endpoints.index(raw)+2}',
               "sources": spec["sources"], "papers": spec["sources"],
               "product_smiles": product, "source_reactants": inputs, "source_graph_matches": hits,
               "scope_status": "pending_individual_concerted_pathway_audit", "identity_resolution": "source_stereo",
               "product_status": "source_endpoint_SMILES", "method": "B3LYP/6-31G(d)",
               "imaginary_frequency_magnitude": record["imaginary_frequency_magnitude"],
               "frequency_units_status": "Source magnitude followed by i; cm^-1 by Gaussian convention, unit not printed in TS file",
               "atom_count": len(record["coordinates"]), "coordinate_path": f'coordinates/TS-{number:04d}.xyz',
               "scope_evidence": "Native source-numbered TS with reported imaginary mode; individual mechanism not established by TS presence",
               "raw_source_record": raw, "raw_TS_record": record,
               "notes": "Same literal TS appears in two paper supplements and is one source calculation, not two. Source stereo retained; no endpoint generated."}
        # Alternative spectator resonance descriptions are retained above, but
        # roles must refer to the exact independently supplied input structures.
        source_projections = {projection(s) for s in inputs}
        role_hits = [h for h in hits if h['topology'] == 'intramolecular' or
                     {h['ene_connectivity'],h['diene_connectivity']} <= source_projections]
        row['exact_source_representation_role_matches'] = role_hits
        role_sets = {tuple(sorted((k,v) for k,v in hit.items() if k.endswith('_connectivity'))) for hit in role_hits}
        if not role_hits or len(role_sets) != 1:
            row["structure_audit_error"] = "Missing or ambiguous observed DA role match"
            row["topology"] = "unresolved"
        else:
            row["topology"] = role_hits[0]["topology"]
            if row["topology"] == "intramolecular":
                row["tethered_reactant_smiles"] = inputs[0]
            else:
                for role in ("ene", "diene"):
                    matching = [s for s in inputs if projection(s) == role_hits[0][role+'_connectivity']]
                    if len(matching) != 1:
                        raise ValueError("Source role assignment is not unique")
                    row[role+'_smiles'] = matching[0]
            try:
                source_S = table_rows.get(number, {}).get('reported_S_Angstrom')
                row["TS_geometry_audit"] = geometry_match(record, product, role_hits, spec["geometry_cutoffs"], source_S)
            except (ValueError, RuntimeError) as error:
                row["geometry_audit_error"] = str(error)
        if number in table_rows:
            row["reported_mechanism_table"] = table_rows[number]
            row["activation_value"] = table_rows[number]["activation_value"]
            row["energy_units"] = "kcal/mol"
            row["energy_reference"] = "Source potential-energy activation Eact, not Gibbs; components remain separate and are not summed"
            if "TS_geometry_audit" in row:
                row["S_matches_source_rounding"] = abs(row["TS_geometry_audit"]["synchronicity"] - table_rows[number]["reported_S_Angstrom"]) <= 0.0051
        if number in spec["case_specific_concerted_IRC_checks"]:
            if not row.get("S_matches_source_rounding") or row.get("structure_audit_error"):
                raise ValueError("Reviewed IRC-positive source case failed its structural join")
            row["scope_status"] = "reported_concerted_uncatalyzed"
            row["scope_evidence"] = "Source section 2.3: case-specific IRC-region frequency check found no additional TS for R279, R313 and R727. Native endpoint composition and graph checked; published S disambiguates symmetry-related geometry mappings. Original trajectories not re-audited."
            row['case_specific_mechanism_review'] = {
                'source': '10.3390/molecules27051546#section-2.3', 'source_TS_number': number,
                'evidence': 'no_additional_TS_in_IRC_region',
                'review_sha256': hashlib.sha256(review.read_bytes()).hexdigest(),
            }
        if number in spec["unresolved_mechanism_labels"]:
            row["notes"] += ' Source narrative R404 (S=0.95) disagrees with numbered TS404 geometry (S about 0.25) and Table 1 R407 (S=0.95). Both remain pending; no silent relabeling or automatic stepwise exclusion.'
        xyz = f'{len(record["coordinates"])}\nTS {number}; {native}; literal source coordinates\n' + '\n'.join(' '.join(c) for c in record['coordinates']) + '\n'
        (out/row['coordinate_path']).write_text(xyz)
        observations.append(row)
    unmatched = [r for r in endpoints if r['ID'] not in set(joins.values())]
    dump_jsonl(out/'observations.jsonl', observations)
    dump_jsonl(out/'inputs-without-listed-TS.jsonl', unmatched)
    summary = {"source_TS_blocks":len(ts),"source_endpoint_rows":len(endpoints),"native_numbering_rows":len(joins),
               "source_inputs_without_listed_TS":len(unmatched),"two_published_TS_snapshots_identical":True,
               "case_specific_concerted_observations":sum(r['scope_status']=='reported_concerted_uncatalyzed' for r in observations),
               "pending_observations":sum(r['scope_status']!='reported_concerted_uncatalyzed' for r in observations),
               "matched_DA_endpoint_observations":sum(bool(r['source_graph_matches']) for r in observations),
               "TS_geometry_source_graph_matches":sum('TS_geometry_audit' in r for r in observations),
               "topologies":dict(Counter(r['topology'] for r in observations)),
               "source_table_energy_rows":sum('reported_mechanism_table' in r for r in observations),
               "source_bindings":spec['source_sha256'],"reported_counts_not_reconciled":spec['reported_counts'],
               "no_TS_count_or_geometry_match_implies_concertedness":True}
    (out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    columns = ['ene_smiles','diene_smiles','product_smiles','sources','source_TS_number','source_native_ID',
               'scope_status','topology','tethered_reactant_smiles','atom_count','imaginary_frequency_magnitude',
               'frequency_units_status','activation_value','energy_units','energy_reference','coordinate_path','source_locator','notes']
    csv_table(out/'source-numbered-reactions.csv',observations,columns)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.source,args.review,args.out),indent=2))
