"""Export reaction-level literature tables without imputing missing products."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from analysis.literature.da_space import canonical, connectivity, da_roles, dump_jsonl
from analysis.literature.reaction_qm import addition_energies

REACTION_COLUMNS = [
    "ene_smiles", "diene_smiles", "product_smiles", "sources",
    "reaction_id", "scope_status", "product_status", "identity_resolution",
    "topology", "observation_count", "paper_count", "datasets",
    "ene_source_label", "diene_source_label", "tethered_reactant_smiles",
    "cascade_final_product_smiles", "notes",
]
OBSERVATION_COLUMNS = [
    "reaction_id", "observation_id", "dataset", "source_locator", "sources",
    "method", "pathway", "activation_value", "reaction_energy_value",
    "energy_units", "energy_reference", "solvent", "temperature_value",
    "temperature_units", "k2_value", "k2_units", "scope_evidence", "notes",
    "reaction_smiles", "ene_reactive_atom_maps", "diene_reactive_atom_maps",
    "ts_electronic_energy_hartree", "ts_imaginary_frequency_count", "ts_coordinate_file",
    "reverse_activation_value",
]


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def number(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def reaction_qm_scope(row: dict) -> str:
    """Keep an explicitly audited ambiguous center outside the eligible space."""
    classification = row.get("classification_status", "unique_six_center_4plus2")
    if classification == "unique_six_center_4plus2":
        return "reported_concerted_uncatalyzed"
    if classification != "pending_ambiguous_resonance_centers":
        raise ValueError(f"Unsupported Reaction-QM classification: {classification}")
    if not row.get("classification_audit"):
        raise ValueError("Unresolved Reaction-QM records require an audit locator")
    return classification


def scheme_observation(row: dict) -> dict:
    """Admit a documented scheme transcription without converting absolute TS E to a barrier."""
    if row.get("product_status") != "source_scheme_connectivity_not_optimized_endpoint":
        raise ValueError("Scheme evidence tier is missing")
    if row.get("ts_imaginary_frequency_count") != 1:
        raise ValueError("Source TS mode count is not one")
    if row.get("activation_value") is not None or row.get("reaction_energy_value") is not None:
        raise ValueError("Absolute TS energy cannot supply a barrier or reaction energy")
    reactant = Chem.MolFromSmiles(row["tethered_reactant_smiles"])
    product = Chem.MolFromSmiles(row["product_smiles"])
    if reactant is None or product is None:
        raise ValueError("Scheme structure is invalid")
    if rdMolDescriptors.CalcMolFormula(reactant) != rdMolDescriptors.CalcMolFormula(product):
        raise ValueError("Scheme structures are not atom-balanced")
    if len(Chem.GetMolFrags(reactant)) != 1 or len(Chem.GetMolFrags(product)) != 1:
        raise ValueError("Scheme transcription is not an intramolecular reaction")
    return row


def thermochemistry_observation(row: dict) -> dict:
    """Keep coordinate/energy evidence outside the pathway-confirmed tier."""
    if row.get("scope_status") != "pending_individual_pathway_mechanism_audit":
        raise ValueError("Thermochemistry does not establish a concerted pathway")
    if row.get("activation_value") is not None or row.get("energy_units") != "kcal/mol":
        raise ValueError("Unexpected thermochemistry energy interpretation")
    raw = row["raw_source_record"]
    if raw["coefficients"] != [-1.0, -1.0, 1.0] or raw["ref"] != row["reaction_energy_value"]:
        raise ValueError("Thermochemical reference differs from the source")
    counts = []
    for key in ("ene_smiles", "diene_smiles", "product_smiles"):
        mol = Chem.MolFromSmiles(row[key])
        if mol is None:
            raise ValueError("Thermochemical structure is invalid")
        counts.append(Counter((a.GetAtomicNum(), a.GetIsotope(), a.GetFormalCharge())
                              for a in Chem.AddHs(mol).GetAtoms()))
    if counts[0] + counts[1] != counts[2]:
        raise ValueError("Thermochemical structures are not atom-balanced")
    return row


def benchmark_observation(row: dict) -> dict:
    """Check native endpoints and rounded reference energies without promoting shared TSs."""
    if row.get("energy_units") != "kcal/mol" or not row.get("source_graph_match"):
        raise ValueError("Benchmark units or structural evidence are missing")
    raw = row["raw_source_record"]
    if not raw.get("DA_graph_matches"):
        raise ValueError("Benchmark has no observed DA endpoint match")
    pending = row["scope_status"] == "pending_shared_TS_multiple_product_pathways"
    if row.get("shared_TS_other_channels") and not pending:
        raise ValueError("Shared TS mechanism must remain pending")
    if row["scope_status"] not in (
        "reported_concerted_uncatalyzed", "pending_shared_TS_multiple_product_pathways",
    ):
        raise ValueError("Unexpected benchmark evidence tier")
    for field, source in (("activation_value", "forward_barrier"),
                          ("reverse_activation_value", "reverse_barrier"),
                          ("reaction_energy_value", "reaction_energy")):
        if row[field] != float(raw[source]):
            raise ValueError("Benchmark energy differs from the source")
    if abs(row["activation_value"] - row["reverse_activation_value"] - row["reaction_energy_value"]) > 0.021:
        raise ValueError("Benchmark forward/reverse reference is inconsistent")
    reactants = ([row["tethered_reactant_smiles"]] if row["topology"] == "intramolecular"
                 else [row["ene_smiles"], row["diene_smiles"]])
    if Counter(reactants) != Counter(r["smiles"] for r in raw["reactants"]):
        raise ValueError("Benchmark reactants differ from native coordinates")
    if row["product_smiles"] != raw["products"][0]["smiles"]:
        raise ValueError("Benchmark product differs from native coordinates")
    counts, charges = [], []
    for smiles in (".".join(reactants), row["product_smiles"]):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            raise ValueError("Invalid or radical benchmark endpoint")
        counts.append(Counter((a.GetAtomicNum(), a.GetIsotope()) for a in Chem.AddHs(mol).GetAtoms()))
        charges.append(Chem.GetFormalCharge(mol))
    if counts[0] != counts[1] or charges[0] != charges[1]:
        raise ValueError("Benchmark endpoints are not atom/charge balanced")
    return row


def reaction_key(row: dict) -> tuple:
    """Only merge resolved products at the same structure/evidence resolution.

    Unspecified source stereo stays unspecified. Unknown products must never
    turn a substrate pair into a supposedly observed reaction identity.
    """
    if row.get("product_smiles") and (
        row.get("tethered_reactant_smiles")
        or (row.get("ene_smiles") and row.get("diene_smiles"))
    ):
        return (
            row["scope_status"], row["identity_resolution"], row["topology"],
            row.get("ene_smiles", ""), row.get("diene_smiles", ""),
            row.get("tethered_reactant_smiles", ""), row["product_smiles"],
        )
    return ("unresolved", row["dataset"], row["source_locator"], row.get("pathway", ""))


def aggregate(observations: list[dict]) -> list[dict]:
    groups = {}
    for row in observations:
        key = reaction_key(row)
        rid = "DA_" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:16]
        row["reaction_id"] = rid
        if key not in groups:
            groups[key] = {
                **{k: row.get(k, "") for k in REACTION_COLUMNS},
                "reaction_id": rid, "observation_count": 0,
                "sources": set(), "papers": set(), "datasets": set(),
                "ene_source_label": set(), "diene_source_label": set(),
                "notes": set(), "cascade_final_product_smiles": set(),
            }
        target = groups[key]
        target["observation_count"] += 1
        for field in ("sources", "papers"):
            target[field].update(row.get(field, []))
        target["datasets"].add(row["dataset"])
        for field in (
            "ene_source_label", "diene_source_label", "notes", "cascade_final_product_smiles",
        ):
            if row.get(field):
                target[field].add(row[field])
    result = []
    for row in groups.values():
        row["paper_count"] = len(row.pop("papers"))
        for key, value in list(row.items()):
            if isinstance(value, set):
                row[key] = "\n".join(sorted(value))
        result.append(row)
    return sorted(result, key=lambda r: (r["datasets"], r["reaction_id"]))


def csv_table(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            values = {}
            for column in columns:
                value = row.get(column, "")
                if isinstance(value, list):
                    value = "\n".join(str(v) for v in value)
                # CSV is intended to be safely opened as literal data in Excel.
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                    value = "'" + value
                values[column] = value
            writer.writerow(values)


def amadar_source_observation(row: dict) -> dict:
    """Keep numbered TS presence separate from case-specific pathway evidence."""
    if row.get('scope_status') not in ('reported_concerted_uncatalyzed', 'pending_individual_concerted_pathway_audit'):
        raise ValueError('Unexpected native AMADAR evidence tier')
    raw = row['raw_source_record']
    if canonical(raw['SMILES(Cycloadduct)']) != row['product_smiles']:
        raise ValueError('AMADAR product differs from independent source endpoint')
    inputs = [canonical(raw[k]) for k in ('SMILES(Reactant1)', 'SMILES(Reactant2)') if raw[k]]
    if sorted(inputs) != sorted(row['source_reactants']) or not row.get('source_graph_matches'):
        raise ValueError('AMADAR source endpoint match missing')
    if row['scope_status'] == 'reported_concerted_uncatalyzed' and (
        not row.get('S_matches_source_rounding') or not row.get('TS_geometry_audit')
        or row.get('case_specific_mechanism_review', {}).get('source_TS_number') != row['source_TS_number']
        or row.get('case_specific_mechanism_review', {}).get('evidence') != 'no_additional_TS_in_IRC_region'
        or not row.get('case_specific_mechanism_review', {}).get('review_sha256')
    ):
        raise ValueError('A native TS alone does not establish a concerted pathway')
    if row.get('activation_value') is not None and (
        row.get('energy_units') != 'kcal/mol'
        or row['activation_value'] != row['reported_mechanism_table']['activation_value']
    ):
        raise ValueError('AMADAR activation energy differs from source table')
    return row


def coordinate_pathway_observation(row: dict) -> dict:
    """Preserve reported pathway quantities and independently transcribed native endpoints."""
    if row.get('scope_status') != 'reported_concerted_uncatalyzed' or not row.get('source_graph_match'):
        raise ValueError('Coordinate pathway lacks reviewed source mechanism/endpoint evidence')
    if row.get('topology') != 'intramolecular' or row.get('ene_smiles') or row.get('diene_smiles'):
        raise ValueError('A source tethered pathway must remain one whole reactant')
    endpoints = row['raw_coordinate_endpoints']
    for role, field in [('reactant','tethered_reactant_smiles'),('product','product_smiles')]:
        native = endpoints[role]
        if canonical(native['graph']['smiles']) != row[field] or native['lowest_frequency_cm_1'] <= 0:
            raise ValueError('Coordinate pathway differs from the native source minimum')
    raw = row['raw_source_record']
    if row.get('energy_units') != 'kcal/mol' or any(
        row[field] != raw[source] for field,source in (
            ('activation_value','reported_dG_dagger'),('reaction_energy_value','reported_dG_rxn'),
        )
    ):
        raise ValueError('Reported pathway quantity differs from the source table')
    counts, charges = [], []
    for field in ('tethered_reactant_smiles','product_smiles'):
        mol = Chem.MolFromSmiles(row[field])
        if len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError('Native tethered endpoint is disconnected')
        counts.append(Counter((a.GetAtomicNum(),a.GetIsotope()) for a in Chem.AddHs(mol).GetAtoms()))
        charges.append(Chem.GetFormalCharge(mol))
    if counts[0] != counts[1] or charges[0] != charges[1]:
        raise ValueError('Native DA endpoints are not atom/isotope/charge balanced')
    return row


def intermolecular_pathway_observation(row: dict) -> dict:
    """Bind reported complex-referenced quantities without completing products."""
    if row.get('topology') != 'intermolecular' or row.get('tethered_reactant_smiles'):
        raise ValueError('Source complex must contain two independent reactants')
    reactants = [canonical(row[field]) for field in ('ene_smiles', 'diene_smiles')]
    if any(len(Chem.GetMolFrags(Chem.MolFromSmiles(s))) != 1 for s in reactants):
        raise ValueError('Each source reactant must be connected')
    native = row['raw_coordinate_reactant']
    fragments = Chem.GetMolFrags(Chem.MolFromSmiles(native['coordinate_graph']['smiles']),
                                 asMols=True)
    if Counter(reactants) != Counter(canonical(Chem.MolToSmiles(m)) for m in fragments):
        raise ValueError('Source reactants differ from the native complex')
    raw = row['raw_source_record']
    if (row.get('energy_units') != 'kcal/mol'
        or row.get('energy_reference_kind') != 'reported_G_relative_to_pre_reaction_complex'
        or raw.get('energy_reference_kind') != row['energy_reference_kind']
        or any(field not in row or source not in raw or row[field] != raw[source]
               for field, source in (
            ('activation_value', 'reported_dG_dagger'),
            ('reaction_energy_value', 'reported_dG_rxn'),
        ))):
        raise ValueError('Reported complex-referenced quantities differ from source')
    if not row.get('product_smiles'):
        if (row.get('scope_status') != 'pending_native_product_geometry'
            or row.get('raw_coordinate_product') is not None
            or row.get('source_graph_match')):
            raise ValueError('Absent native product must remain a pending pathway')
        return row
    review = row.get('mechanism_review', {})
    matches = row.get('source_graph_match', [])
    if (row.get('scope_status') != 'reported_concerted_uncatalyzed'
        or review.get('evidence') != 'source_reported_single_step_DA_model'
        or not review.get('source_locator') or not review.get('source_sha256')
        or not row.get('source_graph_match')):
        raise ValueError('Native product alone does not establish an eligible DA pathway')
    if (len(matches) != 1 or matches[0].get('topology') != 'intermolecular'
        or any(canonical(connectivity(row[field])) != matches[0].get(role)
               for field, role in [('ene_smiles', 'ene_connectivity'),
                                   ('diene_smiles', 'diene_connectivity')])):
        raise ValueError('Source DA match does not establish the supplied reactant roles')
    product = canonical(row['product_smiles'])
    if canonical(row['raw_coordinate_product']['coordinate_graph']['smiles']) != product:
        raise ValueError('Product differs from the native optimized endpoint')
    counts, charges = [], []
    for smiles in ('.'.join(reactants), product):
        mol = Chem.MolFromSmiles(smiles)
        if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
            raise ValueError('Radical source endpoint')
        counts.append(Counter((a.GetAtomicNum(), a.GetIsotope())
                              for a in Chem.AddHs(mol).GetAtoms()))
        charges.append(Chem.GetFormalCharge(mol))
    if (len(Chem.GetMolFrags(Chem.MolFromSmiles(product))) != 1
        or counts[0] != counts[1] or charges[0] != charges[1]):
        raise ValueError('Native initial adduct is not atom/isotope/charge balanced')
    return row


def native_ts_scheme_observation(row: dict) -> dict:
    """Keep an unverified TS and independent scheme endpoint at its evidence tier."""
    if (row.get('scope_status') != 'pending_native_TS_and_source_product_pathway_audit'
        or row.get('topology') != 'intermolecular' or row.get('tethered_reactant_smiles')
        or any(row.get(k) is not None for k in ('activation_value', 'reaction_energy_value',
                                               'ts_electronic_energy_hartree',
                                               'ts_imaginary_frequency_count'))):
        raise ValueError('Native TS labels/composite energies cannot establish a barrier or mechanism')
    raw = row['raw_native_TS']
    atoms = raw['raw_atomic_numbers_and_coordinates']
    if (raw.get('role') != 'TS' or any(a[0] == 13 for a in atoms)
        or raw.get('scope_status', '').startswith('excluded')):
        raise ValueError('Excluded catalytic or non-TS source record')
    reactants = [Chem.MolFromSmiles(row[k]) for k in ('ene_smiles', 'diene_smiles')]
    if any(m is None or len(Chem.GetMolFrags(m)) != 1 for m in reactants):
        raise ValueError('Source TS inputs must be two connected molecules')
    counts = Counter(a.GetAtomicNum() for m in reactants for a in Chem.AddHs(m).GetAtoms())
    if counts != Counter(a[0] for a in atoms):
        raise ValueError('Source TS/input element-H composition mismatch')
    review = row.get('source_scope_review', {})
    if not review.get('source_locator') or not review.get('source_sha256'):
        raise ValueError('Native TS requires its source scope review')
    product = row.get('product_smiles')
    scheme = row.get('raw_source_scheme')
    if not product:
        if scheme is not None or row.get('source_graph_match'):
            raise ValueError('Unresolved product must not have a borrowed scheme endpoint')
        return row
    if (row.get('product_status') != 'source_scheme_connectivity_not_optimized_endpoint'
        or scheme is None or canonical(scheme['product_smiles']) != product
        or any(canonical(scheme[k]) != row[k] for k in ('ene_smiles', 'diene_smiles'))
        or not row.get('source_graph_match')):
        raise ValueError('TS association differs from the independent source scheme')
    endpoint = Chem.MolFromSmiles(product)
    if (len(Chem.GetMolFrags(endpoint)) != 1
        or Counter((a.GetAtomicNum(), a.GetIsotope())
                   for m in reactants for a in Chem.AddHs(m).GetAtoms())
        != Counter((a.GetAtomicNum(), a.GetIsotope()) for a in Chem.AddHs(endpoint).GetAtoms())
        or sum(Chem.GetFormalCharge(m) for m in reactants) != Chem.GetFormalCharge(endpoint)):
        raise ValueError('Independent source scheme endpoint is not atom/isotope/charge balanced')
    return row


def collect(data: Path, additional: tuple[Path, ...] = ()) -> tuple[list[dict], list[dict], list[Path]]:
    source = data / "sources"
    used = []

    def read_jsonl(relative):
        path = data / relative
        used.append(path)
        return jsonl(path)

    def read_csv(name):
        path = source / name
        used.append(path)
        with path.open() as handle:
            return list(csv.DictReader(handle))

    raw_ferrer = {
        "ferrer_xtb_no_logs": read_csv("ferrer-xtb.csv"),
        "ferrer_dft_no_logs": read_csv("ferrer-dft.csv"),
    }
    mahdian = read_csv("mahdian.csv")
    path = source / "tetrazine.csv"
    used.append(path)
    with path.open() as handle:
        tetrazine = list(csv.reader(handle))[1:]
    path = source / "cimtools-da.rdf"
    used.append(path)
    rdf_blocks = path.read_text().split("$RFMT")[1:]
    observations, exclusions = [], []

    def add(base, **extra):
        row = {**base, **extra}
        for field in (
            "ene_smiles", "diene_smiles", "product_smiles",
            "tethered_reactant_smiles", "cascade_final_product_smiles",
        ):
            if row.get(field):
                row[field] = canonical(row[field])
        row["observation_id"] = "OBS_" + hashlib.sha256(
            json.dumps([row["dataset"], row["source_locator"], row.get("pathway", ""),
                        row.get("condition_index", "")]).encode()
        ).hexdigest()[:16]
        observations.append(row)

    for original in read_jsonl("space/observations.jsonl"):
        dataset, n = original["dataset"], int(original["source_row"])
        doi = original["source_doi"]
        base = {
            "dataset": dataset, "source_locator": f'{original["source_file"]}:row={n}',
            "ene_smiles": original["ene_smiles"], "diene_smiles": original["diene_smiles"],
            "ene_source_label": original.get("source_ene_id", ""),
            "diene_source_label": original.get("source_diene_id", ""),
            "sources": [f"https://doi.org/{doi}"], "papers": [],
            "scope_evidence": original["evidence"], "topology": "intermolecular",
            "scope_status": "pending_mechanism_or_catalyst_audit",
            "product_status": "source_structure", "identity_resolution": "source_stereo",
            "raw_inventory_record": original,
        }
        if dataset in raw_ferrer:
            raw = raw_ferrer[dataset][n - 2]
            reaction = raw.get("reaction") or raw["smiles"]
            paper = "https://doi.org/10.1039/D5DD00340G"
            add(
                base, sources=[paper, *base["sources"]], papers=[paper],
                product_smiles=reaction.split(">>")[1],
                scope_status="reported_concerted_uncatalyzed",
                activation_value=number(original["activation"]),
                reaction_energy_value=number(original["reaction_energy"]),
                energy_units=original["energy_units"],
                energy_reference="Source G(TS) and DrG relative to reactants",
                method="xTB source snapshot" if "xtb" in dataset else "DFT source snapshot",
                raw_source_record=raw, source_reaction_smiles=reaction,
                notes="Paper reports concerted DA. Individual IRC traces not audited. "
                      "Source-unspecified stereochemistry remains unspecified.",
            )
        elif dataset == "mahdian_2026":
            raw = mahdian[n - 2]
            for pathway in ("endo_1", "endo_2", "exo_1", "exo_2"):
                add(
                    base, papers=base["sources"],
                    product_status="not_recovered",
                    identity_resolution="substituent_connectivity_only",
                    scope_status="reported_concerted_product_unresolved",
                    pathway=pathway,
                    activation_value=number(raw[f"ΔG TS_{pathway}"]),
                    reaction_energy_value=number(raw[f"ΔG Product_{pathway}"]),
                    energy_units="kcal/mol",
                    energy_reference="Source pathway-specific Gibbs energies; product label unresolved",
                    method="SMD/M06-2X/def2-TZVP//SMD/M06-2X/6-31G(d)",
                    solvent="dichloromethane", raw_source_record=raw,
                    notes="Source 1/2 regioisomer labels retained. Exact product SMILES and "
                          "reactant E/Z not assigned from substituent codes.",
                )
        elif dataset == "cimtools_da":
            block = rdf_blocks[n - 1].lstrip("\n").split("$DTYPE", 1)[0]
            reaction = rdChemReactions.ReactionToSmiles(
                rdChemReactions.ReactionFromRxnBlock(block, sanitize=True)
            )
            fields = {
                k.removeprefix("$DTYPE ").strip(): v
                for k, v in original["source_fields"].items()
            }
            add(
                base, papers=base["sources"], product_smiles=reaction.split(">>")[1],
                source_reaction_smiles=reaction, raw_source_metadata=fields,
                method="Experimental kinetics compilation",
                temperature_value=number(fields.get("temperature")),
                temperature_units="K" if "temperature" in fields else "",
                notes="Catalyst and mechanism unreviewed. Original logK/additive fields "
                      "retained in observation JSONL; additives not assumed to be solvents.",
            )
        elif dataset == "tetrazine_tco_2026":
            raw = tetrazine[n - 2]
            conditions = original.get("conditions") or [{}]
            for i, condition in enumerate(conditions):
                add(
                    base, product_smiles=raw[5], cascade_final_product_smiles=raw[6],
                    condition_index=i, method="Source kinetics dataset",
                    solvent=condition.get("solvent", ""),
                    temperature_value=number(condition.get("temperature_C")),
                    temperature_units="C",
                    k2_value=number(condition.get("k2_source_value")),
                    k2_units="not verified in downloaded CSV",
                    raw_source_record=raw, raw_condition=condition,
                    notes="Product is the source initial [4+2] intermediate. Final cascade "
                          "product is stored separately. Primary publication/step audit pending.",
                )
        else:
            raise ValueError(f"Unhandled dataset: {dataset}")

    for row in read_jsonl("expansion/bath-observations-pending.jsonl"):
        fields = row["source_fields"]
        intra = row["topology"] == "intramolecular"
        add(
            {
                "dataset": row["dataset"], "source_locator":
                    f'{row["source_file"]}:row={row["source_row"]}',
                "ene_smiles": row.get("ene_connectivity", ""),
                "diene_smiles": row.get("diene_connectivity", ""),
                "tethered_reactant_smiles": row.get("reactant_connectivity", ""),
                "ene_source_label": fields.get("GS_dp", fields.get("GS", "")),
                "diene_source_label": fields.get("GS_di", fields.get("GS", "")),
                "sources": [f'https://doi.org/{row["source_doi"]}'],
                "papers": [f'https://doi.org/{row["source_doi"]}'],
                "scope_status": "pending_curated_subset_and_pathway_match",
                "scope_evidence": row["evidence"], "product_status": "not_recovered",
                "identity_resolution": "geometry_connectivity_only",
                "topology": row["topology"], "method": "Source ground-state geometry inventory",
                "notes": ("Tethered reactant kept whole. " if intra else "") +
                    "TS archive member presence is not a validated pathway. Product not recovered.",
                "raw_inventory_record": row,
            }
        )
    for row in read_jsonl("expansion/amadar-reconstructed-inputs.jsonl"):
        reaction = row["reaction_smiles"]
        intra = row["topology"] == "intramolecular"
        roles = ("", "") if intra else da_roles(reaction)
        add(
            {
                "dataset": row["dataset"],
                "source_locator": f'{row["source_file"]}:row={row["source_row"]}'
                                  f':cut={row["local_cut_index"]}',
                "ene_smiles": roles[0], "diene_smiles": roles[1],
                "tethered_reactant_smiles": reaction.split(">>")[0] if intra else "",
                "product_smiles": row["source_product_smiles"],
                "sources": [f'https://doi.org/{row["source_doi"]}'],
                "papers": [f'https://doi.org/{row["source_doi"]}'],
                "scope_status": "enumerated_input_not_verified_computation",
                "scope_evidence": row["evidence"],
                "product_status": "source_adduct_used_as_retro_input",
                "identity_resolution": "reconstructed_reactants_source_adduct",
                "topology": row["topology"], "method": "Retro-DA input reconstruction",
                "source_reaction_smiles": reaction, "raw_inventory_record": row,
                "notes": "Generated input cut, not a confirmed successful TS. Surviving source "
                         "stereo retained; new alkene geometry unspecified.",
            }
        )
    for row in read_jsonl("expansion/macromol-source-observations.jsonl"):
        if row["evidence"] == "excluded_multistep_entries":
            exclusions.append(row)
            continue
        add(
            {
                "dataset": row["dataset"],
                "source_locator": f'{row["source_file"]}:page={row["pdf_page"]}'
                                  f':table_row={row["extracted_table_row"]}',
                "ene_source_label": row["ene_source_name"],
                "diene_source_label": row["diene_source_name"],
                "sources": [f'https://doi.org/{row["source_doi"]}'],
                "papers": [f'https://doi.org/{row["source_doi"]}'],
                "scope_status": "pending_structure_and_mechanism_audit",
                "scope_evidence": row["evidence"], "product_status": "not_recovered",
                "identity_resolution": "source_names_only", "topology": "intermolecular",
                "pathway": row["pathway_source_label"], "method": "Source DFT energy table",
                "activation_value": row["energies"]["TS"],
                "reaction_energy_value": row["energies"]["product"],
                "energy_units": row["energy_units"],
                "energy_reference": "Source reactant zero; complex-relative values kept in JSONL",
                "raw_inventory_record": row,
                "notes": "Name labels are not exact structures. Stepwise part rows excluded.",
            }
        )
    path = data / "ravasco-audit/source-coded-observations.json"
    used.append(path)
    for index, row in enumerate(json.loads(path.read_text()), 1):
        primary = row["primary_reference_as_printed"]
        paper = "https://doi.org/10.1021/jacs.9b11948"
        sources = [paper]
        if primary.startswith("10."):
            sources.append(f"https://doi.org/{primary}")
        add(
            {
                "dataset": "ravasco_2020",
                "source_locator": f'ravasco-si.pdf:page={row["pdf_page"]}'
                                  f':table_row={row["table_row"]}'
                                  f':inventory_record={index}',
                "ene_source_label": row["ene_source_id"],
                "diene_source_label": row["diene_source_id"],
                "sources": sources, "papers": sources,
                "scope_status": "pending_structure_and_mechanism_audit",
                "scope_evidence": row["status"], "product_status": "not_recovered",
                "identity_resolution": "source_codes_only", "topology": "intermolecular",
                "method": "Literature kinetics compilation",
                "activation_value": number(row["activation_kcal_mol"]),
                "energy_units": "kcal/mol", "energy_reference": "Source kinetic activation free energy",
                "solvent": row["solvent"], "temperature_value": number(row["temperature_C"]),
                "temperature_units": "C", "k2_value": number(row["k2_M-1_s-1"]),
                "k2_units": "M^-1 s^-1", "raw_inventory_record": row,
                "notes": "Source codes retained; provisional geometry graphs not promoted. "
                    + ("Source Eyring inconsistency exceeds 0.03 kcal/mol."
                       if row["eyring_inconsistent_above_0p03"] else ""),
            }
        )
    for path in additional:
        used.append(path)
        for row in jsonl(path):
            if row['dataset'] == 'lording_2020_native_TS_scheme_join':
                add(native_ts_scheme_observation(row))
                continue
            if row['dataset'] == 'taylor_2011_source_computation':
                add(intermolecular_pathway_observation(row))
                continue
            if row['dataset'] == 'azd8154_2024_source_computation':
                add(coordinate_pathway_observation(row))
                continue
            if row['dataset'] == 'amadar_2022_source_numbered_TS':
                add(amadar_source_observation(row))
                continue
            if row["dataset"] == "bh9_2022_corrected":
                add(benchmark_observation(row))
                continue
            if row["dataset"] == "himbert_2019_source_scheme":
                add(scheme_observation(row))
                continue
            if row["dataset"] == "darc_gmtkn55_reference":
                add(thermochemistry_observation(row))
                continue
            if not row["dataset"].startswith("reaction_qm_"):
                raise ValueError(f"Unsupported additional dataset: {row['dataset']}")
            scope = reaction_qm_scope(row)
            unresolved = scope == "pending_ambiguous_resonance_centers"
            energies = addition_energies(
                row["raw_source_record"], row["source_direction_for_DA"]
            )
            paper = f'https://doi.org/{row["paper_doi"]}'
            dataset = f'https://doi.org/{row["dataset_doi"]}'
            add(
                {
                    "dataset": row["dataset"],
                    "source_locator": f'{row["source_file"]}:row={row["source_row"]}'
                                      f':id={row["source_id"]}',
                    "ene_smiles": row.get("ene_smiles", ""),
                    "diene_smiles": row.get("diene_smiles", ""),
                    "tethered_reactant_smiles": row.get("tethered_reactant_smiles", ""),
                    "product_smiles": row["product_smiles"],
                    "sources": [paper, dataset], "papers": [paper],
                    "scope_status": scope,
                    "scope_evidence": "Source reports single imaginary mode and IRC endpoints",
                    "product_status": "source_structure", "identity_resolution": "source_stereo",
                    "topology": row["topology"],
                    "method": "B3LYP-D3/TZVP" if row["dataset"].endswith("b3lyp") else "GFN2-xTB",
                    "activation_value": energies["dG_dagger"],
                    "reaction_energy_value": energies["dG"],
                    "energy_units": "kcal/mol",
                    "energy_reference": "Gibbs energies in DA-addition direction; E and H in JSONL",
                    "solvent": "gas phase",
                    "source_reaction_smiles": row["source_reaction_smiles"],
                    "reaction_smiles": row["reaction_smiles"],
                    "ene_reactive_atom_maps": row["ene_reactive_atom_maps"],
                    "diene_reactive_atom_maps": row["diene_reactive_atom_maps"],
                    "addition_direction_energies": energies, "raw_inventory_record": row,
                    "notes": "Source frequency/IRC validation; individual paths not re-audited. "
                             f'Source direction: {row["source_direction_for_DA"]}.'
                             + (" Alternative resonance assignments leave more than one "
                                "six-atom center. Historical role/map fields remain provisional; "
                                f'audit: {row["classification_audit"]}.' if unresolved else ""),
                }
            )
    return observations, exclusions, used


def build(data: Path, out: Path, additional: tuple[Path, ...] = ()) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    observations, exclusions, used = collect(data, additional)
    reactions = aggregate(observations)
    assert len({r["observation_id"] for r in observations}) == len(observations)
    assert len({r["reaction_id"] for r in reactions}) == len(reactions)
    complete = [r for r in reactions if r["scope_status"] == "reported_concerted_uncatalyzed"]
    pending = [r for r in reactions if r["scope_status"] != "reported_concerted_uncatalyzed"]
    assert all(
        r["product_smiles"] and (
            (r["ene_smiles"] and r["diene_smiles"])
            or (r["topology"] == "intramolecular" and r["tethered_reactant_smiles"])
        )
        for r in complete
    )
    assert sum(r["observation_count"] for r in reactions) == len(observations)
    for name, rows in (("reactions", complete), ("pending", pending)):
        csv_table(out / f"{name}.csv", rows, REACTION_COLUMNS)
    csv_table(out / "observations.csv", observations, OBSERVATION_COLUMNS)
    dump_jsonl(out / "observations.jsonl", observations)
    dump_jsonl(out / "excluded.jsonl", exclusions)
    summary = {
        "complete_reported_reaction_rows": len(complete),
        "pending_reaction_or_source_pathway_rows": len(pending),
        "observations": len(observations),
        "observations_by_dataset": dict(Counter(r["dataset"] for r in observations)),
        "reaction_rows_by_status": dict(Counter(r["scope_status"] for r in reactions)),
        "rows_with_product_smiles": sum(bool(r["product_smiles"]) for r in reactions),
        "rows_without_product_smiles": sum(not r["product_smiles"] for r in reactions),
        "excluded_multistep_source_rows": len(exclusions),
        "complete_rows_with_multiple_datasets": sum("\n" in r["datasets"] for r in complete),
        "deduplication": "Canonical isomeric source SMILES at the same evidence/resolution tier. "
            "No tautomer, charge, stereo, role or product completion. Missing products remain "
            "source/pathway records. Same structure does not imply identical TS/conformer.",
        "scope": "Uncatalyzed concerted DA only in Reactions. Pending is not eligible space. "
            "Reported concerted means paper-level evidence; individual IRCs are not re-audited.",
        "citation_count": "paper_count counts distinct paper DOIs, not dataset snapshots. "
            "Compilation primary citations are retained as reported, not independently re-audited.",
        "energy_policy": "Different methods, pathways and conditions stay in Observations. "
            "No averaging, minimum selection or conversion of missing values to zero.",
        "source_hashes": [
            {"path": str(p.relative_to(data)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(set(used))
        ],
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    definitions = [
        ["Table", "Definition"],
        ["Reactions", "One canonical reactant(s) + source product per row. "
         "Paper-reported uncatalyzed concerted DA; source-unspecified stereo retained."],
        ["Pending", "Unresolved product, mechanism/catalyst audit, or enumerated input. "
         "These rows do not count as confirmed reaction space."],
        ["Observations", "One source calculation/pathway/condition per row. Join by reaction_id. "
         "Original precision is stored. Blank means unavailable, not zero."],
        ["SMILES", "Canonical isomeric SMILES; ordinary explicit H and atom maps removed. "
         "No unspecified stereochemistry is invented. Same pair with different products stays separate."],
        ["sources", "All linked paper and dataset DOI URLs. Multiple snapshots are not independent papers."],
        ["Intramolecular", "Independent ene/diene SMILES left blank. The whole substrate is in "
         "tethered_reactant_smiles. Where recovered, reactive atom maps in Observations refer "
         "to that observation's mapped reaction_smiles, not the unmapped canonical structure."],
        ["Tetrazine cascades", "product_smiles is the source initial [4+2] intermediate; "
         "cascade_final_product_smiles records the later product separately."],
        ["Missing products", "Product left blank and product_status=not_recovered. "
         "Source names/codes are separate columns, never substituted for SMILES."],
        ["Scheme products", "product_status=source_scheme_connectivity_not_optimized_endpoint "
         "identifies connectivity transcribed from an explicit source scheme. "
         "It is not an optimized endpoint geometry; untranscribed product stereo remains unresolved."],
        ["Absolute TS energies", "ts_electronic_energy_hartree is an absolute electronic TS energy. "
         "It must not be interpreted as an activation barrier or a reaction energy."],
        ["Repeated observations", "Different methods, conformers or conditions are preserved without "
         "averaging. Matching products need not imply the same reactive site or transition state."],
        ["Provenance", "Full mapped reactions and raw source fields are retained in observations.jsonl. "
         "CSV source_locator identifies the raw file row/block or SI page."],
        ["Coverage", "Only structurally or source-coded extracted records are tabulated. "
         "Bibliography-only studies do not generate invented reaction rows. No ZINC stock overlap applied."],
    ]
    payload = {
        "sheets": [
            {"name": "Reactions", "columns": REACTION_COLUMNS, "rows": complete},
            {"name": "Pending", "columns": REACTION_COLUMNS, "rows": pending},
            {"name": "Observations", "columns": OBSERVATION_COLUMNS, "rows": observations},
            {"name": "Definitions", "columns": definitions[0],
             "rows": [dict(zip(definitions[0], row, strict=True)) for row in definitions[1:]]},
        ]
    }
    # Workbook payload excludes bulky raw records, which remain in the JSONL ledger.
    for sheet in payload["sheets"]:
        sheet["rows"] = [
            {k: row.get(k) for k in sheet["columns"]} for row in sheet["rows"]
        ]
    (out / "workbook-data.json").write_text(json.dumps(payload, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--additional", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.out, tuple(args.additional)), indent=2))


if __name__ == "__main__":
    main()
