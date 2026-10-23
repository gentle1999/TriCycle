"""Export source-bound experimental DA scope, conditions, and limitations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from rdkit import Chem

from .da_space import canonical, dump_jsonl
from .reaction_table import csv_table

EXPERIMENTAL_COLUMNS = [
    "ene", "diene", "product", "sources", "record_id", "application",
    "experiment_type", "outcome", "yield_percent", "yield_qualifier", "yield_method",
    "selectivity", "solvent", "temperature_C", "time_h", "scale_mmol",
    "concentration_M", "ene_equivalents", "additives", "scope_status",
    "structure_status", "ene_smiles", "diene_smiles", "product_smiles",
    "tethered_substrate", "product_stage", "substrate_feature",
    "practical_limitation", "mechanism_evidence", "source_locator", "notes",
    "k2_value", "k2_error", "k2_units", "kinetic_method",
    "time_qualifier", "conversion_percent", "conversion_qualifier",
    "scan_rate_C_min", "cooling_gel_temperature_C", "heating_gel_temperature_C",
    "equilibrium_gel_temperature_C", "maleimide_to_furan_ratio",
    "functionality_diene", "functionality_ene", "theoretical_gel_conversion",
    "theoretical_gel_temperature_C", "gelation_status",
    "k_forward_reported", "k_forward_units", "k_reverse_reported", "k_reverse_units",
    "topology", "tethered_reactant_smiles", "structure_source_locator",
    "incorporated_water_equivalents",
]
KINETIC_FIT_COLUMNS = [
    "ene", "diene", "product", "sources", "fit_id", "experiment_record_id",
    "arrhenius_fit_id", "method", "solvent", "temperature_C", "kinetic_order",
    "apparent_rate_value", "apparent_rate_units", "fit_r2", "source_locator", "notes",
]
ARRHENIUS_COLUMNS = [
    "ene", "diene", "product", "sources", "fit_id", "method", "solvent",
    "kinetic_order", "temperatures_C", "activation_energy_kJ_mol",
    "preexponential_value", "preexponential_units", "fit_r2", "source_locator", "notes",
]
KINETIC_COLUMNS = [
    "ene", "diene", "product", "sources", "record_id", "solvent",
    "temperature_C", "k2_value", "k2_units", "measurement", "scope_status",
    "ene_smiles", "diene_smiles", "product_smiles", "initial_da_adduct_smiles",
    "product_evidence", "source_locator", "notes",
]


def validate_curated(rows: list[dict]) -> None:
    """Reject ambiguous yield encoding and fabricated products for failed tests."""
    ids = set()
    for row in rows:
        if not all(row.get(key) for key in ("ene", "diene", "sources", "source_locator")):
            raise ValueError("Missing substrate or source identity")
        if row["record_id"] in ids:
            raise ValueError("Duplicate experimental record_id")
        ids.add(row["record_id"])
        value = row.get("yield_percent")
        if value is not None and not 0 <= value <= 100:
            raise ValueError("Yield outside percentage bounds")
        if row.get("outcome") in ("no_reaction", "decomposition") and (
            row.get("product_smiles") or row.get("yield_percent") is not None
        ):
            raise ValueError("Failure is not a characterized zero-yield product")
        rate = row.get("k2_value")
        if rate is not None:
            if not math.isfinite(rate) or rate <= 0 or row.get("k2_units") != "M^-1 s^-1":
                raise ValueError("Kinetic rate requires a positive finite value and explicit units")
            if not row.get("kinetic_method"):
                raise ValueError("Kinetic rate requires a measurement or inference method")
        error = row.get("k2_error")
        if error is not None and (
            rate is None or not math.isfinite(error) or error < 0
        ):
            raise ValueError("Kinetic uncertainty requires a rate and a nonnegative finite value")
        conversion = row.get("conversion_percent")
        if conversion is not None and not 0 <= conversion <= 100:
            raise ValueError("Conversion outside percentage bounds")
        for field in ("scan_rate_C_min", "maleimide_to_furan_ratio"):
            number = row.get(field)
            if number is not None and (not math.isfinite(number) or number <= 0):
                raise ValueError("Material scan rate and composition ratio must be positive")
        if row.get("outcome") == "network_gelation_not_observed" and any(
            row.get(field) is not None for field in (
                "yield_percent", "conversion_percent", "cooling_gel_temperature_C",
                "heating_gel_temperature_C", "equilibrium_gel_temperature_C",
            )
        ):
            raise ValueError("No gelation is not a numerical chemical conversion or gel temperature")
        for field in ("ene_smiles", "diene_smiles", "product_smiles", "tethered_reactant_smiles"):
            if row.get(field):
                canonical(row[field])
        water = row.get("incorporated_water_equivalents")
        if water is not None:
            if type(water) is not int or water < 0:
                raise ValueError("Incorporated water requires a nonnegative integer stoichiometry")
            keys = ("ene_smiles", "diene_smiles", "product_smiles")
            if not all(row.get(k) for k in keys) or row.get("tethered_reactant_smiles"):
                raise ValueError("Water accounting requires complete intermolecular endpoint graphs")
            ene, diene, product = [Chem.MolFromSmiles(row[k]) for k in keys]
            def inventory(mol):
                return Counter((a.GetAtomicNum(), a.GetIsotope()) for a in Chem.AddHs(mol).GetAtoms())
            inputs = inventory(ene) + inventory(diene) + Counter({(1, 0): 2 * water, (8, 0): water})
            if inputs != inventory(product) or (
                Chem.GetFormalCharge(ene) + Chem.GetFormalCharge(diene) != Chem.GetFormalCharge(product)
            ):
                raise ValueError("Endpoint graphs do not balance with the recorded incorporated water")
        if row.get("tethered_reactant_smiles"):
            if row.get("topology") != "intramolecular" or any(
                row.get(k) for k in ("ene_smiles", "diene_smiles")
            ):
                raise ValueError("A tethered substrate must remain one intramolecular reactant")
            reactant = Chem.MolFromSmiles(row["tethered_reactant_smiles"])
            if len(Chem.GetMolFrags(reactant)) != 1:
                raise ValueError("A tethered substrate must be connected")
            if row.get("product_smiles"):
                product = Chem.MolFromSmiles(row["product_smiles"])
                inventories = [Counter(
                    (a.GetAtomicNum(), a.GetIsotope()) for a in Chem.AddHs(mol).GetAtoms()
                ) for mol in (reactant, product)]
                if inventories[0] != inventories[1] or Chem.GetFormalCharge(reactant) != Chem.GetFormalCharge(product):
                    raise ValueError("Tethered DA endpoint graphs are not atom/charge balanced")
        for value_key, units_key in (
            ("k_forward_reported", "k_forward_units"),
            ("k_reverse_reported", "k_reverse_units"),
        ):
            rate = row.get(value_key)
            if rate is not None and (
                not math.isfinite(rate) or rate <= 0 or not row.get(units_key)
            ):
                raise ValueError("Reported material rates require positive values and units")


def validate_fits(scope: list[dict], fits: list[dict], arrhenius: list[dict]) -> None:
    """Validate source-fit joins without counting model fits as new experiments."""
    parents = {r["record_id"]: r for r in scope}
    groups = {r["fit_id"]: r for r in arrhenius}
    if len(groups) != len(arrhenius) or len({r["fit_id"] for r in fits}) != len(fits):
        raise ValueError("Duplicate kinetic fit identity")
    for row in fits:
        parent = parents.get(row["experiment_record_id"])
        group = groups.get(row["arrhenius_fit_id"])
        if parent is None or group is None:
            raise ValueError("Kinetic fits require existing experiment and Arrhenius joins")
        if any(row.get(k) != parent.get(k) for k in ("ene", "diene", "product", "sources", "temperature_C")):
            raise ValueError("Kinetic fit differs from its source experiment")
        if any(row.get(k) != group.get(k) for k in ("ene", "diene", "product", "sources", "method", "solvent", "kinetic_order")):
            raise ValueError("Kinetic fit differs from its Arrhenius group")
        if row["kinetic_order"] not in (1, 2, 3):
            raise ValueError("Unsupported source kinetic order")
        if not math.isfinite(row["apparent_rate_value"]) or row["apparent_rate_value"] <= 0:
            raise ValueError("Apparent kinetic coefficients must be positive")
        if not row.get("apparent_rate_units") or not row.get("source_locator"):
            raise ValueError("Kinetic fits require units and source locators")
    for row in [*fits, *arrhenius]:
        if not math.isfinite(row["fit_r2"]) or not 0 <= row["fit_r2"] <= 1:
            raise ValueError("Kinetic fit R squared must be finite and bounded")
    for row in arrhenius:
        temperatures = row["temperatures_C"]
        if len(temperatures) < 2 or len(set(temperatures)) != len(temperatures):
            raise ValueError("Arrhenius fits require distinct source temperatures")
        available = [r["temperature_C"] for r in fits if r["arrhenius_fit_id"] == row["fit_id"]]
        if len(available) != len(set(available)) or not set(temperatures) <= set(available):
            raise ValueError("Arrhenius source temperatures do not join to kinetic fits")
        if (not math.isfinite(row["activation_energy_kJ_mol"])
                or not math.isfinite(row["preexponential_value"])
                or row["preexponential_value"] <= 0
                or not row.get("preexponential_units") or not row.get("source_locator")):
            raise ValueError("Invalid Arrhenius source values, units or locator")


def kinetics(source: Path, metadata: Path) -> list[dict]:
    """Keep measured kinetic conditions separate from a validated mechanism claim."""
    meta = json.loads(metadata.read_text())
    entry = next(r for r in meta["files"] if r["key"] == "data.csv")
    if hashlib.md5(source.read_bytes()).hexdigest() != entry["checksum"].split(":")[1]:
        raise ValueError("Tetrazine CSV differs from the publisher record")
    records = []
    with source.open() as handle:
        rows = csv.reader(handle)
        next(rows)
        for line, raw in enumerate(rows, 2):
            for condition in range(3):
                offset = 7 + condition * 3
                solvent, temperature, rate = raw[offset:offset + 3]
                if not rate.strip():
                    continue
                records.append({
                    "record_id": f"TCO_{raw[0]}_condition_{condition + 1}",
                    "ene": raw[1], "diene": raw[2],
                    "product": canonical(raw[6]),
                    "sources": "https://doi.org/10.5281/zenodo.18701607",
                    "solvent": solvent, "temperature_C": float(temperature),
                    "k2_value": float(rate), "k2_units": "M^-1 s^-1",
                    "measurement": "Stopped-flow spectrophotometry",
                    "scope_status": "experimental_kinetics_primary_paper_mechanism_audit_pending",
                    "ene_smiles": canonical(raw[3]), "diene_smiles": canonical(raw[4]),
                    "product_smiles": canonical(raw[6]),
                    "initial_da_adduct_smiles": canonical(raw[5]),
                    "product_evidence": "Source structural representation; not an isolated yield",
                    "source_locator": f"tetrazine.csv:row={line}:condition={condition + 1}",
                    "notes": "Rate units and measurement method verified from Zenodo metadata. "
                             "Final ligation product differs from the initial [4+2] adduct.",
                    "raw_source_record": raw,
                })
    return records


def build(
    data: Path, curated: Path, out: Path,
    kinetic_fits: Path | None = None, arrhenius_fits: Path | None = None,
) -> dict:
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads(curated.read_text())
    validate_curated(rows)
    excluded = [r for r in rows if r["scope_status"].startswith("excluded")]
    scope = [r for r in rows if not r["scope_status"].startswith("excluded")]
    if (kinetic_fits is None) != (arrhenius_fits is None):
        raise ValueError("Kinetic and Arrhenius fit inputs must be supplied together")
    fits = json.loads(kinetic_fits.read_text()) if kinetic_fits is not None else []
    arrhenius = json.loads(arrhenius_fits.read_text()) if arrhenius_fits is not None else []
    validate_fits(scope, fits, arrhenius)
    kinetic_source = data / "sources/tetrazine.csv"
    kinetic_meta = data / "sources/experimental/tetrazine-zenodo.json"
    pending = kinetics(kinetic_source, kinetic_meta)
    for name, items, cols in (
        ("experimental_scope", scope, EXPERIMENTAL_COLUMNS),
        ("kinetics_pending", pending, KINETIC_COLUMNS),
        ("excluded", excluded, EXPERIMENTAL_COLUMNS),
    ):
        csv_table(out / f"{name}.csv", items, cols)
        dump_jsonl(out / f"{name}.jsonl", items)
    for name, items, columns in (
        ("kinetic_fits", fits, KINETIC_FIT_COLUMNS),
        ("arrhenius_fits", arrhenius, ARRHENIUS_COLUMNS),
    ):
        if items:
            csv_table(out / f"{name}.csv", items, columns)
            dump_jsonl(out / f"{name}.jsonl", items)
    definitions = [
        {"Field": "Experimental", "Meaning": "One reported product/condition or failed test per row. "
         "Source compound codes are retained where structures have not been digitized."},
        {"Field": "Yield", "Meaning": "Exact, lower-bound, trace, NMR and isolated yields are distinct. "
         "Blank is unavailable; no reaction is not automatically a numerical zero yield."},
        {"Field": "Kinetic measurements", "Meaning": "k2_value and k2_error are reported in M^-1 s^-1. "
         "Direct measurements and competition-derived rates are distinguished by kinetic_method. "
         "Source uncertainty definitions are retained in notes; none are inferred."},
        {"Field": "Conversion and time", "Meaning": "Conversion is not isolated yield. "
         "Qualitative completion remains a qualifier with no invented numerical value. "
         "time_qualifier preserves upper bounds such as completion before the first assay."},
        {"Field": "KineticsPending", "Meaning": "Measured experimental kinetics with source structures. "
         "Primary article and mechanism audit remain pending; not confirmed scope."},
        {"Field": "Excluded", "Meaning": "Explicitly nonconcerted paths from mixed-mechanism papers. "
         "Never counted as eligible DA scope."},
        {"Field": "Products", "Meaning": "Initial [4+2] adducts, hydrated products and final ligation "
         "products are identified separately. No reaction products are generated."},
        {"Field": "Incorporated water", "Meaning": "incorporated_water_equivalents is the net number "
         "of water molecules in a source-transcribed molecular endpoint relative to ene plus diene. "
         "Zero denotes an unhydrated adduct; blank means not audited or unresolved. This is not a "
         "solvent feed ratio and does not establish whether hydration precedes or follows DA."},
        {"Field": "Tethered substrates", "Meaning": "A digitized intramolecular input stays whole "
         "in tethered_reactant_smiles. Independent ene/diene SMILES remain blank. A connectivity-only "
         "scheme transcription does not resolve source relative or absolute stereochemistry."},
        {"Field": "Materials", "Meaning": "A reversible polymer network is an ensemble, not one "
         "molecular product. No gelation does not imply no DA reaction. Scan rates, cooling/heating "
         "gel points, inferred equilibrium gel points and theoretical predictions remain separate. "
         "Network preparation conditions are not measurement temperatures."},
        {"Field": "KineticFits and ArrheniusFits", "Meaning": "Alternative source kinetic-order "
         "fits join the same experiment_record_id. They do not add independent experiments. "
         "Reported apparent coefficients retain their units and normalization, and are not "
         "automatically treated as molecular second-order constants. Arrhenius fits retain "
         "the source temperature subset and are not refitted."},
        {"Field": "Coverage", "Meaning": "An expanding extraction snapshot, not a complete survey. "
         "Synthetic applications, negative outcomes and scale-up records extend computational data."},
    ]
    first_kinetic = next(
        (i + 2 for i, row in enumerate(scope) if row.get("k2_value") is not None), None,
    )
    kinetic_previews = []
    if first_kinetic is not None:
        last = min(first_kinetic + 3, len(scope) + 1)
        kinetic_previews = [
            {"label": "curated-kinetics", "range": f"AF{first_kinetic}:AI{last}"},
            {"label": "new-substrates", "range": f"A{first_kinetic}:D{last}"},
        ]
    sheets = [
        {"name": "Experimental", "columns": EXPERIMENTAL_COLUMNS, "rows": scope,
         "previewRanges": kinetic_previews},
        {"name": "KineticsPending", "columns": KINETIC_COLUMNS, "rows": pending},
        {"name": "Excluded", "columns": EXPERIMENTAL_COLUMNS, "rows": excluded},
        {"name": "Definitions", "columns": ["Field", "Meaning"], "rows": definitions},
    ]
    for name, items, columns in (
        ("KineticFits", fits, KINETIC_FIT_COLUMNS),
        ("ArrheniusFits", arrhenius, ARRHENIUS_COLUMNS),
    ):
        if items:
            sheets.insert(-1, {"name": name, "columns": columns, "rows": items})
    (out / "workbook-data.json").write_text(json.dumps({"sheets": sheets}, ensure_ascii=False))
    result = {
        "experimental_rows": len(scope), "kinetic_conditions_pending": len(pending),
        "excluded_nonconcerted_rows": len(excluded),
        "experimental_outcomes": dict(Counter(r["outcome"] for r in scope)),
        "experimental_primary_dois": sorted({
            s.removeprefix("https://doi.org/").lower()
            for r in scope for s in r["sources"].splitlines()
            if s.startswith("https://doi.org/") and not s.startswith("https://doi.org/10.5281/")
        }),
        "curated_kinetic_observations": sum(r.get("k2_value") is not None for r in scope),
        "apparent_kinetic_fit_records_not_experiments": len(fits),
        "arrhenius_fit_records_not_experiments": len(arrhenius),
        "not_a_unique_reaction_count": True,
        "sources": [{
            "path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        } for p in (curated, kinetic_source, kinetic_meta, kinetic_fits, arrhenius_fits) if p is not None],
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kinetic-fits", type=Path)
    parser.add_argument("--arrhenius-fits", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.curated, args.out, args.kinetic_fits, args.arrhenius_fits), indent=2))
