"""Render an evidence-linked report and molecular structure examples for a DA audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import Draw, rdDepictor
from tricycle_core.errors import InvalidRequestError
from tricycle_reactionopt import DielsAlderEnumerationRequest as Request
from tricycle_reactionopt import DielsAlderSubstratePair as Pair
from tricycle_reactionopt import enumerate_diels_alder_reactions
from tricycle_reactionopt.diels_alder import ENUMERATION_VERSION, mapped_reaction_csv_fields
from tricycle_reactionopt.screening_rules import ScreeningRules, SubstrateScreener

CASES = [
    ("Alkyne", "C#C", "C=CC=C"),
    ("Asymmetric alkyne", "CC#C", "C=C(C)C=C"),
    ("C=N ene", "C=N", "C=CC=C"),
    ("N=N ene", "N=N", "C=CC=C"),
    ("Aza diene", "C=C", "C=CN=N"),
    ("Nitrile substituent", "C=CC#N", "C=C(C)C=C"),
    ("Cyclopentadiene", "C=C", "C1C=CC=C1"),
    ("Furan carbon-only site", "C=C", "c1ccoc1"),
    ("Thiophene carbon-only site", "C=C", "c1ccsc1"),
    ("N-oxide resonance regression", "C=C", "[O-][n+]1cccnc1"),
    ("Fluorinated substituent", "C=C", "C=CC=CC(F)(F)F"),
    ("Equivalent allene sites", "C=C=C", "C=CC=C"),
    ("Spectator ions", "C=C.[NH4+].[Cl-]", "C=CC=C"),
    ("E ene", "C/C=C/C", "C=CC=C"),
    ("Z ene", "C/C=C\\C", "C=CC=C"),
    ("E,E diene", "C=C", "C/C=C/C=C/C"),
    ("E,Z diene", "C=C", "C/C=C/C=C\\C"),
    ("Trans macrocyclic ene", "C1CCC/C=C/CC1", "C=CC=C"),
    ("Cis macrocyclic ene", "C1CCC/C=C\\CC1", "C=CC=C"),
    ("Remote specified stereocenter", "C[C@H](F)C=C", "C=CC=C"),
]
REJECTED = [
    ("Benzene ene", "c1ccccc1", "C=CC=C"),
    ("Benzene-borrowing diene", "C=C", "C=Cc1ccccc1"),
    ("Anthracene benzene-borrowing paths", "C=C", "c1ccc2cc3ccccc3cc2c1"),
    ("D-type constrained diene", "C=C", "C=C1C=COC1"),
    ("Nitrile as ene", "C#N", "C=CC=C"),
    ("O reacting center", "C=O", "C=CC=C"),
    ("S reacting center", "C=S", "C=CC=C"),
    ("Tetrazine: multiple site classes", "C=C", "c1nncnn1"),
    ("Multiple inequivalent ene sites", "C=CCC(Cl)=C", "C=CC=C"),
]


def source_drawing(smiles: str, role: str) -> tuple[Any, list[int]]:
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(Chem.MolFromSmiles(smiles)))
    sites = getattr(SubstrateScreener(ScreeningRules()).reactive_sites(mol), role)
    return mol, sorted({a for site in sites for a in site})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit, out = args.audit.resolve(), args.output.resolve()
    manifest = json.loads((audit / "manifest.json").read_text())
    if manifest["status"] != "passed":
        raise ValueError("A failed audit cannot support a passed report")
    for path, expected in manifest["bindings"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Audit source changed: {path}")
    for name, expected in manifest["outputs"].items():
        if hashlib.sha256((audit / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Audit result changed: {name}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "structures").mkdir()
    example_rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    for index, (name, ene, diene) in enumerate(CASES, 1):
        result = enumerate_diels_alder_reactions(Request((Pair(ene, diene),)))
        if not result.complete:
            raise ValueError(f"Incomplete example: {name}")
        example_rows.extend({"example": name, **row} for row in result.candidates)
        molecules, highlights = [], []
        labels = [f"{name}: ene", "diene (accepted sites)"]
        for smi, role in ((ene, "ene"), (diene, "diene")):
            mol, atoms = source_drawing(smi, role)
            molecules.append(mol)
            highlights.append(atoms)
        for i, row in enumerate(result.candidates, 1):
            mol = Chem.MolFromSmiles(row["mapped_reaction_smiles"].split(">>")[1])
            core = {
                int(v)
                for field in ("ene_site_atom_maps", "diene_site_atom_maps")
                for v in row[field].split(";")
            }
            highlights.append([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() in core])
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            molecules.append(mol)
            labels.append(f"product {i}/{len(result.candidates)}")
        for molecule in molecules:
            rdDepictor.Compute2DCoords(molecule, useRingTemplates=True)
        image = Draw.MolsToGridImage(
            molecules,
            molsPerRow=3,
            subImgSize=(340, 240),
            legends=labels,
            highlightAtomLists=highlights,
            useSVG=True,
        )
        file = f"structures/example-{index:02}.svg"
        (out / file).write_text(image)
        examples.append(
            {
                "name": name,
                "ene": ene,
                "diene": diene,
                "products": len(result.candidates),
                "audit": result.pair_audits[0],
                "figure": file,
            }
        )
    for name, ene, diene in REJECTED:
        try:
            enumerate_diels_alder_reactions(Request((Pair(ene, diene),)))
        except InvalidRequestError as exc:
            negatives.append({"name": name, "ene": ene, "diene": diene, "reason": str(exc)})
        else:
            raise ValueError(f"Forbidden-site negative control unexpectedly passed: {name}")
    (out / "examples.json").write_text(
        json.dumps({"positive": examples, "negative": negatives}, indent=2) + "\n"
    )
    with (out / "example-products.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ["example", *mapped_reaction_csv_fields()])
        writer.writeheader()
        writer.writerows(example_rows)
    root = Path.cwd()
    code = root / "packages/tricycle-reactionopt/src/tricycle_reactionopt"
    selection = (root / manifest["config"]["selection_dir"]).resolve()
    c = manifest["counts"]
    coverage = manifest["coverage"]
    pair_count = coverage["ene"]["molecules"] * coverage["diene"]["molecules"]
    lines = [
        "# Site-aligned Diels–Alder product enumeration: implementation and actual validation",
        "",
        f"Generated: {datetime.now().astimezone().date().isoformat()}. Runtime enumeration schema: `{ENUMERATION_VERSION}`; screening site policy: `{ScreeningRules().version}`; audit RDKit: `{manifest['rdkit']}`.",
        "",
        f"The audit passed **{manifest['pair_checks']:,} pair checks** covering **{coverage['ene']['molecules']:,} enes and {coverage['diene']['molecules']:,} dienes** and **{coverage['ene']['classes']} × {coverage['diene']['classes']} occupied class combinations**. It emitted **{c['products']:,} product records**, visited **{c['pathways']:,} pathways** and **{c['assignments']:,} stereo assignments**. The class-matrix connectivity sets matched the independent RDKit oracle.",
        "",
        f"**Meaning of completeness:** accepted raw site paths, both orientations and recognized unspecified stereo assignments were traversed for the checked pairs under the retained invertible-atom policy. The selected Cartesian space contains **{pair_count:,} substrate pairs**; this representative audit does not enumerate every pair or establish chemical viability. No quantum calculation or RitS inference is performed by the audit.",
        "",
        "## Why the implementation needed correction",
        "",
        "| Finding | Previous behavior | Current behavior |",
        "| --- | --- | --- |",
        "| Site-policy drift | A separate generic reaction SMARTS found sites independently of screening | Calls the same `reactive_sites` API and enforces `(1,0)` for ene / `(0,1)` for diene |",
        "| Alkyne support | Acetylene + butadiene had no supported match | C≡C becomes C=C in the six-membered primary adduct |",
        "| Forbidden sites | Benzene as ene, benzene-borrowing diene and D-type paths could produce rows | These sites are rejected before product construction |",
        "| Symmetry | Template matches and deduplication did not establish alignment to current site classes | Count one non-equivalent class for admission, visit every accepted raw member and both orientations |",
        "| Stereo transfer | Depiction/wedge-dependent logic; implicit cis handling extended to ring alkenes generally | Site-local tetrahedral permutation parity; explicit macrocyclic E/Z retained |",
        "| Resonance and explicit H | The initial revised implementation added H before Kekulé assignment, shifting some heteroaromatic bonds | Freeze the screening canonical Kekulé graph before adding H |",
        "| Spectators | A disconnected spectator could disappear in the reaction template | Combine and edit complete source graphs; preserve every source atom |",
        "| Completeness | Product rows alone gave insufficient traversal evidence | Expected/visited pathway and stereo counts accompany the CSV |",
        "",
        "Historical implementation probes and failure records remain in their original artifact directories. This report makes claims only about its explicitly bound audit inputs and outputs.",
        "",
        "## Product construction and exhaustive traversal",
        "",
        "```mermaid",
        "flowchart TD",
        ' A["Canonical isomeric substrate graph"] --> B["Shared v8 accepted sites and symmetry classes"]',
        ' B --> C["Require ene 1/0 and diene 0/1 classes"]',
        ' C --> D["Freeze Kekule bonds; add explicit mapped H"]',
        ' D --> E["All raw ene sites x all raw diene paths x two orientations"]',
        ' E --> F["Edit four bond orders; add two C/N cross-bonds"]',
        ' F --> G["Enumerate every recognized unspecified stereo assignment"]',
        ' G --> H["Apply source E/Z suprafacial constraints"]',
        ' H --> I["Canonical isomeric product deduplication"]',
        ' I --> J["Mapped product CSV and complete traversal audit"]',
        "```",
        "",
        "For ene atoms `e0/e1` and diene path `d0=d1–d2=d3`, form `e0–d0` and `e1–d3`; decrease the ene bond order by one; set diene bond orders to `1,2,1`. Reverse the diene path to test the other regio-orientation. The six original reactive atoms remain in the primary product. Nitrile C≡N is retained as a substituent, never selected as an ene center. O/S atoms may remain in bridges or substituents but are not reacting centers.",
        "",
        "The shared API's atom indices refer to a canonical round-trip graph. Enumeration uses that same graph and fixes its Kekulé bond assignment before explicit-H addition. It does not enumerate arbitrary alternative resonance forms outside the screening policy. The population gates (allowed elements, total molecular charge, alkyl radius, fully specified ZINC stereo and P95) are not silently reapplied to arbitrary enumeration inputs.",
        "",
        "Specified non-invertible remote stereochemistry is retained. Reactive-site E/Z transfers to same/opposite substituent-face constraints. Small-ring alkenes without explicit E/Z use ring-implied cis; unspecified macrocyclic alkenes are not forced cis. The existing invertible-center SMARTS policy is unchanged: matching trivalent neutral N/P/As, trivalent O/S/Se cations and the listed trivalent halogen dications lose product stereo tags and are not independently enumerated. Accordingly, preservation and exhaustiveness claims exclude those intentionally unmarked centers.",
        "",
        "Default enumeration has no pathway or isomer cap, no stochastic stereo sampling and no embedding rejection. `max_products_per_pair` is an optional raw site/orientation pathway cap; `max_isomers_per_product` caps attempted stereo assignments per pathway **before** filtering and deduplication. Any actual truncation sets `complete=false`, including when a capped prefix contains no accepted product. Expected stereo assignment counts are compared with visited counts.",
        "",
        "Product deduplication removes atom-map labels for identity but preserves isomeric SMILES, isotopes and charges. Enantiomers and diastereomers remain distinct. Equivalent site mappings that lead to the same product produce one representative mapped row, with all explored paths retained in the audit. This is not a listing of every equivalent atom mapping as a separate reaction.",
        "",
        "## Actual coverage and results",
        "",
        "| Check group | Pair checks | Product records | Connectivity records | Raw pathways | Stereo assignments | Failed / incomplete |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    group_labels = {
        "ene_vs_butadiene": "Every selected ene × butadiene",
        "ene_vs_cyclopentadiene": "Every selected ene × cyclopentadiene",
        "diene_vs_ethylene": "Ethylene × every selected diene",
        "diene_vs_acetylene": "Acetylene × every selected diene",
        "class_matrix": f"First frozen pick per class: {coverage['ene']['classes']} × {coverage['diene']['classes']}",
    }
    for group, stats in manifest["groups"].items():
        lines.append(
            f"| {group_labels[group]} | {stats['checks']:,} | {stats['products']:,} | {stats['connectivities']:,} | {stats['pathways']:,} | {stats['assignments']:,} | 0 / 0 |"
        )
    lines += [
        f"| **Total** | **{manifest['pair_checks']:,}** | **{c['products']:,}** | **{c['connectivities']:,}** | **{c['pathways']:,}** | **{c['assignments']:,}** | **0 / 0** |",
        "",
        f"These checks contain **{manifest['unique_smiles_pairs']:,} distinct ordered SMILES pairs**; {manifest['pair_checks'] - manifest['unique_smiles_pairs']:,} checks repeat pairs across groups. Product and connectivity counts sum within each check and are not globally unique molecule counts.",
        "",
        f"All {c['products']:,} product records passed the audit's sanitization, atom-map, atom/isotope/charge, bond-connectivity, and native explicit-H parser checks. The class-matrix oracle separately checks connectivity construction.",
        "",
        "The independent oracle uses RDKit reaction templates restricted to the accepted sites and compares non-stereo connectivity sets. It shares RDKit and site definitions with the native implementation; it does not independently certify stereochemistry, physical reactivity, or a transition state.",
        "",
        "## Expanded-scope examples: actual products",
        "",
        f"All structures below are generated from actual enumeration output. **Every product for each example is shown**, with the accepted reacting atoms in the substrates and corresponding six-atom core highlighted. The allene input has two equivalent raw ene bonds, both traversed; only one distinct product survives. [Complete example product table]({out / 'example-products.csv'}) includes explicit-H mapped reaction SMILES and site map numbers.",
        "",
        "| Example | Ene SMILES | Diene SMILES | Distinct products | Traversed pathways |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for ex in examples:
        lines.append(
            f"| {ex['name']} | `{ex['ene']}` | `{ex['diene']}` | {ex['products']} | {ex['audit']['pathways_visited']} |"
        )
    for ex in examples:
        lines += [
            "",
            f"### {ex['name']}",
            "",
            f"![{ex['name']}: both reactants and every enumerated primary adduct]({out / ex['figure']})",
        ]
    lines += [
        "",
        "## Negative controls remain outside the current site policy",
        "",
        "| Control | Ene | Diene | Observed rejection |",
        "| --- | --- | --- | --- |",
    ]
    for row in negatives:
        lines.append(f"| {row['name']} | `{row['ene']}` | `{row['diene']}` | `{row['reason']}` |")
    lines += [
        "",
        "Tetrazine and anthracene are not restored by a product-only override: the current one-class and benzene-borrowing rules are authoritative. A heteroatom elsewhere in furan/thiophene does not make the all-carbon diene path an O/S reaction center. Graph output for those examples does not establish DA accessibility.",
        "",
        "## Remaining limits",
        "",
        f"- Complete traversal is established only for the tested pairs under the declared policy. A complete library for the {pair_count:,}-pair Cartesian space requires per-pair enumeration and traversal receipts.",
        "- Only primary intermolecular atom-conserving [4+2] adducts are covered. Nitrogen extrusion, fragmentation, proton transfer, rearrangements, alternative reaction mechanisms and intramolecular role assignment are outside this enumerator.",
        "- Completeness refers to RDKit-recognized tetrahedral/E/Z assignments with the retained invertible-atom exception. It is not a claim about every axial, atropisomeric, non-tetrahedral or conformational state.",
        "- No geometry or energy screen removes implausible topologies/stereoisomers. No endo/exo energy preference, catalyst, solvent or reaction condition is inferred. Valid graph and mapping checks cannot certify a concerted mechanism or practical reactivity.",
        "",
        "## Reproduction, files and provenance",
        "",
        f"Frozen selection: [selection.json]({selection / 'selection.json'}), unchanged freeze `{manifest['config']['selection_freeze_sha256']}`. No history-derived anchors, changes to P95, classification, sampling or fingerprint settings were made.",
        "",
        f"- [Audit manifest with input/code/output hashes]({audit / 'manifest.json'})",
        f"- [All pair checks with source ZINC IDs and classes]({audit / 'pairs.csv'})",
        f"- [{c['products']:,} mapped product records, gzip CSV]({audit / 'products.csv.gz'})",
        f"- [Per-pathway expected/visited evidence, gzip JSONL]({audit / 'pathways.jsonl.gz'})",
        f"- [Native product enumeration]({code / 'diels_alder.py'}) and [stereochemical constraints]({code / 'da_stereo.py'})",
        f"- [Shared site predicates]({code / 'screening_rules.py'}) and [regression tests]({root / 'packages/tricycle-reactionopt/tests/test_da_site_alignment.py'})",
        f"- [Audit driver]({root / 'analysis/literature/da_enumeration_audit.py'}) and [configuration]({root / 'configs/da-product-enumeration-audit.toml'})",
        "",
        "```bash",
        "PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src \\",
        "  .venv/bin/python analysis/literature/da_enumeration_audit.py \\",
        "  configs/da-product-enumeration-audit.toml",
        "```",
        "",
        "A repeat audit requires a fresh configured output directory. Reusing an existing destination is rejected. The report renderer verifies every source and audit-output hash before drawing examples.",
        "",
        "This report supersedes the double-bond-only enumerator limitation in the previously frozen substrate workflow report; the historical report and its input records remain unchanged.",
        "",
        "Implementation reference: [RDKit stereoisomer enumeration documentation](https://rdkit.org/docs/source/rdkit.Chem.EnumerateStereoisomers.html) describes unlimited `maxIsomers=0` traversal, unspecified-only enumeration and the embedding heuristic. [RDKit Book: stereochemistry](https://www.rdkit.org/docs/RDKit_Book.html) describes supported stereo representations. Those toolkit contracts delimit the completeness claim above.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    receipt = {
        "audit": str(audit / "manifest.json"),
        "audit_sha256": hashlib.sha256((audit / "manifest.json").read_bytes()).hexdigest(),
        "report_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files": {
            str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in out.rglob("*")
            if p.is_file()
        },
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(out / "report.md")


if __name__ == "__main__":
    main()
