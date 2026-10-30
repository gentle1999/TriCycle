"""Draw the first selected molecules per structural class with accepted sites."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_per_class(rows: list[dict], count: int) -> dict[str, list[dict]]:
    """Use the frozen within-class pick rank, never a new diversity selection."""
    if count < 1:
        raise ValueError("count must be positive")
    groups = defaultdict(list)
    for row in rows:
        groups[row["class_id"]].append(row)
    result = {}
    for identifier, members in sorted(groups.items()):
        members.sort(key=lambda row: int(row["pick_rank"]))
        if [int(row["pick_rank"]) for row in members] != list(range(1, len(members) + 1)):
            raise ValueError("Missing or duplicate within-class pick ranks")
        if len({row["isomeric_smiles"] for row in members}) != len(members):
            raise ValueError("Repeated molecular identity in a selected class")
        result[identifier] = members[:count]
    return result


def accepted_site_drawing(row: dict, classifier: Any) -> Any:
    """Canonical graph indices are shared by runtime sites and 2D drawing."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    molecule = Chem.MolFromSmiles(row["isomeric_smiles"])
    if molecule is None:
        raise ValueError("Selected molecular identity failed parsing")
    smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
    molecule = Chem.MolFromSmiles(smiles)
    if Chem.MolToSmiles(molecule, isomericSmiles=True) != smiles:
        raise ValueError("Canonical drawing identity is not stable")
    decision = classifier.screener.evaluate(smiles)
    if getattr(decision, row["role"] + "_reason") != "accepted":
        raise ValueError("Selected structure failed the current strict screen")
    actual = classifier.classify(smiles, row["role"])
    if actual.class_id != row["class_id"]:
        raise ValueError("Recorded primary class disagrees with runtime classification")
    sites = classifier.screener.reactive_sites(molecule)
    classes = sites.ene_classes if row["role"] == "ene" else sites.diene_classes
    paths = sites.ene if row["role"] == "ene" else sites.diene
    if len(classes) != 1 or set(classes[0]) != set(paths):
        raise ValueError("Displayed sites must all belong to the single admitted class")
    atom_indices = sorted({i for path in paths for i in path})
    bond_indices = sorted(
        {
            molecule.GetBondBetweenAtoms(a, b).GetIdx()
            for path in paths
            for a, b in zip(path[:-1], path[1:], strict=True)
        }
    )
    central = (
        sorted({molecule.GetBondBetweenAtoms(path[1], path[2]).GetIdx() for path in paths})
        if row["role"] == "diene"
        else []
    )
    matching = Chem.Mol(molecule)
    Chem.Kekulize(matching)
    for path in paths:
        orders = [
            matching.GetBondBetweenAtoms(a, b).GetBondTypeAsDouble()
            for a, b in zip(path[:-1], path[1:], strict=True)
        ]
        if row["role"] == "diene" and orders != [2, 1, 2]:
            raise ValueError("Highlighted diene is not a double-single-double path")
        if row["role"] == "ene" and orders not in ([2], [3]):
            raise ValueError("Highlighted ene is not a supported reacting bond")
    prepared = rdMolDraw2D.PrepareMolForDrawing(matching, kekulize=False)
    rdDepictor.Compute2DCoords(prepared)
    return prepared, {
        "canonical_drawing_smiles": smiles,
        "site_paths": paths,
        "highlighted_atoms": atom_indices,
        "highlighted_bonds": bond_indices,
        "highlighted_central_single_bonds": central,
        "inequivalent_site_classes": 1,
        "equivalent_raw_sites": len(paths),
        "class_revalidated": True,
    }


def build(source: Path, output: Path, per_class: int = 2) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from rdkit import rdBase
    from rdkit.Chem.Draw import rdMolDraw2D
    from tricycle_reactionopt import screening_rules, substrate_classes
    from tricycle_reactionopt.screening_rules import ScreeningRules
    from tricycle_reactionopt.substrate_classes import SubstrateClassifier

    source, output = source.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Atlas output must be empty")
    frozen = json.loads((source / "selection.json").read_text())
    if (
        frozen["status"] != "succeeded"
        or not frozen["selection_frozen_before_historical_comparison"]
    ):
        raise ValueError("A successful frozen substrate selection is required")
    if frozen["rdkit_version"] != rdBase.rdkitVersion:
        raise ValueError("RDKit differs from the frozen source")
    for module in (screening_rules, substrate_classes):
        assert module.__file__ is not None
        path = Path(module.__file__)
        if sha256(path) != frozen["code_bindings"][str(path)]:
            raise ValueError("Site/class predicates differ from the frozen source")
    classifier = SubstrateClassifier(ScreeningRules.from_mapping(frozen["screening_rules"]))
    groups = {}
    bindings = [
        {"path": str(source / "selection.json"), "sha256": sha256(source / "selection.json")}
    ]
    for role in ("ene", "diene"):
        path = source / f"selected-{role}.csv"
        if sha256(path) != frozen["roles"][role]["selected_sha256"]:
            raise ValueError("Selected table changed after freezing")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if any(row["role"] != role for row in rows):
            raise ValueError("Selected source contains a wrong-role row")
        groups[role] = first_per_class(rows, per_class)
        if len(groups[role]) != frozen["roles"][role]["occupied_classes"]:
            raise ValueError("Selected class coverage differs from the freeze")
        bindings.append({"path": str(path), "sha256": sha256(path)})
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}
    )
    role_colors = {"ene": (0.52, 0.71, 0.88), "diene": (0.39, 0.77, 0.70)}
    central_color = (0.98, 0.72, 0.38)
    records, site_audit, layouts, roles = [], [], [], {}
    for role in ("ene", "diene"):
        folder = output / role
        structures = folder / "structures"
        structures.mkdir(parents=True)
        keys = list(groups[role])
        images = {}
        for identifier, members in groups[role].items():
            for row in members:
                zinc = row["zinc_id"]
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", zinc) or zinc in images:
                    raise ValueError("ZINC drawing filename must be safe and unique")
                molecule, audit = accepted_site_drawing(row, classifier)
                for extension in ("svg", "png"):
                    drawer = (
                        rdMolDraw2D.MolDraw2DSVG(1000, 620, -1, -1, True)
                        if extension == "svg"
                        else rdMolDraw2D.MolDraw2DCairo(1000, 620)
                    )
                    options: Any = drawer.drawOptions()
                    options.prepareMolsBeforeDrawing = False
                    options.bondLineWidth = 2
                    options.padding = 0.09
                    options.highlightBondWidthMultiplier = 14
                    options.fixedFontSize = 22
                    color = role_colors[role]
                    drawer.DrawMolecule(
                        molecule,
                        highlightAtoms=audit["highlighted_atoms"],
                        highlightBonds=audit["highlighted_bonds"],
                        highlightAtomColors={i: color for i in audit["highlighted_atoms"]},
                        highlightBondColors={
                            i: central_color
                            if i in audit["highlighted_central_single_bonds"]
                            else color
                            for i in audit["highlighted_bonds"]
                        },
                    )
                    drawer.FinishDrawing()
                    drawing: Any = drawer.GetDrawingText()
                    path = structures / f"{zinc}.{extension}"
                    if extension == "svg":
                        path.write_text(drawing)
                    else:
                        path.write_bytes(drawing)
                images[zinc] = {"row": row, "audit": audit, "png": structures / f"{zinc}.png"}
                records.append(
                    {
                        "zinc_id": zinc,
                        "role": role,
                        "class_id": identifier,
                        "pick_rank": int(row["pick_rank"]),
                        "heavy_atom_count": int(row["heavy_atom_count"]),
                        "equivalent_raw_sites": audit["equivalent_raw_sites"],
                        "isomeric_smiles": row["isomeric_smiles"],
                        "source_file": row["source_file"],
                        "source_line": int(row["source_line"]),
                        "svg": f"{role}/structures/{zinc}.svg",
                        "page": keys.index(identifier) // 4 + 1,
                    }
                )
                site_audit.append({"zinc_id": zinc, "role": role, "class_id": identifier, **audit})
        page_records = []
        with PdfPages(folder / f"{role}-first-{per_class}-per-class.pdf") as pdf:
            for page, start in enumerate(range(0, len(keys), 4), 1):
                page_keys = keys[start : start + 4]
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.text(
                    0.05,
                    0.978,
                    f"{role.capitalize()} | first {per_class} selected molecules per class",
                    weight="bold",
                    fontsize=13,
                )
                fig.text(
                    0.05,
                    0.954,
                    f"Page {page}/{math.ceil(len(keys) / 4)} | class order: lexical class ID | molecule order: frozen pick rank",
                    fontsize=8,
                )
                for number, identifier in enumerate(page_keys):
                    top = 0.918 - number * 0.213
                    fig.text(0.05, top, identifier, fontsize=10, weight="bold")
                    members = groups[role][identifier]
                    for column in range(2):
                        left = 0.045 + column * 0.485
                        ax = fig.add_axes((left, top - 0.168, 0.455, 0.157))
                        ax.axis("off")
                        if column >= len(members):
                            ax.text(
                                0.5,
                                0.5,
                                "Only one selected molecule\nin this class",
                                ha="center",
                                va="center",
                                fontsize=9,
                                color="#7B838B",
                            )
                            continue
                        row = members[column]
                        entry = images[row["zinc_id"]]
                        ax.imshow(plt.imread(entry["png"]))
                        fig.text(
                            left + 0.2275,
                            top - 0.180,
                            f"ZINC ID: {row['zinc_id']} | pick {row['pick_rank']} | HA {row['heavy_atom_count']}",
                            ha="center",
                            fontsize=8,
                        )
                        fig.text(
                            left + 0.2275,
                            top - 0.193,
                            f"1 inequivalent site class; {entry['audit']['equivalent_raw_sites']} accepted raw match(es)",
                            ha="center",
                            fontsize=7.5,
                            color="#555F68",
                        )
                fig.text(
                    0.05,
                    0.028,
                    "Blue: ene reacting atoms/bonds. Teal: diene reacting core. Orange: diene central single bond(s).",
                    fontsize=7.5,
                )
                fig.text(
                    0.05,
                    0.014,
                    "All accepted symmetry-equivalent raw sites are highlighted. Source stereo is retained. These are graph sites, not reactivity evidence.",
                    fontsize=7,
                )
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                clipped = []
                for text in fig.findobj(matplotlib.text.Text):
                    if text.get_visible() and text.get_text():
                        box = text.get_window_extent(renderer)
                        if (
                            box.width
                            and box.height
                            and (
                                box.x0 < 0
                                or box.y0 < 0
                                or box.x1 > fig.bbox.x1
                                or box.y1 > fig.bbox.y1
                            )
                        ):
                            clipped.append(text.get_text())
                if clipped:
                    raise ValueError(f"Atlas page text clipped: {clipped}")
                name = f"page-{page:02}"
                fig.savefig(folder / f"{name}.png", dpi=180)
                fig.savefig(folder / f"{name}.svg")
                pdf.savefig(fig)
                plt.close(fig)
                layouts.append({"role": role, "page": page, "clipped_text": clipped})
                page_records.append({"page": page, "classes": page_keys, "image": name + ".png"})
                print(f"{role}: rendered page {page}/{math.ceil(len(keys) / 4)}", flush=True)
        roles[role] = {
            "classes": len(keys),
            "molecules": len(images),
            "singleton_classes": sum(len(v) == 1 for v in groups[role].values()),
            "pages": len(page_records),
            "pdf": f"{role}/{role}-first-{per_class}-per-class.pdf",
        }
        report = [
            f"# {role.capitalize()}: first {per_class} selected molecules per structural class",
            "",
            f"{len(keys)} classes; {len(images)} molecules. The first entries are determined by frozen within-class pick rank. Singleton classes are shown once, without a fabricated second molecule.",
            "",
            "Blue highlights ene reacting atoms/bonds. Teal highlights diene reacting atoms and bonds; orange highlights its central single bond. All accepted raw paths in the single symmetry-inequivalent site class are highlighted. Multiple raw matches do not mean multiple inequivalent classes.",
            "",
            f"[PDF]({role}-first-{per_class}-per-class.pdf) · [Searchable SVG gallery](gallery.html) · [All structure metadata](../molecule-index.csv)",
            "",
        ]
        for p in page_records:
            report.extend(
                [
                    f"## Page {p['page']}",
                    "",
                    f"![{role.capitalize()} class examples, page {p['page']}]({p['image']})",
                    "",
                ]
            )
        (folder / "atlas.md").write_text("\n".join(report) + "\n")
        cards = []
        for identifier, members in groups[role].items():
            cells = []
            for row in members:
                zinc = html.escape(row["zinc_id"])
                entry = images[row["zinc_id"]]
                cells.append(
                    f'<div class="molecule"><a href="structures/{zinc}.svg"><img src="structures/{zinc}.svg" alt="ZINC ID {zinc}, accepted {role} sites highlighted"></a>'
                    f"<p><b>ZINC ID: {zinc}</b> · pick {row['pick_rank']} · HA {row['heavy_atom_count']}</p>"
                    f"<p>1 inequivalent class; {entry['audit']['equivalent_raw_sites']} raw match(es)</p>"
                    f"<details><summary>SMILES and source</summary><code>{html.escape(row['isomeric_smiles'])}</code>"
                    f"<p>{html.escape(row['source_file'])}:{row['source_line']}</p></details></div>"
                )
            if len(members) == 1:
                cells.append('<div class="empty">Only one selected molecule in this class</div>')
            cards.append(
                f'<article><h2>{html.escape(identifier)}</h2><div class="pair">'
                + "".join(cells)
                + "</div></article>"
            )
        (folder / "gallery.html").write_text(
            """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Selected substrate class atlas</title><style>body{font:15px system-ui;color:#26333e;margin:24px auto;padding:0 20px;max-width:1320px}h1{font-size:26px}h2{font-size:16px;overflow-wrap:anywhere}article{border:1px solid #d8dee5;border-radius:8px;padding:16px;margin:18px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.molecule{min-width:0}.molecule img{width:100%;height:310px;object-fit:contain}.molecule p{margin:6px 0}code{overflow-wrap:anywhere}input{font:inherit;padding:9px;width:420px;max-width:90%}.empty{display:grid;place-items:center;color:#737d86}@media(max-width:700px){.pair{grid-template-columns:1fr}.molecule img{height:270px}}</style>
<header>"""
            + f"<h1>{role.capitalize()}: first {per_class} selected molecules per class</h1><p>{len(keys)} classes · {len(images)} molecules. Source: frozen heavy-atom-capped class-stratified MaxMin sample.</p>"
            + "<p>Blue: ene. Teal: diene core. Orange: central diene single bond. All symmetry-equivalent accepted raw sites are highlighted; source stereo is retained. Graph matches are not reactivity evidence.</p>"
            + f'<p><a href="{role}-first-{per_class}-per-class.pdf">Paged PDF</a> · <a href="atlas.md">Markdown atlas</a> · <a href="../molecule-index.csv">Index</a></p>'
            + '<label>Find class, ZINC ID or SMILES: <input id="filter" type="search"></label></header><main>'
            + "".join(cards)
            + """</main><script>document.getElementById('filter').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('article').forEach(a=>{a.hidden=!a.textContent.toLowerCase().includes(q);});});</script></html>"""
        )
    with (output / "molecule-index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (output / "highlight-audit.json").write_text(json.dumps(site_audit, indent=2) + "\n")
    (output / "text-layout-audit.json").write_text(json.dumps(layouts, indent=2) + "\n")
    report = [
        "# First selected molecules per DA structural class",
        "",
        "Source: the current heavy-atom-capped frozen class-stratified MaxMin selection. Drawings retain source-specified stereo, every class, and the first within-class pick ranks. This is an inspection atlas, not a new sampling or a computed reaction result.",
        "",
        "| Role | Classes | Molecules drawn | Classes with only one molecule | Pages |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for role, r in roles.items():
        report.append(
            f"| {role} | {r['classes']} | {r['molecules']} | {r['singleton_classes']} | {r['pages']} |"
        )
    report += [
        "",
        "[Ene PDF](ene/ene-first-2-per-class.pdf) · [Ene gallery](ene/gallery.html) · [Ene Markdown atlas](ene/atlas.md)",
        "",
        "[Diene PDF](diene/diene-first-2-per-class.pdf) · [Diene gallery](diene/gallery.html) · [Diene Markdown atlas](diene/atlas.md)",
        "",
        "Blue highlights accepted ene reacting atoms/bonds. Teal highlights accepted diene reacting atoms/bonds, with central single bonds in orange. All accepted symmetry-equivalent raw sites in the one admitted class are highlighted. The highlighted count is raw matches, not inequivalent site classes. No sites are inferred from unrelated functional groups, and excluded benzene or D-type paths are not colored.",
        "",
        "[Molecule index with exact ZINC IDs and SMILES](molecule-index.csv). Highlighter atom indices refer to the canonical drawing graph recorded in [highlight audit](highlight-audit.json). Individual native vector SVGs are available from each gallery. Paged SVG/PDF figures contain the raster molecule depiction plus vector page text; use individual SVGs for fully vector chemical drawings.",
        "",
        f"Source selection freeze: `{frozen['freeze_sha256']}`. Rules, source data and selected membership remain unchanged.",
    ]
    (output / "README.md").write_text("\n".join(report) + "\n")
    audit = {
        "status": "succeeded",
        "per_class": per_class,
        "roles": roles,
        "selection_freeze_sha256": frozen["freeze_sha256"],
        "source_bindings": bindings,
        "rdkit_version": rdBase.rdkitVersion,
        "code_sha256": sha256(Path(__file__)),
        "highlight_policy": "All accepted raw matches in the single admitted symmetry-equivalence class",
        "site_indices_graph": "Canonical isomeric SMILES round-trip before drawing preparation",
        "all_class_labels_revalidated": True,
        "all_highlighted_bond_orders_checked": True,
        "stereochemistry_retained": True,
        "selection_changed": False,
    }
    for b in bindings:
        if sha256(Path(b["path"])) != b["sha256"]:
            raise ValueError("Frozen source changed while drawing")
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=2, choices=[2])
    args = parser.parse_args()
    build(args.selection, args.out, args.per_class)


if __name__ == "__main__":
    main()
