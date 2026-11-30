"""Render an auditable distribution figure set and a local molecular gallery."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from rdkit import Chem, rdBase
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from tricycle_reactionopt import screening_rules, substrate_classes
from tricycle_reactionopt.screening_rules import ScreeningRules
from tricycle_reactionopt.substrate_classes import SubstrateClassifier

COLORS = {"ene": "#366A91", "diene": "#C18445"}
DESCRIPTORS = (
    "heavy_atom_count",
    "total_atom_count",
    "heteroatom_count",
    "ring_count",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("A source-data table cannot be empty")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(selection: Path, success_csv: Path) -> tuple[list[dict], dict]:
    binding = json.loads((selection / "selection.json").read_text())
    if binding["status"] != "succeeded":
        raise ValueError("The selection must be complete")
    if sha256(success_csv) != binding["success_sha256"]:
        raise ValueError("The accepted-result list differs from the selection binding")
    successes = {(row["role"], row["isomeric_smiles"]) for row in read_csv(success_csv)}
    records = []
    for role, cap in (("ene", 34), ("diene", 30)):
        source = selection / f"selected-{role}.csv"
        if sha256(source) != binding["roles"][role]["selected_sha256"]:
            raise ValueError("Selected CSV changed after promotion")
        rows = read_csv(source)
        if len(rows) != 1000:
            raise ValueError(f"Expected 1,000 {role} molecules")
        for index, row in enumerate(rows, 1):
            if row["role"] != role:
                raise ValueError("Role label disagrees with selected CSV")
            mol = Chem.MolFromSmiles(row["isomeric_smiles"])
            if mol is None:
                raise ValueError("Selected SMILES failed RDKit parsing")
            heavy = mol.GetNumHeavyAtoms()
            if heavy != int(row["heavy_atom_count"]) or heavy > cap:
                raise ValueError("Heavy-atom count disagrees with selection")
            zinc = row["zinc_id"]
            fixed = row["fixed_substrate_id"]
            if not zinc and not fixed:
                raise ValueError("Selected molecule lacks a source identifier")
            family = row["class_id"].split("_S", 1)[0]
            record = {
                "role": role,
                "zinc_id": zinc,
                "fixed_substrate_id": fixed,
                "display_id": f"ZINC{zinc}" if zinc else f"FIXED:{fixed}",
                "isomeric_smiles": row["isomeric_smiles"],
                "class_id": row["class_id"],
                "core_family": family,
                "selection_mode": row["selection_mode"],
                "heavy_atom_count": heavy,
                "total_atom_count": Chem.AddHs(mol).GetNumAtoms(),
                "heteroatom_count": sum(atom.GetAtomicNum() not in (1, 6) for atom in mol.GetAtoms()),
                "ring_count": mol.GetRingInfo().NumRings(),
                "formal_charge": Chem.GetFormalCharge(mol),
                "complete_qm": int((role, row["isomeric_smiles"]) in successes),
                "image": f"molecules/{role}-{index:04d}.svg",
            }
            records.append(record)
    if len({(r["role"], r["isomeric_smiles"]) for r in records}) != 2000:
        raise ValueError("Selected molecular identities are not unique by role")
    return records, binding


def source_tables(records: list[dict], output: Path) -> dict:
    write_csv(output / "molecules.csv", records)
    hist_rows = []
    for descriptor in DESCRIPTORS:
        counts = {role: Counter(r[descriptor] for r in records if r["role"] == role)
                  for role in COLORS}
        for value in range(min(min(c) for c in counts.values()),
                           max(max(c) for c in counts.values()) + 1):
            for role in COLORS:
                hist_rows.append({"descriptor": descriptor, "role": role,
                                  "value": value, "count": counts[role][value]})
    write_csv(output / "descriptor-counts.csv", hist_rows)
    family_counts = Counter((r["role"], r["core_family"]) for r in records)
    family_rows = [
        {"role": role, "core_family": family, "count": count}
        for (role, family), count in sorted(family_counts.items())
    ]
    write_csv(output / "core-family-counts.csv", family_rows)
    class_counts = Counter((r["role"], r["class_id"]) for r in records)
    class_rows = []
    for role in COLORS:
        ranked = sorted(((class_id, count) for (r, class_id), count in class_counts.items()
                         if r == role), key=lambda pair: (-pair[1], pair[0]))
        cumulative = 0
        for rank, (class_id, count) in enumerate(ranked, 1):
            cumulative += count
            class_rows.append({"role": role, "rank": rank, "class_id": class_id,
                               "core_family": class_id.split("_S", 1)[0],
                               "count": count, "cumulative_count": cumulative})
        if cumulative != 1000:
            raise ValueError("Class counts do not conserve the role budget")
    write_csv(output / "primary-class-counts.csv", class_rows)
    summary = {}
    for role in COLORS:
        subset = [r for r in records if r["role"] == role]
        role_summary = {"selected": len(subset),
                        "occupied_primary_classes": len({r["class_id"] for r in subset}),
                        "occupied_core_families": len({r["core_family"] for r in subset}),
                        "complete_qm": sum(r["complete_qm"] for r in subset)}
        for descriptor in DESCRIPTORS:
            values = [r[descriptor] for r in subset]
            role_summary[descriptor] = {
                "min": min(values), "q1": float(np.percentile(values, 25)),
                "median": statistics.median(values),
                "q3": float(np.percentile(values, 75)), "max": max(values),
            }
        summary[role] = role_summary
    return {"hist": hist_rows, "families": family_rows, "classes": class_rows,
            "summary": summary}


def plot_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 8.0,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def label_panel(ax, label: str) -> None:
    ax.text(-0.06, 1.08, label, transform=ax.transAxes, weight="bold", fontsize=9,
            va="bottom", ha="left")


def grouped_histogram(ax, records: list[dict], descriptor: str, bin_width: int = 1) -> None:
    maximum = max(r[descriptor] for r in records)
    starts = np.arange(0, maximum + 1, bin_width)
    centers = starts + (bin_width - 1) / 2
    for position, role in enumerate(COLORS):
        values = [r[descriptor] for r in records if r["role"] == role]
        counts = [sum(start <= v < start + bin_width for v in values) for start in starts]
        ax.bar(centers + (position - .5) * bin_width * .41, counts,
               width=bin_width * .40, color=COLORS[role], edgecolor="white",
               linewidth=.3, label=f"{role} (n=1,000)")
    ax.set_ylabel("Molecules")
    ax.grid(axis="y", color="#E6E8EA", linewidth=.4)
    ax.set_axisbelow(True)
    ax.set_xlim(-.7, maximum + 1.5)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))


def export(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def figure_descriptors(records: list[dict], output: Path) -> None:
    fig = plt.figure(figsize=(7.2, 4.5))
    grid = fig.add_gridspec(2, 3, height_ratios=(1.15, 1), hspace=.68, wspace=.46,
                           left=.075, right=.97, top=.91, bottom=.12)
    ax = fig.add_subplot(grid[0, :])
    grouped_histogram(ax, records, "heavy_atom_count")
    ax.set_title("Selected substrate size", loc="left", weight="bold", pad=5)
    ax.set_xlabel("Heavy atoms per molecule")
    ax.set_xticks(range(0, 36, 5))
    ax.legend(loc="upper left", bbox_to_anchor=(.47, 1.16), ncol=2, columnspacing=1.1)
    label_panel(ax, "a")
    lower = (
        ("total_atom_count", 2, "Total atoms per molecule", "b"),
        ("heteroatom_count", 1, "Heteroatoms per molecule", "c"),
        ("ring_count", 1, "SSSR rings per molecule", "d"),
    )
    for col, (descriptor, width, title, panel) in enumerate(lower):
        axis = fig.add_subplot(grid[1, col])
        grouped_histogram(axis, records, descriptor, width)
        axis.set_xlabel(title)
        label_panel(axis, panel)
    export(fig, output / "size-and-complexity")


def family_label(family: str) -> str:
    role, rest = family.split("_", 1)
    if role.lower() == "ene":
        atoms, bond = rest.split("_", 1)
        return f"{'–'.join(atoms)} {bond}"
    return "–".join(rest)


def figure_classes(tables: dict, output: Path) -> None:
    fig = plt.figure(figsize=(7.2, 5.1))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.3, 1), hspace=.52, wspace=.48,
                           left=.12, right=.96, top=.92, bottom=.11)
    for column, role in enumerate(COLORS):
        ax = fig.add_subplot(grid[0, column])
        families = sorted((r for r in tables["families"] if r["role"] == role),
                          key=lambda r: (r["count"], r["core_family"]))
        labels = [family_label(r["core_family"]) for r in families]
        counts = [r["count"] for r in families]
        positions = np.arange(len(labels))
        ax.barh(positions, counts, color=COLORS[role], height=.72)
        ax.set_yticks(positions, labels)
        ax.set_xlim(0, max(counts) * 1.19)
        ax.set_xlabel("Molecules")
        ax.set_title(f"{role.capitalize()} reaction-center families", loc="left", weight="bold")
        ax.grid(axis="x", color="#E6E8EA", linewidth=.4)
        ax.set_axisbelow(True)
        for y, count in zip(positions, counts, strict=True):
            ax.text(count + max(counts) * .025, y, str(count), va="center", fontsize=6.5)
        label_panel(ax, "a" if column == 0 else "b")
        lower = fig.add_subplot(grid[1, column])
        classes = [r for r in tables["classes"] if r["role"] == role]
        lower.bar([r["rank"] for r in classes], [r["count"] for r in classes],
                  color=COLORS[role], width=.85, linewidth=0)
        lower.set_xlabel(f"{role.capitalize()} primary class rank (by selected count)")
        lower.set_ylabel("Molecules")
        lower.set_title(f"{len(classes)} occupied primary classes", loc="left")
        lower.set_xlim(.2, len(classes) + .8)
        lower.grid(axis="y", color="#E6E8EA", linewidth=.4)
        lower.set_axisbelow(True)
        lower.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        label_panel(lower, "c" if column == 0 else "d")
    export(fig, output / "structural-classes")


def bound_classifier(selection_binding: dict) -> SubstrateClassifier:
    baseline = Path(selection_binding["request"]["baseline_dir"])
    frozen_path = baseline / "selection.json"
    if sha256(frozen_path) != selection_binding["baseline_sha256"]:
        raise ValueError("Frozen baseline differs from the promoted selection binding")
    frozen = json.loads(frozen_path.read_text())
    if frozen["rdkit_version"] != rdBase.rdkitVersion:
        raise ValueError("RDKit differs from the frozen screening protocol")
    for module in (screening_rules, substrate_classes):
        path = Path(module.__file__)
        if sha256(path) != frozen["code_bindings"][str(path)]:
            raise ValueError("Screening/classification code differs from the selection")
    return SubstrateClassifier(ScreeningRules.from_mapping(frozen["screening_rules"]))


def reacting_bonds(record: dict, classifier: SubstrateClassifier) -> tuple[Chem.Mol, list[int]]:
    mol = Chem.MolFromSmiles(record["isomeric_smiles"])
    if mol is None:
        raise ValueError("Cannot draw a selected molecule")
    sites = classifier.screener.reactive_sites(mol)
    paths = sites.ene if record["role"] == "ene" else sites.diene
    if not paths:
        raise ValueError("Selected structure has no role-specific reacting site")
    bonds = sorted({mol.GetBondBetweenAtoms(a, b).GetIdx()
                    for path in paths for a, b in zip(path[:-1], path[1:], strict=True)})
    return mol, bonds


def draw_molecule(record: dict, path: Path, classifier: SubstrateClassifier) -> None:
    mol, bonds = reacting_bonds(record, classifier)
    drawer = rdMolDraw2D.MolDraw2DSVG(360, 240)
    options = drawer.drawOptions()
    options.addStereoAnnotation = True
    options.bondLineWidth = 1.6
    options.padding = .08
    options.highlightBondWidthMultiplier = 10
    color = (.27, .57, .75) if record["role"] == "ene" else (.84, .55, .24)
    drawer.DrawMolecule(mol, [], bonds,
                        highlightBondColors={index: color for index in bonds})
    drawer.FinishDrawing()
    path.write_text(drawer.GetDrawingText())


def gallery(records: list[dict], output: Path, classifier: SubstrateClassifier) -> None:
    folder = output / "gallery"
    structures = folder / "molecules"
    structures.mkdir(parents=True)
    for index, record in enumerate(records, 1):
        draw_molecule(record, structures / Path(record["image"]).name, classifier)
        if index % 500 == 0:
            print(f"Drawn {index}/2000 molecules", flush=True)
    payload = [{key: r[key] for key in (
        "role", "display_id", "isomeric_smiles", "class_id", "core_family",
        "heavy_atom_count", "total_atom_count", "complete_qm", "image")}
        for r in records]
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Selected substrate gallery</title>
<style>
:root{font-family:Arial,Helvetica,sans-serif;color:#26323a;background:#f5f7f8}
body{margin:0 auto;max-width:1500px;padding:24px}h1{font-size:1.8rem;margin:0 0 6px}
.note{color:#596872;margin:0 0 20px}.toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:white;padding:14px;border:1px solid #dce3e7;border-radius:8px;position:sticky;top:0;z-index:2}
label{display:flex;flex-direction:column;font-size:.75rem;color:#50616c;gap:4px}input,select{font:inherit;padding:7px;border:1px solid #c8d2d8;border-radius:4px;background:white;min-width:110px}
.check{flex-direction:row;align-items:center;font-size:.85rem}.check input{min-width:0}
#count{margin:16px 0;color:#50616c}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:12px}
.card{background:white;border:1px solid #dce3e7;border-radius:8px;overflow:hidden}.ene{border-top:4px solid #366A91}.diene{border-top:4px solid #C18445}
.card img{width:100%;height:195px;object-fit:contain;background:white}.body{padding:10px 12px 14px}.id{font-weight:bold}.meta{font-size:.78rem;color:#50616c;margin-top:5px;overflow-wrap:anywhere}.tag{font-size:.7rem;color:#2d6744}
.pager{display:flex;gap:12px;align-items:center;justify-content:center;padding:22px}button{border:1px solid #bdcbd2;background:white;border-radius:5px;padding:8px 14px;cursor:pointer}
</style></head><body><h1>Selected substrate structures</h1>
<p class="note">Complete 1,000 ene + 1,000 diene selection. Highlighted bonds are role-specific reacting paths under the bound graph rules; highlighting does not establish reaction feasibility. Structures are for inspection; the manuscript figures report distributions only.</p>
<div class="toolbar"><label>Role<select id="role"><option value="">Both</option><option>ene</option><option>diene</option></select></label>
<label>Find ID, SMILES, or class<input id="query" placeholder="ZINC ID / structure / class"></label>
<label>Core family<select id="family"><option value="">All</option></select></label>
<label>Min heavy atoms<input id="min" type="number" min="0" placeholder="Any"></label>
<label>Max heavy atoms<input id="max" type="number" min="0" placeholder="Any"></label>
<label>Sort<select id="sort"><option value="size">Heavy atoms ↑</option><option value="size-desc">Heavy atoms ↓</option><option value="class">Class / ID</option></select></label>
<label class="check"><input id="done" type="checkbox">Accepted Gaussian + ORCA only</label></div>
<div id="count"></div><div id="grid" class="grid"></div><div class="pager"><button id="prev">Previous</button><span id="page"></span><button id="next">Next</button></div>
<script id="rows" type="application/json">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('rows').textContent),size=48;
const $=id=>document.getElementById(id);let page=0,filtered=[];
const families=[...new Set(rows.map(r=>r.core_family))].sort();
for(const family of families){const option=document.createElement('option');option.textContent=family;option.value=family;$('family').append(option)}
function update(reset=true){if(reset)page=0;const role=$('role').value,q=$('query').value.toLowerCase().trim(),family=$('family').value,min=$('min').value,max=$('max').value,done=$('done').checked;
filtered=rows.filter(r=>(!role||r.role===role)&&(!family||r.core_family===family)&&(!min||r.heavy_atom_count>=Number(min))&&(!max||r.heavy_atom_count<=Number(max))&&(!done||r.complete_qm)&&(!q||[r.display_id,r.isomeric_smiles,r.class_id].some(x=>x.toLowerCase().includes(q))));
const sort=$('sort').value;filtered.sort((a,b)=>sort==='class'?a.class_id.localeCompare(b.class_id)||a.display_id.localeCompare(b.display_id):(sort==='size-desc'?b.heavy_atom_count-a.heavy_atom_count:a.heavy_atom_count-b.heavy_atom_count)||a.role.localeCompare(b.role)||a.display_id.localeCompare(b.display_id));
const pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.min(page,pages-1);$('count').textContent=`${filtered.length.toLocaleString()} molecules shown`;$('page').textContent=`Page ${page+1} / ${pages}`;$('prev').disabled=page===0;$('next').disabled=page>=pages-1;
const grid=$('grid');grid.replaceChildren();for(const r of filtered.slice(page*size,(page+1)*size)){const card=document.createElement('article');card.className='card '+r.role;const img=document.createElement('img');img.loading='lazy';img.src=r.image;img.alt=r.isomeric_smiles;card.append(img);const body=document.createElement('div');body.className='body';const id=document.createElement('div');id.className='id';id.textContent=r.display_id;body.append(id);for(const value of [`${r.role} · ${r.heavy_atom_count} heavy atoms · ${r.total_atom_count} total atoms`,r.class_id,r.isomeric_smiles]){const line=document.createElement('div');line.className='meta';line.textContent=value;body.append(line)}if(r.complete_qm){const tag=document.createElement('div');tag.className='tag';tag.textContent='Accepted Gaussian + ORCA';body.append(tag)}card.append(body);grid.append(card)}}
for(const id of ['role','query','family','min','max','sort','done'])$(id).addEventListener('input',()=>update());$('prev').onclick=()=>{page--;update(false)};$('next').onclick=()=>{page++;update(false)};update();
</script></body></html>"""
    (folder / "index.html").write_text(page.replace("__DATA__", data))


def overview(records: list[dict], output: Path, classifier: SubstrateClassifier) -> None:
    chosen = []
    for role in COLORS:
        role_rows = [r for r in records if r["role"] == role]
        families = sorted({r["core_family"] for r in role_rows})
        for family in families:
            group = sorted((r for r in role_rows if r["core_family"] == family),
                           key=lambda r: (r["heavy_atom_count"], r["display_id"]))
            chosen.append(group[len(group) // 2])
        ordered = sorted(role_rows, key=lambda r: (r["heavy_atom_count"], r["display_id"]))
        for index in np.linspace(0, len(ordered) - 1, 12, dtype=int):
            item = ordered[int(index)]
            if item not in chosen:
                chosen.append(item)
    chosen = chosen[:32]
    prepared = [reacting_bonds(r, classifier) for r in chosen]
    mols = [item[0] for item in prepared]
    highlights = [item[1] for item in prepared]
    legends = [f"{r['display_id']} | {r['role']} | {r['heavy_atom_count']} HA" for r in chosen]
    image = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(310, 240),
                                 legends=legends, highlightBondLists=highlights, useSVG=False)
    image.save(output / "structure-overview.png")
    write_csv(output / "structure-overview.csv", chosen)


def markdown_atlas(records: list[dict]) -> list[str]:
    """Place every selected structure in the same Markdown report as its distributions."""
    lines = [
        "## Complete selected-molecule atlas",
        "",
        "All 2,000 selected molecules are organized by role, reacting-center family and",
        "primary class below. Expand a class to inspect its structures. Colored bonds",
        "mark graph-rule reacting paths, not demonstrated Diels–Alder feasibility.",
        "An accepted Gaussian + ORCA result is marked `QM ✓`; absence of this mark",
        "does not mean that optimization failed.",
        "",
    ]
    grouped: dict[str, dict[str, dict[str, list[dict]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    for record in records:
        grouped[record["role"]][record["core_family"]][record["class_id"]].append(record)
    for role in COLORS:
        lines.extend([f"### {role.capitalize()} (n=1,000)", ""])
        for family, classes in sorted(grouped[role].items()):
            family_count = sum(len(members) for members in classes.values())
            lines.extend([f"#### {family_label(family)} — {family_count} molecules", ""])
            for class_id, members in sorted(classes.items()):
                lines.extend(["<details>",
                              f"<summary>{html.escape(class_id)} — {len(members)} molecules</summary>",
                              "", "| Molecule | Molecule | Molecule | Molecule |",
                              "|---|---|---|---|"])
                ordered = sorted(members, key=lambda row: (row["heavy_atom_count"],
                                                           row["display_id"]))
                for start in range(0, len(ordered), 4):
                    cells = []
                    for item in ordered[start:start + 4]:
                        label = item["display_id"]
                        status = " · QM ✓" if item["complete_qm"] else ""
                        cells.append(f"![{label}](gallery/{item['image']})<br>"
                                     f"**{label}** · {item['heavy_atom_count']} heavy atoms{status}")
                    cells.extend([""] * (4 - len(cells)))
                    lines.append("| " + " | ".join(cells) + " |")
                lines.extend(["", "</details>", ""])
    return lines


def build(selection: Path, success_csv: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Report output must be new")
    records, selection_binding = collect(selection, success_csv)
    classifier = bound_classifier(selection_binding)
    output.mkdir(parents=True)
    tables = source_tables(records, output)
    plot_style()
    figure_descriptors(records, output)
    figure_classes(tables, output)
    gallery(records, output, classifier)
    overview(records, output, classifier)
    ene = tables["summary"]["ene"]
    diene = tables["summary"]["diene"]
    lines = [
        "# Selected substrate structures and distributions",
        "",
        "This report describes the selected 1,000 ene and 1,000 diene molecules. The selection",
        "was stratified by primary class, so these plots describe the selected cohort rather",
        "than the prevalence of structures in the screened ZINC inventory.",
        "",
        "## Cohort at a glance",
        "",
        "| Role | Molecules | Heavy atoms, median (IQR) | Heavy-atom range | Primary classes | Reacting-center families | Accepted Gaussian + ORCA |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Ene | 1,000 | {ene['heavy_atom_count']['median']:g} ({ene['heavy_atom_count']['q1']:g}–{ene['heavy_atom_count']['q3']:g}) | {ene['heavy_atom_count']['min']}–{ene['heavy_atom_count']['max']} | {ene['occupied_primary_classes']} | {ene['occupied_core_families']} | {ene['complete_qm']} |",
        f"| Diene | 1,000 | {diene['heavy_atom_count']['median']:g} ({diene['heavy_atom_count']['q1']:g}–{diene['heavy_atom_count']['q3']:g}) | {diene['heavy_atom_count']['min']}–{diene['heavy_atom_count']['max']} | {diene['occupied_primary_classes']} | {diene['occupied_core_families']} | {diene['complete_qm']} |",
        "",
        "## Figure contract",
        "",
        "- Core conclusion: The final selected ene and diene cohorts have distinct size and structural-class compositions, with 1,000 molecules per role.",
        "- Archetype: quantitative grid; Python/Matplotlib only.",
        "- Export: double-column 183 mm figures, editable SVG/PDF, 600 dpi TIFF, and PNG preview.",
        "- Evidence: exact per-molecule descriptors and primary-class counts; no sampling uncertainty or inferential test is claimed.",
        "- Reviewer risk: class quotas deliberately reshape the selected distribution; do not present these counts as source-stock prevalence.",
        "",
        "## Manuscript distribution figures",
        "",
        "![Selected substrate size and complexity distributions](size-and-complexity.png)",
        "",
        "**Figure 1.** Counts of selected molecules by (a) heavy atoms, (b) total atoms",
        "including RDKit-added hydrogens, (c) heteroatoms, and (d) SSSR ring count.",
        "Every panel shows absolute molecule counts; the total-atom panel uses two-atom bins.",
        "Each role contains exactly 1,000 unique selected molecular graphs.",
        "[SVG](size-and-complexity.svg) · [PDF](size-and-complexity.pdf) · [600 dpi TIFF](size-and-complexity.tiff) · [Source counts](descriptor-counts.csv)",
        "",
        "![Selected substrate structural-class distributions](structural-classes.png)",
        "",
        "**Figure 2.** Counts by reaction-center atom/bond family for (a) ene and (b) diene,",
        "and the full primary-class occupancy distributions, ranked within each role, for",
        "(c) ene and (d) diene. The exact class-to-rank mapping is in `primary-class-counts.csv`.",
        "The family is the prefix of the frozen primary class ID before `_S`.",
        "[SVG](structural-classes.svg) · [PDF](structural-classes.pdf) · [600 dpi TIFF](structural-classes.tiff) · [Family counts](core-family-counts.csv) · [Every class](primary-class-counts.csv)",
        "",
        "## Structure overview (internal inspection only)",
        "",
        "![Illustrative selected structures with reacting paths highlighted](structure-overview.png)",
        "",
        "This overview is illustrative; the complete class-organized atlas follows in",
        "this same report. The structure images are for internal inspection and are not",
        "intended as manuscript figures.",
        "",
        "## Source data and audit",
        "",
        "- `molecules.csv`: exact per-molecule identity, class, descriptors and accepted-QM flag.",
        "- `descriptor-counts.csv`: exact integer descriptor counts by role.",
        "- `core-family-counts.csv` and `primary-class-counts.csv`: exact class counts.",
        "- `manifest.json`: source bindings, software versions and output hashes.",
        "- All molecule drawings use the same canonical isomeric SMILES as the CSV.",
        "- Highlighted bonds come from the bound runtime screening rules and include symmetry-equivalent reacting sites.",
        "- The structural path highlight does not establish a favorable Diels–Alder reaction or conformational accessibility.",
        "",
    ]
    lines.extend(markdown_atlas(records))
    (output / "README.md").write_text("\n".join(lines))
    manifest = {
        "schema_version": "selected-substrate-distribution-report-v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "selected_role_counts": {role: tables["summary"][role]["selected"] for role in COLORS},
        "selection_manifest_sha256": sha256(selection / "selection.json"),
        "selected_csv_sha256": {role: sha256(selection / f"selected-{role}.csv")
                                for role in COLORS},
        "success_csv_sha256": sha256(success_csv),
        "selection_code_sha256": selection_binding["code_sha256"],
        "baseline_selection_sha256": selection_binding["baseline_sha256"],
        "report_code_sha256": sha256(Path(__file__)),
        "rdkit_version": rdBase.rdkitVersion,
        "matplotlib_version": matplotlib.__version__,
        "descriptor_methods": {
            "heavy_atom_count": "RDKit Mol.GetNumHeavyAtoms; cross-checked against selected CSV",
            "total_atom_count": "RDKit Chem.AddHs(mol).GetNumAtoms",
            "heteroatom_count": "Count non-H/non-C atoms in parsed molecular graph",
            "ring_count": "RDKit Mol.GetRingInfo().NumRings (SSSR perception)",
            "core_family": "Primary class ID prefix before _S",
        },
        "summary": tables["summary"],
        "outputs": {str(p.relative_to(output)): sha256(p)
                    for p in sorted(output.rglob("*")) if p.is_file()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--success-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.selection, args.success_csv, args.out)


if __name__ == "__main__":
    main()
