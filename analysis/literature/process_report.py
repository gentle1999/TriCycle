"""Build an illustrated, source-bound report of the completed DA stock workflow."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .class_distributions import COLORS
from .class_distributions import render as render_classes


@dataclass(frozen=True)
class ReportRequest:
    source_manifest: str
    screening_dir: str
    full_classification_dir: str
    truncated_classification_dir: str
    selection_dir: str
    validation_dir: str
    projection_dir: str
    atlas_dir: str
    output_dir: str


def screening_stages(screening: dict, full: dict) -> list[dict]:
    """Count authoritative first-outcome prefixes; do not invent split site counts."""
    remaining = screening["records_processed"]
    counts = screening["counts"]["ene"]
    rows = [
        {
            "rule": "Input",
            "condition": "Original source records",
            "remaining_records": remaining,
            "remaining_stereoisomers": None,
            "remaining_connectivities": None,
        }
    ]
    gates = [
        ("R01", "Valid graph", "invalid_smiles"),
        ("R02", "Allowed elements", "disallowed_element"),
        ("R03", "Zero total formal charge", "net_charge"),
        ("R04", "No explicit radicals", "radical"),
        (
            "R05/R06 + R10/R09",
            "Supported site after benzene and D-type site checks",
            "no_reactive_substructure",
        ),
        ("R11a", "At most one independent ene site class", "too_many_ene_sites"),
        ("R11b", "At most one diene site class", "too_many_diene_sites"),
        ("R11c", "At most one total site class", "too_many_total_sites"),
        ("R07", "Terminal saturated C/H/F carbon-layer radius <=2", "long_terminal_alkyl"),
        ("R08", "Specified ZINC stereochemistry", "unspecified_stereo"),
    ]
    for rule, condition, reason in gates:
        removed = counts.get(reason, 0)
        if removed < 0 or removed > remaining:
            raise ValueError("Invalid first-outcome count")
        remaining -= removed
        rows.append(
            {
                "rule": rule,
                "condition": condition,
                "removed_records": removed,
                "remaining_records": remaining,
                "remaining_stereoisomers": None,
                "remaining_connectivities": None,
            }
        )
    accepted = sum(screening["counts"][role]["accepted"] for role in ("ene", "diene"))
    if (
        remaining != accepted
        or counts.get("classified_as_diene", 0) != screening["counts"]["diene"]["accepted"]
    ):
        raise ValueError("First-outcome prefixes do not conserve the accepted union")
    rows.append(
        {
            "rule": "R12",
            "condition": "Exclusive role assignment",
            "removed_records": 0,
            "remaining_records": remaining,
            "remaining_stereoisomers": None,
            "remaining_connectivities": None,
        }
    )
    rows[0]["removed_records"] = 0
    rows.append(
        {
            "rule": "Isomeric pooling",
            "condition": "Deduplicate identical specified isomeric graphs",
            "removed_records": 0,
            "remaining_records": remaining,
            "remaining_stereoisomers": sum(
                full["roles"][r]["classified_stereoisomers"] for r in ("ene", "diene")
            ),
            "remaining_connectivities": None,
        }
    )
    return rows


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def read(path: Path) -> Any:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(request: ReportRequest) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    paths = {key: Path(value).resolve() for key, value in asdict(request).items()}
    output = paths["output_dir"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Report output must be empty")
    screening = tomllib.loads((paths["screening_dir"] / "summary.toml").read_text())
    from tricycle_reactionopt.screening_rules import ScreeningRules

    if screening["rules"] != ScreeningRules().to_dict():
        raise ValueError("The illustrated rulebook requires the current project screening rules")
    manifest = load(paths["source_manifest"])
    full = load(paths["full_classification_dir"] / "classification.json")
    cut = load(paths["truncated_classification_dir"] / "classification.json")
    selected = load(paths["selection_dir"] / "selection.json")
    validation = load(paths["validation_dir"] / "validation.json")
    truncation_audit = load(paths["validation_dir"] / "actual-p95-validation.json")
    projection = load(paths["projection_dir"] / "preparation.json")
    atlas = load(paths["atlas_dir"] / "audit.json")
    if any(s["status"] != "succeeded" for s in (screening, full, cut, selected, atlas)):
        raise ValueError("Every source operation must have succeeded")
    if validation["status"] != "passed" or truncation_audit["status"] != "passed":
        raise ValueError("Independent validation must pass")
    for evidence in (validation, projection, atlas):
        if evidence["selection_freeze_sha256"] != selected["freeze_sha256"]:
            raise ValueError("Mixed selection freezes in report inputs")
    for binding in projection["source_bindings"] + projection["inventory_source_bindings"]:
        if digest(Path(binding["path"])) != binding["sha256"]:
            raise ValueError("Projection source changed")
    for meta, directory in (
        (full, paths["full_classification_dir"]),
        (cut, paths["truncated_classification_dir"]),
    ):
        if (
            digest(directory / "classified-substrates.sqlite")
            != meta["outputs"]["classified-substrates.sqlite"]["sha256"]
        ):
            raise ValueError("Frozen source inventory changed")
    stages = screening_stages(screening, full)
    from tricycle_reactionopt.substrate_sizes import quantile

    size: dict[str, Any] = {"roles": {}}
    for role, raw in cut["full_inventory_heavy_atom_histograms"].items():
        histogram = {int(k): v for k, v in raw.items()}
        size["roles"][role] = {
            "histogram": raw,
            "minimum": min(histogram),
            "maximum": max(histogram),
            "quantiles": {str(q): quantile(histogram, q) for q in (0.5, 0.9, 0.95, 0.99)},
        }
        if cut["post_screening_size_filter"][role + "_max_heavy_atoms"] != quantile(
            histogram, 0.95
        ):
            raise ValueError("Actual current-inventory P95 mismatch")
    if cut["post_screening_size_filter"]["quantile_probability"] != 0.95:
        raise ValueError("Report requires actual P95 mode")
    quotas = read(paths["selection_dir"] / "class-quotas.csv")
    classes = read(paths["truncated_classification_dir"] / "class-counts.csv")
    samples = {
        role: read(paths["selection_dir"] / f"selected-{role}.csv") for role in ("ene", "diene")
    }
    validation["roles"] = {
        role: {
            "selected": len(rows),
            "selected_connectivities": len({r["connectivity_smiles"] for r in rows}),
            "unique_zinc_ids": len({r["zinc_id"] for r in rows}),
            "maximum_heavy_atoms": max(int(r["heavy_atom_count"]) for r in rows),
        }
        for role, rows in samples.items()
    }
    if (
        manifest["total_records"] != int(stages[0]["remaining_records"])
        or len(manifest["files"]) != screening["input_files_processed"]
    ):
        raise ValueError("Source and screening inventories differ")
    if not screening["complete"] or selected["historical_prior_used"]:
        raise ValueError("A complete history-independent collection is required")
    if selected["fingerprint"] != {"radius": 3, "bits": 2048, "includeChirality": True}:
        raise ValueError("Report request differs from the frozen fingerprint protocol")
    if len(classes) != 672 or len({r["class_id"] for r in classes}) != 672:
        raise ValueError("Incomplete primary class catalog")
    if (
        digest(paths["truncated_classification_dir"] / "class-counts.csv")
        != cut["outputs"]["class-counts.csv"]["sha256"]
    ):
        raise ValueError("Class count hash mismatch")
    if (
        digest(paths["selection_dir"] / "class-quotas.csv")
        != selected["outputs"]["class-quotas.csv"]["sha256"]
    ):
        raise ValueError("Quota table hash mismatch")
    for role in ("ene", "diene"):
        target = selected["roles"][role]["selected"]
        cap = cut["post_screening_size_filter"][role + "_max_heavy_atoms"]
        rows = samples[role]
        if (
            digest(paths["selection_dir"] / f"selected-{role}.csv")
            != selected["roles"][role]["selected_sha256"]
        ):
            raise ValueError("Selected file hash mismatch")
        if len(rows) != len({r["isomeric_smiles"] for r in rows}) or len(rows) != target:
            raise ValueError("Selected identities are not exact and unique")
        if any(int(r["heavy_atom_count"]) > cap or not r["zinc_id"] for r in rows):
            raise ValueError("Selected size/provenance validation failed")
        counts = Counter(r["class_id"] for r in rows)
        if any(counts[r["class_id"]] != int(r["quota"]) for r in quotas if r["role"] == role):
            raise ValueError("Sample does not conserve its class quotas")
        if (
            sum(int(r["stereoisomers"]) for r in classes if r["role"] == role)
            != cut["roles"][role]["classified_stereoisomers"]
        ):
            raise ValueError("Class populations differ from truncated inventory")
        if (
            sum(size["roles"][role]["histogram"].values())
            != full["roles"][role]["classified_stereoisomers"]
        ):
            raise ValueError("Heavy-atom denominator mismatch")
    output.mkdir(parents=True, exist_ok=True)
    figures, data, diagrams = (output / name for name in ("figures", "data", "diagrams"))
    for path in (figures, data, diagrams):
        path.mkdir()
    source_files = [
        paths["source_manifest"],
        paths["screening_dir"] / "summary.toml",
        paths["full_classification_dir"] / "classification.json",
        paths["truncated_classification_dir"] / "classification.json",
        paths["truncated_classification_dir"] / "class-counts.csv",
        paths["selection_dir"] / "selection.json",
        paths["selection_dir"] / "class-quotas.csv",
        paths["validation_dir"] / "validation.json",
        paths["validation_dir"] / "actual-p95-validation.json",
        paths["projection_dir"] / "preparation.json",
        paths["projection_dir"] / "embedding-metadata.json",
        paths["projection_dir"] / "figure-audit.json",
        paths["atlas_dir"] / "audit.json",
    ]
    source_files += [paths["selection_dir"] / f"selected-{r}.csv" for r in samples]
    source_files += [
        paths["full_classification_dir"] / "classified-substrates.sqlite",
        paths["truncated_classification_dir"] / "classified-substrates.sqlite",
    ]
    write_csv(data / "screening-stage-counts.csv", stages)
    copies = {
        paths["truncated_classification_dir"]
        / "class-counts.csv": "post-truncation-class-counts.csv",
        paths["selection_dir"] / "class-quotas.csv": "class-quotas.csv",
        paths["validation_dir"]
        / "full-inventory-heavy-atom-distribution.csv": "full-pool-heavy-atom-distribution.csv",
        paths["validation_dir"] / "actual-p95-validation.json": "truncation-validation.json",
    }
    for role in samples:
        copies[paths["selection_dir"] / f"selected-{role}.csv"] = f"selected-{role}.csv"
    for source, name in copies.items():
        shutil.copy2(source, data / name)
    before_classes = {
        r["class_id"]: r for r in read(paths["full_classification_dir"] / "class-counts.csv")
    }
    quota_by_class = {r["class_id"]: r for r in quotas}
    write_csv(
        data / "class-truncation-and-sampling.csv",
        [
            {
                **r,
                "before_size_filter": before_classes[r["class_id"]]["stereoisomers"],
                "selected": quota_by_class[r["class_id"]]["quota"],
            }
            for r in classes
        ],
    )
    # Historical input is read only after the completed selection freeze is verified.
    history_file = next(
        Path(b["path"])
        for b in projection["source_bindings"]
        if Path(b["path"]).name == "historical-connectivity-substrates.csv"
    )
    historical = read(history_file)
    coverage_rows: list[dict[str, Any]] = []
    validation["historical_connectivity_coverage"] = {}
    for role in samples:
        keys = {r["connectivity_smiles"] for r in historical if r["role"] == role}
        selected_keys = {r["connectivity_smiles"] for r in samples[role]}
        available = {}
        for label, directory in [
            ("before", paths["full_classification_dir"]),
            ("after", paths["truncated_classification_dir"]),
        ]:
            with sqlite3.connect(
                (directory / "classified-substrates.sqlite").as_uri() + "?mode=ro&immutable=1",
                uri=True,
            ) as conn:
                available[label] = {
                    k
                    for k in keys
                    if conn.execute(
                        "SELECT 1 FROM molecules WHERE role=? AND connectivity_smiles=? LIMIT 1",
                        (role, k),
                    ).fetchone()
                }
        if (
            len(available["after"])
            != projection["molecule_connectivity_coverage"][role]["available_in_screened_stock"]
        ):
            raise ValueError("Historical inventory coverage mismatch")
        validation["historical_connectivity_coverage"][role] = {
            "reference_connectivities": len(keys),
            "stock_before": len(available["before"]),
            "stock_after": len(available["after"]),
            "lost_by_size_filter": len(available["before"] - available["after"]),
            "selected": len(keys & selected_keys),
        }
        coverage_rows.extend(
            {
                "role": role,
                "connectivity_smiles": k,
                "stock_before": k in available["before"],
                "stock_after": k in available["after"],
                "selected": k in selected_keys,
            }
            for k in sorted(keys)
        )
    write_csv(data / "historical-stock-connectivity-coverage.csv", coverage_rows)
    (data / "selection-validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    source_files += [history_file, *copies.keys()]
    source_files += [
        paths["projection_dir"] / f"joint-ecfp6-projections.{ext}" for ext in ("png", "svg", "pdf")
    ]
    source_files += [
        paths["atlas_dir"] / role / f"{role}-first-2-per-class.pdf" for role in samples
    ]
    bindings = [
        {"path": str(p), "sha256": digest(p), "bytes": p.stat().st_size}
        for p in dict.fromkeys(source_files)
    ]
    for name in (
        "joint-ecfp6-projections.png",
        "joint-ecfp6-projections.svg",
        "joint-ecfp6-projections.pdf",
    ):
        shutil.copy2(paths["projection_dir"] / name, figures / name)
    for role in samples:
        shutil.copy2(
            paths["atlas_dir"] / role / f"{role}-first-2-per-class.pdf",
            figures / f"{role}-first-2-per-class.pdf",
        )
    for name in (
        "preparation.json",
        "embedding-metadata.json",
        "figure-audit.json",
        "cartesian-space.json",
    ):
        source = paths["projection_dir"] / name
        if source.exists():
            shutil.copy2(source, data / f"projection-{name}")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
        }
    )
    orange, ink, gray = "#BC651E", "#233344", "#858D96"
    figure_records, layout_records = [], []
    pdf = PdfPages(figures / "process-figures.pdf")

    def save(fig: Any, name: Any, caption: Any, alt: Any) -> Any:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        inactive: set[int] = set()
        for axis in fig.axes:
            for direction, limits in [
                (axis.xaxis, sorted(axis.get_xlim())),
                (axis.yaxis, sorted(axis.get_ylim())),
            ]:
                for tick in direction.get_major_ticks():
                    if not limits[0] <= tick.get_loc() <= limits[1]:
                        inactive.update((id(tick.label1), id(tick.label2)))
        clipped = []
        for artist in fig.findobj(matplotlib.text.Text):
            if artist.get_visible() and artist.get_text() and id(artist) not in inactive:
                box = artist.get_window_extent(renderer)
                if (
                    box.width
                    and box.height
                    and (
                        box.x0 < -1
                        or box.y0 < -1
                        or box.x1 > fig.bbox.x1 + 1
                        or box.y1 > fig.bbox.y1 + 1
                    )
                ):
                    clipped.append(artist.get_text())
        layout_records.append(
            {"figure": name, "clipped_text": clipped, "inches": list(fig.get_size_inches())}
        )
        if clipped:
            raise ValueError(f"Text outside figure bounds in {name}: {clipped}")
        for ext in ("png", "svg", "pdf"):
            fig.savefig(figures / f"{name}.{ext}", dpi=220)
        pdf.savefig(fig)
        figure_records.append({"id": name, "caption": caption, "alt_text": alt})
        plt.close(fig)

    def canvas(title: Any, subtitle: Any="", size_inches: Any=(14, 8)) -> Any:
        fig, ax = plt.subplots(figsize=size_inches)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        fig.subplots_adjust(left=0.025, right=0.975, bottom=0.05, top=0.88)
        fig.suptitle(title, fontsize=18, y=0.98, color=ink)
        if subtitle:
            fig.text(0.5, 0.925, subtitle, ha="center", fontsize=10, color=gray)
        return fig, ax

    def box(ax: Any, x: Any, y: Any, width: Any, height: Any, title: Any, detail: Any="", color: Any=ink) -> Any:
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0.006,rounding_size=0.012",
                linewidth=1.3,
                facecolor=color + "0C",
                edgecolor=color,
            )
        )
        ax.text(
            x,
            y + (0.022 if detail else 0),
            title,
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color=color,
        )
        if detail:
            ax.text(x, y - 0.035, detail, ha="center", va="center", fontsize=9, color=ink)

    def arrow(ax: Any, a: Any, b: Any, label: Any="") -> Any:
        ax.add_patch(
            FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=gray, linewidth=1.3)
        )
        if label:
            ax.text(
                (a[0] + b[0]) / 2,
                (a[1] + b[1]) / 2 + 0.025,
                label,
                ha="center",
                fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )

    fig, ax = canvas(
        "From stock molecules to a size-bounded DA substrate collection",
        "Counts refer to source rows at intake, then distinct specified stereoisomers after identity pooling.",
    )
    pipeline = [
        (
            0.15,
            0.84,
            "NAS snapshot",
            f"{len(manifest['files']):,} files · {manifest['total_records']:,} rows",
        ),
        (
            0.50,
            0.84,
            "Strict chemical admission",
            f"{sum(screening['counts'][r]['accepted'] for r in samples):,} accepted source rows",
        ),
        (
            0.85,
            0.84,
            "Stereo-preserving pooling",
            f"{sum(full['roles'][r]['classified_stereoisomers'] for r in samples):,} molecular identities",
        ),
        (
            0.85,
            0.52,
            "Role-specific P95 size gate",
            f"ene ≤{cut['post_screening_size_filter']['ene_max_heavy_atoms']} · diene ≤{cut['post_screening_size_filter']['diene_max_heavy_atoms']} heavy atoms",
        ),
        (0.50, 0.52, "Recount structural classes", " + ".join(f"{cut['roles'][r]['nonempty_primary_classes']} {r}" for r in samples)),
        (0.15, 0.52, "Class quotas", f"Base {selected['request']['minimum_per_class']} + capped square-root weights"),
        (0.15, 0.20, "Class-local MaxMin", "Chiral ECFP6 · Tanimoto distance"),
        (0.50, 0.20, "Validate and freeze", " + ".join(f"{selected['roles'][r]['selected']:,} {r}" for r in samples)),
        (0.85, 0.20, "Historical comparison", "Connectivity overlap + chiral joint maps"),
    ]
    for layout_x, layout_y, t, d in pipeline:
        box(ax, layout_x, layout_y, 0.285, 0.17, t, d)
    for a, b in [
        ((0.295, 0.84), (0.35, 0.84)),
        ((0.645, 0.84), (0.70, 0.84)),
        ((0.85, 0.75), (0.85, 0.61)),
        ((0.70, 0.52), (0.645, 0.52)),
        ((0.35, 0.52), (0.295, 0.52)),
        ((0.15, 0.43), (0.15, 0.29)),
        ((0.295, 0.20), (0.35, 0.20)),
        ((0.645, 0.20), (0.70, 0.20)),
    ]:
        arrow(ax, a, b)
    save(
        fig,
        "01-overall-workflow",
        "Data-flow schematic of the current workflow. Box areas do not encode counts. Verified per-molecule structural labels are reused after the size gate because retained molecular graphs are unchanged; class populations and quotas are recomputed. Historical evaluation has no feedback arrow into selection.",
        "Nine boxes connect NAS intake, chemical filtering, stereo identity pooling, P95 truncation, classification, quotas, MaxMin, freezing and historical evaluation.",
    )

    fig, ax = canvas(
        "Chemical admission: site rules precede population sampling",
        "One inequivalent site class in the whole molecule; multiple symmetry-equivalent raw matches are allowed.",
        (14, 10),
    )
    steps = [
        ("R01–R04", "Parse/sanitize; allowed elements; net charge 0; no radicals"),
        ("R05/R06", "Find neutral C/N double bonds, C≡C, and C/N double–single–double paths"),
        ("R10 + R09", "Remove benzene-borrowing sites and D-type diene paths (011 / 110)"),
        ("Independent ene set", "Subtract all double bonds belonging to any accepted diene path"),
        (
            "R11a / R11b / R11c",
            "Merge reverse/symmetry-equivalent sites; require total class count = 1",
        ),
        ("R07 + R08", "Terminal C/H/F carbon-layer radius ≤2; deterministic specified ZINC stereo"),
        ("R12", "Assign (ene,diene) = (1,0) or (0,1); exclusive role collections"),
    ]
    for i, (title, detail) in enumerate(steps):
        layout_y = 0.92 - i * 0.14
        box(ax, 0.43, layout_y, 0.78, 0.10, title, detail)
        if i < len(steps) - 1:
            arrow(ax, (0.43, layout_y - 0.055), (0.43, layout_y - 0.085))
    ax.text(
        0.915,
        0.51,
        "Failed gate:\nreject molecule\n\nSite exclusion:\nanother site\ncan remain",
        ha="center",
        va="center",
        fontsize=9,
        color=orange,
    )
    save(
        fig,
        "02-screening-logic",
        "Logical admission sequence used by the current screener. Site removal is distinguished from whole-molecule rejection. Diene constituent double bonds do not inflate independent ene counts. No heavy-atom cap is embedded in the chemical screen; the later population-size gate is separate.",
        "Seven ordered rule boxes explain graph checks, supported sites, excluded site topologies, independent ene counting, symmetry caps, alkyl/stereo checks and exclusive role assignment.",
    )

    fig, ax = plt.subplots(figsize=(14, 8.2))
    fig.subplots_adjust(left=0.42, right=0.89, top=0.88, bottom=0.12)
    labels = [r["rule"] + " · " + r["condition"] for r in stages[:-1]]
    values = [int(r["remaining_records"]) for r in stages[:-1]]
    ax.barh(
        range(len(values)),
        np.array(values) / 1e6,
        color=["#C3CBD1"] + ["#52718C"] * (len(values) - 2) + [COLORS["diene"]],
    )
    ax.set_yticks(range(len(values)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 14.1)
    ax.set_xlabel("Remaining source records (millions); cumulative ene/diene union")
    for i, n in enumerate(values):
        ax.text(n / 1e6 + 0.10, i, f"{n:,}", va="center", fontsize=9)
    ax.xaxis.grid(True, alpha=0.15)
    ax.set_axisbelow(True)
    fig.suptitle("Cumulative counts from the completed native screening log", y=0.97, fontsize=17)
    fig.text(
        0.28,
        0.035,
        "Source rows throughout. Site gates are combined as logged; identity pooling is tabulated separately.",
        fontsize=10,
    )
    save(
        fig,
        "03-screening-stage-counts",
        "Cumulative surviving source rows, not independent failure frequencies. Counts follow native first outcomes. The combined site gate includes raw matching, benzene exclusion and D-type checks; separate sub-gate counts are not inferred. Identity pooling is reported separately.",
        f"Cumulative native gate prefixes start at {manifest['total_records']:,} source rows and retain {sum(screening['counts'][r]['accepted'] for r in samples):,} accepted source rows.",
    )

    def molecule_grid(name: Any, molecules: Any, legends: Any, atom_lists: Any, bond_lists: Any, colors: Any=None) -> Any:
        for mol in molecules:
            rdDepictor.Compute2DCoords(mol)
        for ext in ("svg", "png"):
            drawer = (
                rdMolDraw2D.MolDraw2DSVG(1800, 960, 600, 480, True)
                if ext == "svg"
                else rdMolDraw2D.MolDraw2DCairo(1800, 960, 600, 480)
            )
            opts: Any = drawer.drawOptions()
            opts.legendFontSize = 19
            opts.legendFraction = 0.22
            opts.annotationFontScale = 0.85
            drawer.DrawMolecules(
                molecules,
                highlightAtoms=atom_lists,
                highlightBonds=bond_lists,
                highlightAtomColors=colors,
                legends=legends,
            )
            drawer.FinishDrawing()
            drawing: Any = drawer.GetDrawingText()
            if ext == "svg":
                (figures / f"{name}.svg").write_text(drawing)
            else:
                (figures / f"{name}.png").write_bytes(drawing)
        fig, ax = plt.subplots(figsize=(15, 8))
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        ax.imshow(plt.imread(figures / f"{name}.png"))
        ax.axis("off")
        fig.savefig(figures / f"{name}.pdf")
        pdf.savefig(fig)
        plt.close(fig)

    fragments = [
        "OC(C)C",
        "OC(C)(C)C",
        "OCCC",
        "OC(F)(F)C(F)(F)F",
        "OC(C(F)(F)F)(C(F)(F)F)C(F)(F)F",
        "OC(F)(F)C(F)(F)C(F)(F)F",
    ]
    fragment_names = [
        "Isopropyl",
        "tert-Butyl",
        "n-Propyl",
        "Perfluoroethyl",
        "Perfluoro-tert-butyl",
        "n-Perfluoropropyl",
    ]
    mols = []
    legends = []
    atoms = []
    colors = []
    for smiles, name in zip(fragments, fragment_names, strict=True):
        mol = Chem.MolFromSmiles(smiles)
        layers = [
            len(Chem.GetShortestPath(mol, 0, i)) - 1 if i else 0 for i in range(mol.GetNumAtoms())
        ]
        for atom, layer in zip(mol.GetAtoms(), layers, strict=True):
            if atom.GetAtomicNum() == 6 or atom.GetIdx() == 0:
                atom.SetProp("atomNote", str(layer))
        radius = max(layers[a.GetIdx()] for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
        mols.append(mol)
        legends.append(
            f"{name}: radius {radius} -> {'PASS' if radius <= 2 else 'FAIL'}\nCarbon layers from attachment O (0)"
        )
        atoms.append([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6])
        colors.append(
            {i: ((0.65, 0.84, 0.82) if layers[i] <= 2 else (0.96, 0.70, 0.45)) for i in atoms[-1]}
        )
    molecule_grid("04-terminal-alkyl-radius", mols, legends, atoms, [[] for _ in mols], colors)
    figure_records.append(
        {
            "id": "04-terminal-alkyl-radius",
            "caption": "Illustrative detachable saturated C/H/F branches attached through O (layer zero). Branch carbons begin at layer one. Partial or complete fluorination does not terminate the carbon skeleton. F is a decoration and adds no carbon layer. Branched radius-two tails pass; linear propyl and perfluoropropyl reach three. These fragments illustrate R07 only, not complete DA eligibility.",
            "alt_text": "Six molecular branch drawings label carbon layers and show four passing radius-two examples and two failing radius-three examples.",
        }
    )

    selected_size_rows = []
    for role in samples:
        for stage, histogram in [
            ("full_pool", {int(k): v for k, v in size["roles"][role]["histogram"].items()}),
            ("current_sample", Counter(int(r["heavy_atom_count"]) for r in samples[role])),
        ]:
            for n, count in sorted(histogram.items()):
                selected_size_rows.append(
                    {
                        "role": role,
                        "sample": stage,
                        "heavy_atom_count": n,
                        "count": count,
                        "percent": 100 * count / sum(histogram.values()),
                    }
                )
    write_csv(data / "selected-heavy-atom-comparison.csv", selected_size_rows)
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.10, top=0.86, wspace=0.29, hspace=0.48)
    for i, role in enumerate(samples):
        cap = cut["post_screening_size_filter"][role + "_max_heavy_atoms"]
        d = size["roles"][role]
        x = np.array(sorted(map(int, d["histogram"])))
        y = np.array([d["histogram"][str(n)] for n in x])
        total = y.sum()
        a, b, c = axes[i]
        a.bar(
            x, 100 * y / total, color=[COLORS[role] if n <= cap else orange for n in x], width=0.9
        )
        a.axvline(cap + 0.5, color=orange, linestyle="--", linewidth=1.5)
        a.set(xlim=(0, 80), xlabel="Heavy atoms per molecule", ylabel="Full eligible role pool (%)")
        a.set_title(
            f"{chr(97 + i * 3)}  {role.capitalize()}: full-pool distribution",
            loc="left",
            fontsize=12,
            weight="bold",
        )
        a.text(
            0.96,
            0.91,
            f"N = {total:,}\nP95 = {cap}\nTail above cap removed",
            transform=a.transAxes,
            ha="right",
            va="top",
            fontsize=9,
        )
        cumulative = 100 * np.cumsum(y) / total
        b.step(x, cumulative, where="post", color=COLORS[role], linewidth=2)
        b.axhline(95, color=gray, linestyle=":", linewidth=1.2)
        b.axvline(cap, color=orange, linestyle="--", linewidth=1.3)
        retained = cut["roles"][role]["retained_percent"]
        b.plot(cap, retained, "o", color=orange)
        b.set(
            xlim=(0, 80),
            ylim=(0, 103),
            xlabel="Heavy-atom threshold (inclusive)",
            ylabel="Cumulative retained molecules (%)",
        )
        b.set_title(
            f"{chr(98 + i * 3)}  Inverse CDF + boundary ties",
            loc="left",
            fontsize=12,
            weight="bold",
        )
        b.text(
            0.98,
            0.53,
            f"Keep ≤{cap}\nActual retained: {retained:.4f}%",
            transform=b.transAxes,
            ha="right",
            fontsize=10,
            color=orange,
        )
        for label, color, style in [
            ("full_pool", gray, ":"),
            ("current_sample", COLORS[role], "-"),
        ]:
            points = [r for r in selected_size_rows if r["role"] == role and r["sample"] == label]
            ys = {r["heavy_atom_count"]: r["percent"] for r in points}
            c.step(
                range(81),
                [ys.get(n, 0) for n in range(81)],
                where="mid",
                color=color,
                linestyle=style,
                linewidth=1.6,
                label="Full admitted pool" if label == "full_pool" else "Current sample",
            )
        c.axvline(cap + 0.5, color=orange, linestyle="--", linewidth=1.3)
        c.set(
            xlim=(0, 80),
            xlabel="Heavy atoms per molecule",
            ylabel="Role population (%)",
        )
        c.set_title(
            f"{chr(99 + i * 3)}  Full pool / selected sizes",
            loc="left",
            fontsize=12,
            weight="bold",
        )
        c.legend(frameon=False, fontsize=9)
    fig.suptitle(
        "Role-specific P95 truncation removes the heavy-atom tail before sampling",
        fontsize=18,
        y=0.975,
    )
    fig.text(
        0.065,
        0.025,
        "Histograms count distinct specified stereoisomers. The threshold uses the full eligible pool; integer-boundary ties are all retained.",
        fontsize=10,
    )
    save(
        fig,
        "05-heavy-atom-tail-truncation",
        "Each row shows the full admitted role histogram, its empirical CDF and the full-pool/current-sample size distributions. P95 is the smallest integer reaching 95% cumulative mass. The displayed caps and retained fractions are recomputed from the complete current role histograms. Orange marks the removed tail/cutoff. These are descriptive complete-snapshot counts without confidence intervals.",
        "Six panels show heavy-atom distributions, the 95th-percentile cutoff, and disappearance of larger molecules from the newly selected samples.",
    )

    fig, ax = canvas(
        "A primary class combines three structural descriptors",
        "Class labels describe the admitted reaction site; they do not identify a whole molecular scaffold.",
        (14, 7.5),
    )
    box(
        ax,
        0.50,
        0.88,
        0.67,
        0.14,
        "Start from the single accepted site class",
        "Choose a canonical direction; reverse atom types and counts together",
    )
    for layout_x, title, detail, color in [
        (
            0.17,
            "Reaction-center type",
            "Ene: C=C / C=N / N=N / C≡C\nDiene: ordered A=B–C=D, A–D ∈ C/N",
            COLORS["ene"],
        ),
        (
            0.50,
            "External-neighbor vector",
            "S counts non-H neighbors outside the core\nRing continuations count; H and core atoms do not",
            ink,
        ),
        (
            0.83,
            "Ring topology",
            "Ene: acyclic / endo / exo / inter-ring\nDiene: 000 / 001 / 010 / 101 / 111",
            COLORS["diene"],
        ),
    ]:
        box(ax, layout_x, 0.56, 0.29, 0.24, title, detail, color)
        arrow(ax, (0.5, 0.80), (layout_x, 0.69))
        arrow(ax, (layout_x, 0.43), (0.5, 0.28))
    box(
        ax,
        0.50,
        0.19,
        0.80,
        0.16,
        "Combine into one primary ID",
        "ENE_CN_double_S21_endocyclic  or  DIENE_CNNC_S2002_111",
    )
    save(
        fig,
        "06-classification-logic",
        "Primary classes combine reacting core type, external-heavy-neighbor vector and reaction-site ring topology. The complete class catalog and occupied-class totals are read from the bound classification tables.",
        "A single accepted site branches into reaction-center type, external-neighbor counts and ring topology, which combine into one class ID.",
    )
    examples = [
        ("C=C", "Ethene", "ENE_CC_double_S00_acyclic", "ene"),
        ("C1=CCCCC1", "Cyclohexene", "ENE_CC_double_S11_endocyclic", "ene"),
        ("C=C1CCCCC1", "Methylenecyclohexane", "ENE_CC_double_S02_exocyclic", "ene"),
        ("C=CC=C", "Butadiene", "DIENE_CCCC_S0000_000", "diene"),
        ("C1=CC=CC1", "Cyclopentadiene", "DIENE_CCCC_S1001_111", "diene"),
        ("C1=CC=CO1", "Furan: C-only diene path", "DIENE_CCCC_S1001_111", "diene"),
    ]
    mols = []
    legends = []
    atoms = []
    bonds = []
    example_rows = []
    for smiles, name, identifier, role in examples:
        mol = Chem.MolFromSmiles(smiles)
        match = Chem.Mol(mol)
        Chem.Kekulize(match)
        query = Chem.MolFromSmarts("[#6]=[#6]" if role == "ene" else "[#6]=[#6]-[#6]=[#6]")
        core = match.GetSubstructMatch(query)
        if not core:
            raise ValueError("Illustrative structure has no stated site")
        substitution_values = tuple(
            sum(
                n.GetAtomicNum() != 1 and n.GetIdx() not in core
                for n in mol.GetAtomWithIdx(i).GetNeighbors()
            )
            for i in core
        )
        mask = "".join(
            "1" if mol.GetBondBetweenAtoms(a, b).IsInRing() else "0"
            for a, b in zip(core[:-1], core[1:], strict=True)
        )
        expected_s = identifier.split("_S")[1].split("_")[0]
        if "".join(map(str, min(substitution_values, substitution_values[::-1]))) != expected_s:
            raise ValueError("Illustrative S vector does not match its label")
        mols.append(mol)
        atoms.append(list(core))
        bonds.append(
            [
                mol.GetBondBetweenAtoms(a, b).GetIdx()
                for a, b in zip(core[:-1], core[1:], strict=True)
            ]
        )
        legends.append(f"{name}\n{identifier}")
        example_rows.append(
            {
                "name": name,
                "smiles": smiles,
                "role": role,
                "class_id": identifier,
                "core_atoms": json.dumps(core),
                "external_counts": json.dumps(substitution_values),
                "oriented_ring_mask": mask,
                "illustrative": True,
            }
        )
    molecule_grid("07-classification-structural-examples", mols, legends, atoms, bonds)
    write_csv(data / "illustrative-classification-examples.csv", example_rows)
    figure_records.append(
        {
            "id": "07-classification-structural-examples",
            "caption": "Illustrative structures with highlighted reacting cores, not selected ZINC records. An unsubstituted cyclohexene has S11 because ring continuations count; an unsubstituted cyclic diene has S1001. Furan uses four reacting carbon atoms, with O outside the core. Structures sharing a primary class need not share ring size or composition.",
            "alt_text": "Six molecule drawings illustrate ene and diene class IDs, including ring and non-ring sites and their external-neighbor counts.",
        }
    )

    class_output = output / "class-distributions"
    render_classes(paths["truncated_classification_dir"], class_output)
    nested = class_output / "distribution-report.md"
    nested.write_text(
        nested.read_text().replace(
            str(paths["truncated_classification_dir"] / "structural-classification-report.md"),
            "../class-naming-guide.md",
        )
    )

    fig, ax = canvas(
        "Class quotas and within-class MaxMin solve different coverage problems",
        "All quantities and weights use the post-truncation role pool. No historical anchors enter either stage.",
        (14, 9),
    )
    left = [
        ("Class inventory Nᵢ", "Count distinct admitted stereoisomers after the size gate"),
        (f"Base seats bᵢ = min({selected['request']['minimum_per_class']},Nᵢ)", " · ".join(f"{role}: {sum(int(r['base_quota']) for r in quotas if r['role'] == role)} base seats" for role in samples)),
        (
            "Residual weights wᵢ = √(Nᵢ − bᵢ)",
            "Cap at available inventory; redistribute saturated excess",
        ),
        ("Integer quota qᵢ", "Largest remainders; class ID breaks exact ties"),
    ]
    right = [
        (
            "Sort every class by isomeric SMILES",
            "Encode every candidate: radius 3, 2048 bits, chirality on",
        ),
        ("Derive an independent class seed", "SHA256(global seed : role : class ID), 31-bit value"),
        (
            "Pick with MaxMin / Tanimoto distance",
            "Next pick maximizes distance to its nearest prior pick",
        ),
        (
            "Stop at qᵢ; validate and freeze",
            "If qᵢ = Nᵢ, retain all members; no fingerprint deduplication",
        ),
    ]
    for layout_x, steps, color in [(0.25, left, COLORS["ene"]), (0.75, right, COLORS["diene"])]:
        for i, (title, detail) in enumerate(steps):
            layout_y = 0.87 - i * 0.22
            box(ax, layout_x, layout_y, 0.44, 0.15, title, detail, color)
            if i < 3:
                arrow(ax, (layout_x, layout_y - 0.08), (layout_x, layout_y - 0.13))
    arrow(ax, (0.475, 0.21), (0.525, 0.21))
    save(
        fig,
        "08-quota-and-maxmin-logic",
        "The left rail allocates finite role budgets across structural categories; the right rail selects diverse actual molecules inside each category. The bound request supplies the global seed and worker count; class seeds are independent hashes and each worker uses one fingerprint thread. This is not centroid clustering and does not guarantee a globally optimal diverse subset.",
        "Two four-step rails explain minimum-plus-square-root quota allocation and deterministic class-local MaxMin selection.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.82, wspace=0.27)
    balance_rows: list[dict[str, Any]] = []
    for panel, role in enumerate(samples):
        rows = [r for r in quotas if r["role"] == role and int(r["quota"])]
        x = np.array([float(r["inventory_percent"]) for r in rows])
        y = np.array([float(r["sample_percent"]) for r in rows])
        lower = min(x.min(), y.min()) * 0.65
        upper = max(x.max(), y.max()) * 1.4
        ax = axes[panel]
        ax.scatter(x, y, s=24, color=COLORS[role], alpha=0.8)
        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            color=gray,
            linewidth=1,
            label="Same share as stock",
        )
        ax.set(
            xscale="log",
            yscale="log",
            xlim=(lower, upper),
            ylim=(lower, upper),
            xlabel="Post-truncation inventory share (%) · log",
            ylabel="Selected sample share (%) · log",
        )
        ax.set_title(
            f"{chr(97 + panel)}  {role.capitalize()}: {len(rows)} occupied classes",
            loc="left",
            weight="bold",
            fontsize=12,
        )
        ax.grid(True, alpha=0.12)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        balance_rows.extend(
            {
                "role": role,
                "class_id": r["class_id"],
                "inventory_percent": r["inventory_percent"],
                "sample_percent": r["sample_percent"],
            }
            for r in rows
        )
    fig.suptitle(
        "Rare structural classes receive more sampling weight than their stock frequency",
        fontsize=17,
        y=0.965,
    )
    fig.text(
        0.09,
        0.045,
        "One point per nonempty class. Points above the dashed line gain share; this is deliberate stratification, not proportional stock sampling.",
        fontsize=9,
    )
    write_csv(data / "class-balance-plotted-data.csv", balance_rows)
    save(
        fig,
        "09-class-share-rebalancing",
        "Each point represents one occupied primary class, comparing its post-truncation stock percentage with its selected percentage. Both axes are explicitly logarithmic. The diagonal denotes proportional sampling; points above it receive increased relative weight. Fixed minimums and square-root residual weights preserve all occupied categories.",
        "Two logarithmic scatter plots show how quotas boost rare ene and diene classes relative to their source frequency.",
    )
    pdf.close()
    (output / "figure-captions-and-alt-text.md").write_text(
        "# Figure captions and alternative text\n\n"
        + "\n\n".join(
            f"## {r['id']}\n\n{r['caption']}\n\nAlt text: {r['alt_text']}" for r in figure_records
        )
        + "\n"
    )
    (output / "text-layout-audit.json").write_text(json.dumps(layout_records, indent=2) + "\n")
    (output / "source-bindings.json").write_text(json.dumps(bindings, indent=2) + "\n")
    specification = {
        "DATA_STATUS": "PROVIDED",
        "STYLE_STATUS": "ESTIMATED",
        "REPRODUCIBILITY_STATUS": "CODED",
        "EXPORT_STATUS": "READY",
        "INTEGRITY_STATUS": "PASS",
        "message": "Explain and document the executed DA stock-to-substrate workflow",
        "data_unit": "Source rows only for the screening bars; distinct specified stereoisomers for role distributions and sampling",
        "illustrative_panels": [
            "04-terminal-alkyl-radius",
            "07-classification-structural-examples",
        ],
        "uncertainty": "Not applicable: descriptive census of fixed snapshots; no inferential sampling model",
        "semantic_colors": COLORS,
        "truncation_color": orange,
        "versions": {"matplotlib": matplotlib.__version__, "rdkit": rdBase.rdkitVersion},
        "report_code_sha256": digest(Path(__file__)),
        "source_bindings": "source-bindings.json",
        "figures": figure_records,
    }
    (output / "figure-specification.json").write_text(json.dumps(specification, indent=2) + "\n")
    diagrams_text = {
        "overall-workflow": 'flowchart TD\n A["Bound stock snapshot"] --> B["Strict chemical screening"]\n B --> C["Canonical isomeric identity pooling"]\n C --> D["Role-specific empirical P95; retain boundary ties"]\n D --> E["Recount structural classes"]\n E --> F["Configured base seats and square-root quotas"]\n F --> G["Class-local chiral ECFP6 MaxMin"]\n G --> H["Revalidate selected role tables and freeze"]\n H --> I["Retrospective historical comparison"]\n',
        "site-screening": 'flowchart TD\n A["Valid graph / elements / neutral / no radicals"] --> B["Raw supported ene and diene sites"]\n B --> C["Exclude benzene-borrowing and D-type sites"]\n C --> D["Remove accepted-diene double bonds from ene set"]\n D --> E["Merge full-molecule symmetry-equivalent paths"]\n E --> F{"Exactly one total site class?"}\n F -->|No| X["Reject molecule"]\n F -->|Yes| G["C/H/F carbon-layer radius <=2 and specified ZINC stereo"]\n G --> H["Exclusive ene or diene assignment"]\n',
        "classification": 'flowchart LR\n A["Single admitted site class"] --> B["Ordered reacting atom types"]\n A --> C["External-heavy-neighbor count vector"]\n A --> D["Reaction-site ring topology"]\n B --> E["Primary class ID"]\n C --> E\n D --> E\n',
        "quota-and-maxmin": 'flowchart TD\n A["Post-size-gate class counts N_i"] --> B["Base b_i = min(configured minimum,N_i)"]\n B --> C["Residual sqrt(N_i-b_i) weights"]\n C --> D["Capacity caps and largest-remainder rounding"]\n D --> E["Quota q_i"]\n E --> F["Sort canonical isomeric SMILES; derive class seed"]\n F --> G["Compute chiral ECFP6 for every class member"]\n G --> H["MaxMin: maximize nearest-prior Tanimoto distance"]\n H --> I["Pick q_i and revalidate original molecules"]\n',
    }
    for name, value in diagrams_text.items():
        (diagrams / f"{name}.mmd").write_text(value)
    _write_report(
        output, paths, manifest, screening, stages, full, size, cut, selected, validation, quotas
    )
    shutil.copy2(Path(__file__), output / "report-generation-code.py")
    (output / "request.json").write_text(json.dumps(asdict(request), indent=2) + "\n")
    return {
        "status": "succeeded",
        "output": str(output),
        "selection_freeze_sha256": selected["freeze_sha256"],
        "figure_count": len(figure_records),
        "stage_count": len(stages),
        "source_files": len(bindings),
    }


def _write_report(
    output: Any, paths: Any, manifest: Any, screening: Any, stages: Any, full: Any, size: Any, cut: Any, selected: Any, validation: Any, quotas: Any
) -> Any:
    lines = [
        "# End-to-end construction of a size-bounded Diels–Alder substrate space",
        "",
        f"Generated: {datetime.now().astimezone().date().isoformat()}. Chemical policy: `{screening['rules']['version']}`. Structural classes: `{full['version']}`. This report describes the bound P95 and stratified MaxMin workflow; it does not introduce new chemical filters.",
        "",
        "## 1. Outcome and counting units",
        "",
        "| Role | Strict eligible stereoisomers | Size cap | Removed by size | Retained for classification/sampling | Retained share | Occupied classes | Selected |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role in ("ene", "diene"):
        d = cut["roles"][role]
        lines.append(
            f"| {role} | {d['before_size_filter']:,} | {cut['post_screening_size_filter'][role + '_max_heavy_atoms']} | {d['removed_by_size_filter']:,} | {d['classified_stereoisomers']:,} | {d['retained_percent']:.4f}% | {d['nonempty_primary_classes']} | {selected['roles'][role]['selected']:,} |"
        )
    lines += [
        "",
        "**Counting units must remain separate.** Source rows retain repeated records; canonical isomeric graphs retain specified stereoisomers as independent molecules; connectivity identities remove stereo only for retrospective comparison. Raw site matches, symmetry-inequivalent site classes and primary structural categories are also different quantities.",
        "",
        "![Complete stock-to-substrate data flow](figures/01-overall-workflow.png)",
        "",
        "## 2. Source acquisition and provenance",
        "",
        f"The local mirror source is `{manifest['source_remote']}`. Its manifest records **{len(manifest['files']):,} SMILES files, {manifest['total_records']:,} rows and {manifest['total_bytes']:,} bytes**. Input columns are `smiles zinc_id`; IDs remain strings. Screening preserves source order and provenance.",
        "",
        f"Per-file hashes, sizes, and source-row counts are retained in the [source manifest]({paths['source_manifest']}). This renderer verifies the bound local evidence; it does not perform or establish an independent remote-byte comparison.",
        "",
        "The screening request records the reference notebook ancestry. The current rulebook defines admission. Inventory membership is a snapshot and is not a current purchasability guarantee.",
        "",
        "## 3. Chemical screening: rules and execution order",
        "",
        "![Site-aware screening logic](figures/02-screening-logic.png)",
        "",
        "| Rule | Current acceptance condition | Chemical interpretation and boundary |",
        "| --- | --- | --- |",
        "| R01 | Parse and sanitize a nonempty molecular graph | No structure repair; graph validity does not establish stability or isolability. |",
        "| R02 | C, H, O, N, F, Cl, S, P only | Project scope; excluding Br/I/B/Si is not a DA-reactivity judgment. |",
        "| R03 | Sum of formal charges = 0 | Zwitterions/oppositely charged fragments can remain. No automatic desalting, neutralization or per-fragment neutrality. |",
        "| R04 | No explicit radical electrons | Selects nonradical input graphs; does not establish a concerted pathway. |",
        "| R05/R06 | Neutral C=C, C=N, N=N or C≡C ene; neutral C/N four-atom double–single–double diene | C≡N is allowed as a substituent, not an ene center. O/S/P are not reacting-center atoms, but may occur elsewhere. Enyne-only paths are not dienes. |",
        "| R10 | Exclude benzene-ring ene bonds and any diene borrowing either double bond from an aromatic six-carbon ring | Includes fused systems and cross-boundary paths. Independent side-chain sites survive. |",
        "| R09 | Exclude diene paths with a ring central single bond and exactly one ring flanking double bond | D-type masks 011/110 are blocked per site. Another site or remaining ene bonds can still qualify the molecule. |",
        "| R11a / R11b | Each role has at most one symmetry-inequivalent site class | Reverse paths and full-graph symmetry equivalents merge; accepted-diene double bonds do not count as independent ene sites. |",
        "| R11c | Total independent ene plus diene classes ≤1, with at least one site present | Admits (1,0) or (0,1). Mixed (1,1) molecules and excess site classes are rejected from both roles. |",
        "| R07 | Every detachable saturated acyclic C/H/F terminal branch has rooted carbon-layer radius ≤2 | Attachment atom is layer 0, first branch C is layer 1. H/F are decorations, not extra carbon layers or attachment anchors. Includes partially and fully fluorinated tails and heteroatom-attached tails. |",
        "| R08 | Detectable stereochemistry must be specified in ZINC inputs | Exact current explicit-H/ring and stereo-enumeration check. No unspecified-isomer expansion or 3D embedding. Both specified stereo forms can pass. |",
        "| R12 | Exclusive role assignment | A surviving diene belongs only to diene; otherwise an eligible independent ene belongs to ene. This is not another union-loss gate. |",
        "",
        "The primitive SMARTS are:",
        "",
        "```text",
        "ene double: [#6+0,#7+0]=[#6+0,#7+0]",
        "ene alkyne: [#6+0]#[#6+0]",
        "diene:      [#6+0,#7+0]=[#6+0,#7+0]-[#6+0,#7+0]=[#6+0,#7+0]",
        "benzene:    [c]1~[c]~[c]~[c]~[c]~[c]~1",
        "```",
        "",
        "SMARTS matching is only the structural entry point. Canonical isomeric-SMILES ordering, a deterministic Kekule representation, aromatic parent symmetry and site/topology checks complete the procedure. Full-molecule symmetry preserves element, isotope, charge, bond type, fragments and specified stereo; original atom maps are ignored. Equal atom symmetry ranks alone do not prove path equivalence.",
        "",
        "### 3.1 Cumulative survival counts",
        "",
        "![Screening-stage source-row survival](figures/03-screening-stage-counts.png)",
        "",
        "The table follows the measured cumulative execution prefix. Counts are the combined ene/diene union. Failure counts depend on this order and must not be read as independent prevalence of rule violations. Invalid input rows have no molecular identity.",
        "",
        "| Stage | Surviving source rows | Distinct specified stereoisomers |",
        "| --- | ---: | ---: |",
    ]
    for r in stages:
        nums = [
            f"{int(r[k]):,}" if r[k] else "—"
            for k in ("remaining_records", "remaining_stereoisomers")
        ]
        lines.append("| " + r["rule"] + " | " + " | ".join(nums) + " |")
    lines += [
        "",
        "R09 removes paths rather than necessarily removing molecules: remaining ene bonds can keep the union unchanged until later site caps. The native log records supported-site matching, benzene exclusion and D-type checks jointly. Separate counts for these subchecks are not available in this report; no old-run subcounts are reused. R12 only assigns roles. The strict role source-row totals are 1,317,731 ene and 2,299,301 diene; after pooling identical isomeric graphs they become 1,317,211 and 2,298,826 independent stereoisomers.",
        "",
        "### 3.2 Rooted alkyl radius and examples",
        "",
        "![Carbon-layer interpretation of the terminal alkyl rule](figures/04-terminal-alkyl-radius.png)",
        "",
        "The limit is maximum rooted depth, not total carbon count or whole-molecule radius. Methyl, ethyl, isopropyl and tert-butyl pass. n-Propyl, isobutyl and neopentyl reach layer three and fail. Ethoxy/isopropoxy can pass; propoxy and N-propyl tails fail. Ring systems, chains interrupted by other functional groups and two-ended linkers are not themselves detachable alkyl branches, but any qualifying C/H/F terminal tail is still tested. Partial and full fluorination are handled in this same original R07 gate: H and terminal neutral F decorate the carbon skeleton without adding carbon layers or interrupting traversal. There is no later fluoroalkyl cleanup. This is space simplification, not a reaction law.",
        "",
        "### 3.3 Examples of site-level consequences",
        "",
        "| Example | Current site-level interpretation |",
        "| --- | --- |",
        "| Styrene | Its side-chain C=C can be ene; the phenyl ring cannot supply a borrowed diene double bond. The ene site is `acyclic` because neither alkene atom is a ring atom, despite a ring elsewhere. |",
        "| Phenylbutadiene | An independent side-chain diene may qualify; a remote phenyl ring does not veto it. |",
        "| Cyclopentadiene / furan | A four-carbon diene path may qualify. Furan oxygen is outside the reacting core. |",
        "| Benzene / naphthalene / anthracene ring cores | No supported site survives the current benzene-bond rule. This is a project boundary, not a claim about all known DA chemistry. |",
        "| D-type `C=C1C=COC1` | Its diene path is blocked; remaining ene bonds still face the symmetry-class caps. |",
        "| Unsubstituted 1,2,4,5-tetrazine | Three raw paths collapse into two inequivalent classes (one C-terminated, one N-terminated class); the current one-class policy rejects it. |",
        "| Diene plus an independent ene | A (1,1) graph fails the total cap; no role fallback rescues it. |",
        "",
        "## 4. Molecular identity, duplicate provenance and historical independence",
        "",
        "Pool identity is the canonical **isomeric** graph: specified enantiomers, diastereomers and E/Z forms remain separate candidates. Only identical isomeric graphs share a source-row count. One original source representative is retained for a duplicate identity; all original duplicate rows remain recoverable from screening output. There is no connectivity or fingerprint deduplication during the current sampling.",
        "",
        "The public table starts with `zinc_id`. `isomeric_smiles` controls molecular uniqueness; `connectivity_smiles` is a separate historical-comparison key. Hash `structure_id` and nested `features_json` are omitted from selected delivery tables. Checksums in execution records bind files; they are not replacement molecular IDs.",
        "",
        "R08 applies only to deterministic prospective ZINC admission. Missing historical stereo never disproves overlap. Historical structures are compared after removing stereo on both sides while retaining charge, isotope, fragments and bond orders. No tautomer, desalting or neutralization equivalence is silently added.",
        "",
        "Historical literature was curated for uncatalyzed concerted DA scope; uncertain-scope records were removed under the earlier user decisions. xTB-only constrained-diene evidence can remain in the historical literature reference without overriding prospective filters or proving practical reactivity. Historical molecules supply no anchors, prior weights or quotas.",
        "",
        "## 5. Heavy-atom long-tail truncation",
        "",
        "![Full-pool heavy-atom distributions, percentile thresholds and sample changes](figures/05-heavy-atom-tail-truncation.png)",
        "",
        "The heavy-atom count is RDKit `GetNumHeavyAtoms` over **all molecular fragments**. H, including isotopic H, is excluded; every atom with atomic number greater than one contributes one. This is a separate post-screening population gate, not a hidden change to the versioned chemical predicates.",
        "",
        "For role r and empirical count distribution, define the nearest-rank threshold as the smallest integer t satisfying F_r(t)≥0.95. Keep all molecules with heavy-atom count ≤t, including ties. The configuration uses `quantile_probability = 0.95`. Thresholds are recomputed on every full current role inventory after the integrated R07 gate, before sampling. No previous integer cap is reused. Previously size-truncated input is rejected in percentile mode.",
        "",
        "| Role | Minimum | Median | P90 | P95 cap | P99 | Maximum before | Actual retained share |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role in ("ene", "diene"):
        d = size["roles"][role]
        q = d["quantiles"]
        lines.append(
            f"| {role} | {d['minimum']} | {q['0.5']} | {q['0.9']} | {q['0.95']} | {q['0.99']} | {d['maximum']} | {cut['roles'][role]['retained_percent']:.4f}% |"
        )
    lines += [
        "",
        "Retained fractions exceed 95% because many molecules share the boundary integer size. Applying strict `< cap` or arbitrarily deleting boundary ties would implement a different policy. This run removes 65,815 ene and 84,586 diene stereoisomers. All 178 previously occupied primary classes remain nonempty.",
        "",
        "The code retains immutable, already verified per-molecule structural labels because size truncation does not change the molecular graph, reacting core or classification function. This is mathematically equivalent to classifying the retained graphs afterward. **Population counts, percentages and quotas are recomputed after the gate**; the earlier untruncated proportions are not reused. Every final selected molecule is classified again during strict revalidation.",
        "",
        "## 6. Structural classification and naming",
        "",
        "![Primary structural classification logic](figures/06-classification-logic.png)",
        "",
        "A primary category is the product of reaction-center type, ordered external-heavy-neighbor vector and reaction-site ring topology. All equivalent raw sites in an admitted molecule must agree on this label.",
        "",
        "```text",
        "ENE_<atom types>_<double|triple>_S<s1><s2>_<ring topology>",
        "DIENE_<four atom types>_S<s1><s2><s3><s4>_<three-bit ring mask>",
        "```",
        "",
        "![Illustrative molecular structures and their class labels](figures/07-classification-structural-examples.png)",
        "",
        "### 6.1 Reacting core and substitution vector",
        "",
        "Ene centers are `CC_double`, `CN_double`, `NN_double`, `CC_triple`. Diene atom strings encode the ordered `A=B–C=D` C/N path; for example `CNNC` means C=N–N=C. The S-vector counts each directly bonded non-H neighbor outside the complete reacting core once, regardless of bond order. Include heteroatoms and ring continuations; exclude H and all reacting-core atoms.",
        "",
        "Thus unsubstituted cyclohexene is S11, not S00. Its auxiliary `extra_substitution_counts` is (0,0), because that descriptor subtracts ring-bond continuations. An unsubstituted cyclopentadiene path is S1001. Decorations on other local-ring atoms are separate auxiliary descriptors. This is graph-neighbor counting, not an ordinary-alkene hydrogen-count shortcut.",
        "",
        "Atom types and count vectors reverse together to choose canonical direction; individual counts are not independently sorted. For C=N, S21 means two outside-core neighbors on C and one on N. Reversal-normalized labels do not merge molecular stereoisomers.",
        "",
        "### 6.2 Ring topology",
        "",
        "| Ene ring label | Exact reacting-site meaning |",
        "| --- | --- |",
        "| `acyclic` | Non-ring reacting bond; neither endpoint is a ring atom. Rings elsewhere are allowed. |",
        "| `endocyclic` | Reacting bond is itself a ring bond. |",
        "| `exocyclic` | Non-ring reacting bond; exactly one endpoint is a ring atom. |",
        "| `inter_ring` | Non-ring reacting bond; both endpoints are ring atoms. |",
        "",
        "| Diene mask | Core bond membership for A=B, B–C, C=D |",
        "| --- | --- |",
        "| `000` | None is a ring bond. |",
        "| `001` / `100` | One terminal double bond is a ring bond; reversal merged. |",
        "| `010` | Only the central single bond is a ring bond. |",
        "| `101` | Both terminal double bonds are ring bonds, central bond is not. |",
        "| `111` | All three core bonds are ring bonds. |",
        "",
        "D-type 011/110 paths have already been excluded. The primary mask merges reversal independently of the canonical S-vector; `oriented_ring_bonds` preserves exact alignment when needed. **111 does not mean three rings, a three-membered ring, aromaticity, or necessarily one common ring containing the complete path.** Ring sizes, composition and fused/spiro/bridged descriptors are auxiliary. No s-cis/s-trans conformation is inferred.",
        "",
        "### 6.3 Catalog size and observed classes",
        "",
        "| Role | Core/substitution profiles | Ring categories | Declared cells | Occupied after size gate | Empty |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| ene | 18 | 4 | 72 | {cut['roles']['ene']['nonempty_primary_classes']} | {72 - cut['roles']['ene']['nonempty_primary_classes']} |",
        f"| diene | 120 | 5 | 600 | {cut['roles']['diene']['nonempty_primary_classes']} | {600 - cut['roles']['diene']['nonempty_primary_classes']} |",
        "",
        "The 672-cell Cartesian catalog deliberately includes empty and structurally impossible combinations; it is not a claim that every cell is chemically realizable. The current population occupies 178 classes. Each admitted stereoisomer has one primary class; multiple molecular structures and stereo forms can share it. Functional-group and ring-family auxiliary labels can overlap and are not disjoint sampling strata.",
        "",
        "![Post-truncation reaction-center, external-connection and ring-topology distributions](class-distributions/structural-feature-proportions.png)",
        "",
        "[All 178 occupied classes, PDF](class-distributions/all-primary-class-proportions.pdf) · [Exact proportions including all zero cells](class-distributions/class-proportions.csv) · [Complete naming guide](class-naming-guide.md). Primary category labels do not establish actual DA reactivity; non-benzene heteroaromatic C/N paths can be admitted under the current graph rules.",
        "",
        "## 7. Quotas and within-class diversity sampling",
        "",
        "![Class-quota allocation and MaxMin selection logic](figures/08-quota-and-maxmin-logic.png)",
        "",
        f"For each role, let N_i be its post-truncation class population and K its requested sample size. Allocate b_i=min({selected['request']['minimum_per_class']},N_i), then distribute K−Σb_i seats with fixed residual weights √(N_i−b_i). Cap at capacity, redistribute excess, and use deterministic largest remainders with class-ID tie breaks. Invalid budgets fail instead of changing policy.",
        "",
        "| Role | Occupied classes | Base seats | Additional seats | Minimum quota | Maximum quota | Total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role in ("ene", "diene"):
        rows = [r for r in quotas if r["role"] == role and int(r["quota"])]
        base = sum(int(r["base_quota"]) for r in rows)
        total = sum(int(r["quota"]) for r in rows)
        lines.append(
            f"| {role} | {len(rows)} | {base} | {total - base} | {min(int(r['quota']) for r in rows)} | {max(int(r['quota']) for r in rows)} | {total:,} |"
        )
    lines += [
        "",
        "This balances category coverage with within-category richness: full proportional weighting would reproduce dominant stock classes, whereas equal quotas would ignore class size and can exceed rare-class inventory. Small classes are not assumed to be more reactive or novel merely because they are rare.",
        "",
        "![Class-share rebalancing after quota allocation](figures/09-class-share-rebalancing.png)",
        "",
        "### 7.1 Chiral ECFP6 and MaxMin",
        "",
        "Every candidate in a class receives a 2048-bit Morgan fingerprint with radius 3 (ECFP6) and chirality enabled. The similarity is binary Tanimoto; distance is d=1−Tanimoto. At every step, MaxMin chooses the candidate whose distance to its nearest already selected molecule is largest:",
        "",
        r"$$x_{next}=\operatorname*{argmax}_{x\notin S}\;\min_{s\in S}\left[1-T(x,s)\right].$$",
        "",
        "The implementation uses RDKit `LazyBitVectorPick`, without a precomputed full pairwise distance matrix or a preliminary random reduction of each class. It selects actual candidate molecules, not cluster centroids. When quota equals inventory, all members are retained in canonical order. Fingerprint collisions do not deduplicate molecules. MaxMin favors separation and may select edge structures; it does not guarantee a globally optimal subset or stock-frequency representativeness.",
        "",
        "### 7.2 Reproducibility and execution",
        "",
        "- Canonical isomeric SMILES sorts candidates within a class.",
        f"- Global seed: {selected['request']['random_seed']}. A class seed is derived from `seed:role:class_id` using SHA256 and the documented 31-bit conversion. Historical molecules never seed the list.",
        f"- Requested workers: {selected['request']['workers']}, with one fingerprint thread per process and bounded fingerprint batches. Scheduling does not determine pick order.",
        "- Every selected original stock graph is rechecked against the strict screener and its class label, and its source ID/path/line must be present.",
        "- Selected-role stereoisomer identities are unique, and ene/diene connectivity sets are disjoint before the selection freeze.",
        "",
        "## 8. Final validation and historical evaluation",
        "",
        "| Role | Selected stereoisomers | Selected connectivities | Unique nonempty ZINC IDs | Selected maximum heavy atoms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for role in ("ene", "diene"):
        d = validation["roles"][role]
        lines.append(
            f"| {role} | {d['selected']:,} | {d['selected_connectivities']:,} | {d['unique_zinc_ids']:,} | {d['maximum_heavy_atoms']} |"
        )
    lines += [
        "",
        "Any difference between selected stereoisomer and connectivity counts reflects retained stereo diversity. Sampling does not guarantee retaining every possible stereo form of a connectivity.",
        "",
        "Independent verification checks the complete source-row size index against the full-inventory heavy-atom histogram; exact inclusive-cutoff membership; all retained original graph/provenance fields; all 672 class counts; all selected chiral fingerprints and heavy-atom sizes; exact quotas; molecular and ZINC-ID uniqueness; role separation; and input/code/output/freeze hashes. See [truncation validation](data/truncation-validation.json) and [selection validation](data/selection-validation.json).",
        "",
        "Historical structures are evaluated **only after the selection freeze**. Connectivity matching disregards source stereo completeness without altering charges, isotope, fragments or bond orders. The two denominators below are different: inventory availability measures what can be selected; the last column measures what unsupervised sampling happened to select.",
        "",
        "| Role | Historical reference connectivities | Present in stock before size gate | Present after size gate | Lost by size gate | Present in final sample |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for role, d in validation["historical_connectivity_coverage"].items():
        lines.append(
            f"| {role} | {d['reference_connectivities']:,} | {d['stock_before']} | {d['stock_after']} | {d['lost_by_size_filter']} | {d['selected']} |"
        )
    lines += [
        "",
        "The table reports actual historical-connectivity retention across the size gate and selection. Selection does not optimize historical overlap. [Per-structure comparison](data/historical-stock-connectivity-coverage.csv).",
        "",
        "### 8.1 Joint projections of candidate pairs and literature pairs",
        "",
        "![Joint chiral ECFP6 projections](figures/joint-ecfp6-projections.png)",
        "",
        "The figure uses sampled ordered ZINC pairs and the explicitly retained historical pairs. The exact sample size, seed, stereo identity, fingerprint encoding, source scopes, and total Cartesian size are recorded in [projection preparation](data/projection-preparation.json).",
        "",
        "PCA and nonlinear projection parameters and explained variance belong to the bound [embedding metadata](data/projection-embedding-metadata.json). Apparent 2D separation does not quantify full fingerprint-space overlap.",
        "",
        "Exact historical pair availability and overlap with a sampled visualization are distinct measurements; read both from the bound projection-preparation record.",
        "",
        "### 8.2 First two selected molecules in every class",
        "",
        "[Ene examples](figures/ene-first-2-per-class.pdf) · [Diene examples](figures/diene-first-2-per-class.pdf). Examples follow frozen within-class pick order, retaining singleton classes once, original ZINC IDs, and specified stereo. Accepted ene sites are blue; diene sites are teal with the central bond orange.",
        "",
        "## 9. Delivered tables, implementation and replay",
        "",
        f"- [Selected ene: {selected['roles']['ene']['selected']:,}](data/selected-ene.csv) and [selected diene: {selected['roles']['diene']['selected']:,}](data/selected-diene.csv).",
        "- [Class counts before/after size truncation and sample proportions](data/class-truncation-and-sampling.csv).",
        "- [New class quotas](data/class-quotas.csv), [post-truncation class counts](data/post-truncation-class-counts.csv), [full-pool heavy-atom distributions](data/full-pool-heavy-atom-distribution.csv), and [selected-size comparison](data/selected-heavy-atom-comparison.csv).",
        "- [All process figures as PDF](figures/process-figures.pdf); individual PNG/SVG/PDF files are in `figures/`.",
        "- Editable Mermaid sources: [overall](diagrams/overall-workflow.mmd), [screening](diagrams/site-screening.mmd), [classification](diagrams/classification.mmd), [sampling](diagrams/quota-and-maxmin.mmd).",
        "- [Figure captions and alternative text](figure-captions-and-alt-text.md), [source bindings](source-bindings.json), [figure specification](figure-specification.json).",
        "",
        "Runtime ownership is `packages/tricycle-reactionopt/src/tricycle_reactionopt/`: `screening_rules.py` owns molecular/site predicates; `screening.py` and `screening_parallel.py` own source streaming and file workers; `substrate_selection.py` owns stereo identity pooling; `substrate_classes.py` and `classify_substrates.py` own labels and full-pool annotation; `substrate_sizes.py` owns the automatic empirical-percentile or explicit-cap post-screening size gate; `stratified_substrate_selection.py` owns quotas and MaxMin. Offline figures and this report are generated by `analysis/literature/process_report.py`, with the separate analysis environment.",
        "",
        "```bash",
        ".venv/bin/python -m tricycle_reactionopt.substrate_sizes truncate configs/zinc-heavy-atom-truncation.toml",
        ".venv/bin/python -m tricycle_reactionopt.substrate_sizes truncate configs/zinc-heavy-atom-truncation.toml --live",
        ".venv/bin/python -m tricycle_reactionopt.stratified_substrate_selection configs/zinc-stratified-maxmin-selection.toml",
        ".venv/bin/python -m tricycle_reactionopt.stratified_substrate_selection configs/zinc-stratified-maxmin-selection.toml --live",
        "analysis/.venv/bin/python -m analysis.literature.process_report configs/da-substrate-process-report.toml",
        "```",
        "",
        "Execution/replay needs fresh explicit output destinations; the commands above identify current interfaces, not permission to overwrite successful results. The original full classification remains immutable. The report snapshots small plotted data and hashes, references large frozen source pools without copying them, and retains public ZINC IDs rather than introducing synthetic molecular IDs.",
        "",
        f"Current selection freeze: `{selected['freeze_sha256']}`. RDKit: `{selected['rdkit_version']}`.",
        "",
        "## 10. Scientific boundaries and downstream work",
        "",
        "These graph rules do not establish reagent stability, useful uncatalyzed DA rates, activation barriers, a concerted pathway, or experimental success. No conformer search, energy threshold, 3D-embedding gate or reaction-path calculation occurs in this construction. Non-benzene heteroaromatic C/N cores can satisfy the present graph rules; ring membership is not aromaticity or demonstrated reaction feasibility.",
        "",
        f"The selected lists define **{selected['roles']['ene']['selected'] * selected['roles']['diene']['selected']:,} ordered substrate pairs**. Product enumeration is separate; substrate selection does not establish product coverage or reaction viability. The native enumerator shares the site predicates and supports both double-bond and C≡C enes.",
        "",
        "Joint PCA, t-SNE and UMAP were refitted from this exact frozen selection. The projection is descriptive and does not measure reaction feasibility or quantitative coverage. Report diagrams show data-processing order, not chemical causality; illustrative molecules are explicitly labeled and do not claim inclusion in the stock. Quantitative figures are descriptive censuses with stated denominators, so no error bars or confidence intervals are appropriate. Generic report styling is used without a journal-compliance claim.",
    ]
    (output / "workflow-report.md").write_text("\n".join(lines) + "\n")
    start = lines.index("## 6. Structural classification and naming")
    end = lines.index("## 7. Quotas and within-class diversity sampling")
    (output / "class-naming-guide.md").write_text("\n".join(lines[start:end]) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = ReportRequest(**tomllib.loads(args.request.read_text()))
    print(json.dumps(build(request), indent=2))


if __name__ == "__main__":
    main()
