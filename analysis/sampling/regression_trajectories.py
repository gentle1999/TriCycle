"""Render verified matched-model sampling trajectories and seed variability."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tricycle_sampling.regression_trajectory import csv_bytes, read_csv, verify_trajectory

from .regression_figure import LABELS, aggregate


def plot(results: list[Path], output: Path, *, title: str = "Matched-model sampling trajectories") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows: list[dict] = []
    evidence = []
    initial_by_seed: dict[int, list[str]] = {}
    for result in results:
        check = verify_trajectory(result)
        points = read_csv(result / "checkpoints.csv")
        rows.extend(points)
        manifest = json.loads((result / "run.json").read_text())
        seed = int(points[0]["seed"])
        initial = sorted(manifest["initial_pair_ids"])
        if initial_by_seed.setdefault(seed, initial) != initial:
            raise ValueError("Methods do not share initial substrate pairs for a seed")
        evidence.append({
            "results": str(result.resolve()), "verification": check,
            "evaluation_scope": manifest["evaluation_scope"],
            "cost_provenance": manifest["request"]["cost_provenance"],
            "replay_mode": manifest["request"]["replay_mode"],
            "output_sha256": manifest["output_sha256"],
            "run_sha256": hashlib.sha256((result / "run.json").read_bytes()).hexdigest(),
            "evaluation_sha256": manifest["inputs"][manifest["request"]["evaluation_csv"]],
        })
    if not rows:
        raise ValueError("No trajectory checkpoints")
    if len({(r["variant"], r["seed"], r["round_index"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate trajectory checkpoints")
    if len({e["evaluation_sha256"] for e in evidence}) != 1:
        raise ValueError("Methods do not share the fixed evaluation data")
    variants = [v for v in LABELS if any(r["variant"] == v for r in rows)]
    if set(variants) != {r["variant"] for r in rows}:
        raise ValueError("Unknown trajectory variant")
    grouped = {}
    seed_sets = []
    for variant in variants:
        seeds = sorted({int(r["seed"]) for r in rows if r["variant"] == variant})
        seed_sets.append(seeds)
        grouped[variant] = [sorted(
            [r for r in rows if r["variant"] == variant and int(r["seed"]) == seed],
            key=lambda r: int(r["round_index"])) for seed in seeds]
    if any(seeds != seed_sets[0] for seeds in seed_sets):
        raise ValueError("Methods do not have matching seed coverage")
    n_seeds = len(seed_sets[0])
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints.csv").write_bytes(csv_bytes(rows, list(rows[0])))
    (output / "sources.json").write_text(json.dumps(evidence, indent=2) + "\n")
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.labelsize": 11, "axes.titlesize": 11})
    summaries, endpoints = [], []
    styles = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
    for metric, stem in (("mae", "trajectories"), ("rmse", "rmse-trajectories")):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        fig.subplots_adjust(left=.07, right=.985, bottom=.17, top=.73, wspace=.18)
        for vi, variant in enumerate(variants):
            name, color = LABELS[variant]
            series = grouped[variant]
            for ax, field, scale in zip(axes, ("sampled_pairs", "cost"), (1, 1000), strict=True):
                for seed in series:
                    ax.step([float(r[field]) / scale for r in seed],
                            [float(r[metric]) for r in seed], where="post",
                            linewidth=.65, color=color, alpha=.18)
                summary = aggregate(series, field, metric)
                summaries.extend({"variant": variant, **r} for r in summary)
                x = np.array([r["budget"] / scale for r in summary])
                y = np.array([r["mean"] for r in summary])
                ax.step(x, y, where="post", lw=2, color=color, linestyle=styles[vi], label=name)
                if n_seeds > 1:
                    sd = np.array([r["sd"] for r in summary])
                    ax.fill_between(x, y-sd, y+sd, step="post", color=color, alpha=.10, lw=0)
        for i, (ax, label) in enumerate(zip(axes, (
            "Attempted substrate pairs", "Cumulative pair cost (1,000 core-hours)"), strict=True)):
            ax.set(xlabel=label, xlim=(0, None), ylim=(0, None))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.15)
            ax.text(0, 1.05, "ab"[i], transform=ax.transAxes, weight="bold", fontsize=13)
        axes[0].set_ylabel(f"Fixed-space {metric.upper()} (kcal/mol)")
        fig.suptitle(title, y=.98, fontsize=14, weight="bold")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.52, .92), ncol=2, frameon=False, fontsize=10)
        fig.text(.5, .035, f"{n_seeds} seeds per method · bold: mean · shading: ±1 sample SD · thin: individual seeds\n"
                 "Fixed full-space evaluation includes training overlap; cost includes failures and excludes SAR training.",
                 ha="center", fontsize=9, color="#444444")
        for extension in ("png", "svg", "pdf"):
            fig.savefig(output / f"{stem}.{extension}", dpi=300)
        plt.close(fig)
    for variant, series in grouped.items():
        local = [r[-1] for r in series]
        record = {"variant": variant, "n_seeds": n_seeds,
                  "attempted_pairs_min": min(int(r["sampled_pairs"]) for r in local),
                  "attempted_pairs_max": max(int(r["sampled_pairs"]) for r in local)}
        for metric in ("mae", "rmse", "cost"):
            values = [float(r[metric]) for r in local]
            record[f"{metric}_mean"] = float(np.mean(values))
            record[f"{metric}_sd"] = float(np.std(values, ddof=1)) if n_seeds > 1 else ""
        endpoints.append(record)
    for name, records in (("aggregate-curves.csv", summaries), ("endpoints.csv", endpoints)):
        (output / name).write_bytes(csv_bytes(records, list(records[0])))
    caption = (
        f"{title}. {len(variants)} model/acquisition combinations, {n_seeds} sampling seeds each; "
        f"{len(rows)} verified checkpoints. Panel a uses attempted substrate pairs; panel b uses "
        "cumulative pair calculation cost. Thin step traces retain every observed seed checkpoint. "
        "Bold step curves are equal-weight seed means using the latest affordable checkpoint at "
        "each union budget within the common observed support of that method's seeds. Shading "
        "is ±1 sample standard deviation (ddof=1), not a confidence interval. No interpolation, "
        "smoothing, best-so-far transformation or extrapolation is used. Individual traces retain "
        "their original endpoints, even outside the mean's common support. MAE is accompanied by "
        "RMSE in a separate figure. Evaluation uses the same fixed full GT space with increasing "
        "structural training overlap; it is not an independent held-out generalization estimate. "
        "Costs include initialization, failed calculations and recorded retries, each attempted "
        "pair once, and exclude SAR training time. See sources.json for exact cost provenance "
        "and replay mode (including whether inputs are synthetic). Endpoint statistics use each "
        "seed's own last checkpoint, so they need not represent equal budgets. Model/acquisition "
        "combinations cannot isolate an acquisition-only effect.\n"
    )
    (output / "caption.txt").write_text(caption)
    (output / "alt-text.txt").write_text(
        "Two-panel step-curve comparison of fixed-space prediction error versus attempted "
        "substrate pairs and cumulative calculation cost. Each model/strategy has a distinct "
        "color and mean line pattern; faint lines show individual seeds and bands show seed SD. "
        "The accompanying CSV files contain every plotted value.\n")
    report = {
        "DATA_STATUS": "PROVIDED", "STYLE_STATUS": "UNVERIFIED",
        "REPRODUCIBILITY_STATUS": "CODED", "EXPORT_STATUS": "READY",
        "INTEGRITY_STATUS": "PASS_WITH_WARNINGS",
        "specification": {"title": title, "purpose": "Compare sampling trajectories",
                          "metrics": ["mae", "rmse"], "seeds": seed_sets[0],
                          "variants": variants, "checkpoints": len(rows)},
        "quality": {"scientific_records": "verified by runtime API",
                    "paired_initialization": "verified", "shared_evaluation": "verified",
                    "visual_inspection": "pending", "journal_compliance": "not requested"},
        "claims": [{"claim": "Observed fixed-space error changes with sampling budget",
                    "evidence": "checkpoints.csv and aggregate-curves.csv",
                    "limit": "Training overlap; no held-out or acquisition-only causal claim"}],
        "reproduce": {"module": "analysis.sampling.regression_trajectories",
                      "results": [str(p.resolve()) for p in results], "title": title,
                      "environment": "uv run --project analysis --locked python -m"},
        "source_sha256": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__), Path(__file__).parents[1] / "uv.lock")},
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    inventory = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
    (output / "manifest.json").write_text(json.dumps(inventory, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--title", default="Matched-model sampling trajectories")
    args = parser.parse_args()
    plot(args.results, args.out_dir, title=args.title)


if __name__ == "__main__":
    main()
