"""Plot frozen sampling-profile comparisons without rerunning model tasks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

from analysis.sampling.regression_figure import aggregate

METHODS = {
    "v1_deck": ("v1 · previous report", "#858990", "--"),
    "v1_current": ("v1 · current RxnResid", "#2674AD", "-"),
    "v2_current": ("v2 · current RxnResid", "#C96D24", "-"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("Figure output must be empty")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    series = {}
    means = {}
    for method in METHODS:
        series[method] = [raw[f"{method}/{seed}"] for seed in range(5)]
        for rows in series[method]:
            # Remove sub-micro-core-hour summation noise at identical ledger totals.
            for row in rows:
                row["cost"] = round(row["cost"], 6)
            assert rows[-1]["pairs"] == 1600
            assert len(rows) == (39 if method == "v2_current" else 40)
        means[method] = aggregate(series[method], "cost", "mae")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .8, "legend.frameon": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })

    def finish(fig: Any, name: Any) -> Any:
        for ext in ("png", "svg", "pdf"):
            fig.savefig(args.out_dir / f"{name}.{ext}", dpi=220, facecolor="white")
        plt.close(fig)

    def cost_axes(ax: Any) -> Any:
        ax.set(xlim=(0, 315), ylim=(.2, 9), yscale="log",
               xlabel="Cumulative chemistry CPU cost (1,000 core-hours)",
               ylabel="GT MAE (kcal/mol)")
        ax.set_xticks(np.arange(0, 301, 50))
        ax.yaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.axhline(1, lw=.8, color="#A1A5AB", ls=(0, (4, 4)), zorder=0)
        ax.tick_params(direction="out")

    fig, ax = plt.subplots(figsize=(10, 6.1))
    fig.subplots_adjust(left=.10, right=.97, top=.79, bottom=.19)
    for method, (label, color, style) in METHODS.items():
        values = means[method]
        x, y, sd = (np.array([r[k] for r in values]) for k in ("budget", "mean", "sd"))
        assert np.all(y - sd > 0), "SD band cannot be represented on a log axis"
        ax.step(x / 1000, y, where="post", color=color, ls=style, lw=2, label=label)
        ax.fill_between(x / 1000, y - sd, y + sd, step="post", color=color,
                        alpha=.12, linewidth=0)
        ax.scatter(x[-1] / 1000, y[-1], color=color, s=18, zorder=4)
    cost_axes(ax)
    ax.legend(loc="upper right", fontsize=10)
    fig.text(.10, .93, "GT error versus sampling cost", fontsize=17, weight="bold")
    fig.text(.10, .865, "Five seeds per method · mean ± sample SD · actual deployed checkpoints", color="#555B63")
    fig.text(.10, .085, "Costs include initialization and v2 monitoring; SAR and agent overhead are excluded.", fontsize=9, color="#555B63")
    fig.text(.10, .045, "Fixed GT evaluation includes acquired substrates; this is not held-out generalization.", fontsize=9, color="#555B63")
    finish(fig, "cost-mae-comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.79, bottom=.22, wspace=.16)
    for ax, method in zip(axes, ("v1_current", "v2_current"), strict=True):
        for seed, rows in enumerate(series[method]):
            ax.step([r["cost"] / 1000 for r in rows], [r["mae"] for r in rows],
                    where="post", lw=1.1, alpha=.85, color=plt.get_cmap("tab10")(seed),
                    label=f"Seed {seed}")
        cost_axes(ax)
        ax.set_title(METHODS[method][0], loc="left", pad=12)
    axes[1].set_ylabel("")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.52, .055), ncol=5)
    fig.text(.075, .925, "Individual seed trajectories", fontsize=17, weight="bold")
    fig.text(.075, .865, "All five seeds retained; identical axes and seed colors in both panels", color="#555B63")
    finish(fig, "individual-seeds")

    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(left=.11, right=.96, top=.80, bottom=.20)
    threshold_rows: list[dict[str, Any]] = []
    for method, offset in (("v1_current", -.15), ("v2_current", .15)):
        label, color, _ = METHODS[method]
        for i, threshold in enumerate((2, 1, .5, .3)):
            hits = [next(r for r in rows if r["mae"] <= threshold)["cost"] / 1000
                    for rows in series[method]]
            ax.errorbar(i + offset, np.mean(hits), yerr=np.std(hits, ddof=1), fmt="s",
                        markersize=7, color=color, capsize=5, lw=1.5,
                        label=label if i == 0 else None, zorder=3)
            ax.scatter(i + offset + np.linspace(-.05, .05, 5), hits, s=20,
                       color=color, alpha=.6, zorder=2)
            threshold_rows.extend({"method": method, "threshold": threshold, "seed": seed,
                                   "first_hit_core_hours": cost * 1000}
                                  for seed, cost in enumerate(hits))
    ax.set_xticks(range(4), ["≤ 2", "≤ 1", "≤ 0.5", "≤ 0.3"])
    ax.set(xlabel="GT MAE target (kcal/mol)", ylabel="First-attainment cost (1,000 core-hours)", ylim=(0, 340), xlim=(-.5, 3.5))
    ax.legend(loc="upper left")
    fig.text(.11, .93, "Cost to first reach each error target", fontsize=17, weight="bold")
    fig.text(.11, .865, "All 5/5 seeds reach every target · squares: mean ± SD · dots: individual seeds", fontsize=10, color="#555B63")
    fig.text(.11, .065, "Observed checkpoints only; first attainment does not imply sustained attainment. Lower cost is better.", fontsize=9, color="#555B63")
    finish(fig, "threshold-costs")
    with (args.out_dir / "threshold-costs.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)
    (args.out_dir / "plotted-means.json").write_text(json.dumps(means, indent=2))
    manifest = {
        "DATA_STATUS": "PROVIDED", "STYLE_STATUS": "UNVERIFIED",
        "REPRODUCIBILITY_STATUS": "CODED", "EXPORT_STATUS": "READY",
        "INTEGRITY_STATUS": "PASS", "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "script": str(Path(__file__).resolve()),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "aggregation": "Latest affordable checkpoint, five-seed support only; no smoothing or extrapolation.",
        "cost_rounding": "Six decimal core-hours to remove floating-point summation noise.",
        "caption": "Mean GT MAE and sample SD across five seeds on the same fixed evaluation space. Chemistry costs include initialization and v2 monitoring. Previous-report v1 uses an older model binding and is contextual, not a controlled hyperparameter ablation. Thin colored seed curves preserve trajectory variability. Threshold costs are first observed hits, not sustained attainment. Fixed GT space overlaps acquired substrates.",
        "alt_text": "Endpoint mean GT MAE (kcal/mol): " + "; ".join(
            f"{METHODS[key][0]}: {values[-1]['mean']:.3f}" for key, values in means.items()
        ) + ". Individual seed curves and first-attainment costs are shown separately.",
    }
    (args.out_dir / "figure-manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
