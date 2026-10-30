"""Render matched log/linear views of four baselines and current v1 or v2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.sampling.regression_figure import aggregate


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--trajectory-report", type=Path, required=True)
    parser.add_argument("--intelligent-version", choices=("v1", "v2"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    base, current, output = args.baseline_report, args.trajectory_report, args.out_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Figure output must be empty")
    version = args.intelligent_version
    intelligent = f"intelligent-{version}"
    series_key = f"{version}_current"
    monitoring = " and v2 monitoring" if version == "v2" else ""
    frozen = json.loads((base / "manifest.json").read_text())["files"]
    for name in ("figure-config.json", "data/checkpoints.csv"):
        if digest(base / name) != frozen[name]:
            raise ValueError(f"Baseline source checksum changed: {name}")
    config = json.loads((base / "figure-config.json").read_text())
    audit = json.loads((current / "comparison.json").read_text())
    if audit["metadata"][series_key]["evaluation_hash"] != frozen["data/evaluation.csv"]:
        raise ValueError("GT evaluation spaces differ")
    with (base / "data/checkpoints.csv").open() as handle:
        points = list(csv.DictReader(handle))
    trajectories = json.loads((current / "trajectories.json").read_text())
    methods = [x for x in config["variants"] if x != "intelligent"] + [intelligent]
    curves = {}
    for method in methods:
        series = []
        for seed in range(5):
            if method == intelligent:
                rows = trajectories[f"{series_key}/{seed}"]
                if len(rows) != (39 if version == "v2" else 40) or rows[-1]["pairs"] != 1600:
                    raise ValueError(f"Incomplete {version} trajectory")
                if audit["status"][f"{series_key}/{seed}"]["phase"] != "complete":
                    raise ValueError(f"{version} seed is not complete")
            else:
                rows = [r for r in points if r["variant"] == method and int(r["seed"]) == seed]
                rows.sort(key=lambda r: int(r["round_index"]))
                if len(rows) != 40:
                    raise ValueError("Unexpected baseline checkpoint count")
            series.append([{"cost": round(float(r["cost"]), 6), "mae": float(r["mae"])} for r in rows])
        curves[method] = aggregate(series, "cost", "mae")
    if not np.isclose(curves[intelligent][-1]["mean"], audit["metrics"][series_key]["end_mae"]["mean"]):
        raise ValueError(f"{version} endpoint mismatch")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 10, "axes.labelsize": 10, "axes.linewidth": .8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    colors = ["#9473B4", "#7884B4", "#6193A3", "#C58964", "#008775"]
    labels = {**config["labels"], intelligent: f"RxnResid / Intelligent sampling ({version})"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.6))
    fig.subplots_adjust(left=.065, right=.98, top=.79, bottom=.30, wspace=.20)
    for ax in axes:
        for method, color in zip(methods, colors, strict=True):
            x, y, sd = (np.array([r[k] for r in curves[method]]) for k in ("budget", "mean", "sd"))
            if np.any(y - sd <= 0) or np.any(y + sd > 9):
                raise ValueError("Requested axes would clip the SD bands")
            ax.step(x / 1000, y, where="post", color=color, lw=2 if method == intelligent else 1.4,
                    label=labels[method])
            ax.fill_between(x / 1000, y - sd, y + sd, step="post", color=color, alpha=.13, linewidth=0)
            ax.plot(x[-1] / 1000, y[-1], "o", color=color, ms=3)
        ax.axhline(1, color="#8E949D", lw=.8, ls=(0, (4, 4)), zorder=0)
        ax.set(xlim=(0, 315), xlabel="Cumulative chemistry CPU cost (1,000 core-hours)", ylabel="GT MAE (kcal/mol)")
        ax.set_xticks(np.arange(0, 301, 50))
    axes[0].set(yscale="log", ylim=(.2, 9))
    axes[0].yaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[1].set(ylim=(0, 9), yticks=[0, 1, 2, 4, 6, 8])
    axes[0].set_title("a  Logarithmic error axis", loc="left", fontsize=12, pad=12)
    axes[1].set_title("b  Linear error axis", loc="left", fontsize=12, pad=12)
    fig.text(.065, .94, "GT error versus sampling cost", fontsize=17, weight="bold")
    fig.text(.065, .875, "Five seeds per method · mean ± sample SD · identical data in both panels", color="#555B63")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.52, .12),
               ncol=3, fontsize=9, handlelength=2.8, columnspacing=2, labelspacing=1.1)
    fig.text(.065, .075, f"Baselines: RitS zero-shot labels. Intelligent {version}: DPA-finetuned labels. Costs include initialization{monitoring}.", fontsize=8.5, color="#555B63")
    fig.text(.065, .035, "Fixed GT space includes acquired substrates. Chemistry CPU only; SAR/agent overhead excluded. No interpolation or extrapolation.", fontsize=8.5, color="#555B63")
    output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"gt-error-cost-{version}-log-linear.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    (output / "curve-data.json").write_text(json.dumps(curves, indent=2))
    caption = f"Four literature-inspired baseline combinations and current RxnResid intelligent {version} evaluated on the same checksum-bound fixed GT space. Both panels contain identical arithmetic means and sample SDs across five seeds, using the latest affordable checkpoint within each method's common five-seed cost support. Only the error-axis transformation differs. Costs include initialization, failures/retries{monitoring}, but exclude SAR and agent overhead. Baselines use zero-shot labels and {version} uses DPA-finetuned labels, so this compares combined methods rather than acquisition rules alone. The GT space overlaps acquired substrates and is not an unseen-substrate holdout. Baselines retain their observed endpoints, including grouped-KB pool remainders."
    (output / "caption.txt").write_text(caption + "\n")
    manifest = {"DATA_STATUS": "PROVIDED", "STYLE_STATUS": "UNVERIFIED", "REPRODUCIBILITY_STATUS": "CODED",
                "EXPORT_STATUS": "READY", "INTEGRITY_STATUS": "PASS", "v2_included": version == "v2", "v1_included": version == "v1",
                "script": str(Path(__file__).resolve()), "script_sha256": digest(Path(__file__)),
                "sources": {str(p.resolve()): digest(p) for p in [base / "data/checkpoints.csv", current / "trajectories.json", current / "comparison.json"]},
                "caption": caption, "strategy_sources": config["strategy_sources"],
                "cost_rounding": "1e-6 core-hours; summation-noise alignment only"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
