"""Publish and redraw the v3 intelligent-sampling/four-baseline comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

BASELINE_METHODS = (
    "neves-regression-rbmal",
    "minot-regression-bald",
    "chemprop-cgr-bald",
    "chemprop-cgr-kb",
)
V3_METHOD = "intelligent-v3"
METHODS = (*BASELINE_METHODS, V3_METHOD)
LABELS = {
    "neves-regression-rbmal": "BEE / RBMAL",
    "minot-regression-bald": "XGBoost / continuous BALD",
    "chemprop-cgr-bald": "Chemprop CGR / continuous BALD",
    "chemprop-cgr-kb": "Chemprop CGR / grouped KB",
    V3_METHOD: "RxnResid / intelligent sampling v3",
}
COLORS = ("#9473B4", "#7884B4", "#6193A3", "#C58964", "#008775")
CHECKPOINT_FIELDS = ("method", "seed", "round_index", "cost", "mae", "rmse", "n_gt")
CURVE_FIELDS = ("method", "cost", "mean_mae", "sd_mae", "n_seeds")
CAPTION = (
    "GT prediction MAE versus cumulative chemistry CPU cost for four literature-inspired "
    "regression baselines and intelligent sampling v3. Each method has five executed seeds; "
    "curves show the arithmetic mean and sample SD at the latest affordable observed "
    "checkpoint within the five seeds' common support. No interpolation, best-checkpoint "
    "selection, or extrapolation is used. The baselines use RitS zero-shot labels; v3 uses "
    "DPA-finetuned RitS labels and a different learner, so this is a comparison of combined "
    "methods rather than an acquisition-only ablation. Chemistry CPU cost includes recorded "
    "initialization, failures, and retries, but excludes SAR and agent overhead. GT overlaps "
    "acquired substrates and is not an unseen-substrate holdout. The grouped-KB baseline "
    "does not exhaust its pool; its curve ends at its last observed checkpoint."
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _check_baseline(package: Path) -> tuple[list[dict], str]:
    manifest = json.loads((package / "manifest.json").read_text())
    for name in ("data/checkpoints.csv", "data/evaluation.csv", "figure-config.json"):
        if _sha(package / name) != manifest["files"][name]:
            raise ValueError(f"Baseline package file changed: {name}")
    config = json.loads((package / "figure-config.json").read_text())
    if tuple(config["variants"][:-1]) != BASELINE_METHODS:
        raise ValueError("Unexpected baseline methods or order")
    gt_hash = _sha(package / "data/evaluation.csv")
    rows = []
    for source in _read_csv(package / "data/checkpoints.csv"):
        if source["variant"] not in BASELINE_METHODS:
            continue
        if source["space"] != "rits-zero-shot-da" or int(source["n_gt"]) != 2968:
            raise ValueError("Baseline evaluation or candidate space changed")
        rows.append({
            "method": source["variant"], "seed": int(source["seed"]),
            "round_index": int(source["round_index"]), "cost": float(source["cost"]),
            "mae": float(source["mae"]), "rmse": float(source["rmse"]),
            "n_gt": int(source["n_gt"]),
        })
    _check_coverage(rows, BASELINE_METHODS)
    return rows, gt_hash


def _check_coverage(rows: list[dict], methods: tuple[str, ...]) -> None:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["seed"])].append(row)
    if set(groups) != {(method, seed) for method in methods for seed in range(5)}:
        raise ValueError("Expected five seeds for each method")
    for key, local in groups.items():
        local.sort(key=lambda row: row["round_index"])
        if [row["round_index"] for row in local] != list(range(40)):
            raise ValueError(f"Incomplete trajectory: {key}")
        costs = np.array([row["cost"] for row in local], dtype=float)
        errors = np.array([row["mae"] for row in local], dtype=float)
        if not (np.isfinite(costs).all() and (np.diff(costs) > 0).all()
                and np.isfinite(errors).all() and (errors > 0).all()):
            raise ValueError(f"Invalid cost or MAE trajectory: {key}")


def _read_record(connection: sqlite3.Connection, path: str) -> tuple[bytes, dict]:
    result = connection.execute(
        "SELECT b.data FROM entries AS e JOIN blobs AS b ON e.sha256 = b.sha256 "
        "WHERE e.path = ? AND e.kind = 'file'", (path,)
    ).fetchone()
    if result is None:
        raise ValueError(f"Missing v3 evaluation: {path}")
    raw = zlib.decompress(result[0])
    return raw, json.loads(raw)


def _read_v3(run: Path, report_path: Path, gt_hash: str) -> list[dict]:
    report = json.loads(report_path.read_text())
    if report["status"] != "all-five-seeds-complete" or report["verified_evaluations"] != 400:
        raise ValueError("v3 comparison does not certify all five complete seeds")
    evidence = {(item["seed"], item["round_index"]): item["summary_sha256"]
                for item in report["evidence"] if item["method"] == "v3"}
    if len(evidence) != 200:
        raise ValueError("Expected 200 v3 evidence bindings")
    rows = []
    for seed in range(5):
        db = run / f"seed-{seed:02d}" / "records.sqlite"
        with sqlite3.connect(db) as connection:
            for round_index in range(40):
                raw, item = _read_record(connection, f"round-{round_index:04d}/evaluation-summary.json")
                if hashlib.sha256(raw).hexdigest() != evidence[(seed, round_index)]:
                    raise ValueError(f"v3 evidence changed: seed {seed}, round {round_index}")
                if (item["ground_truth_sha256"] != gt_hash or item["n"] != 2968
                        or item["role"] != "evaluation-only" or item["seed"] != seed
                        or item["round_index"] != round_index):
                    raise ValueError(f"v3 GT or checkpoint identity mismatch: seed {seed}, round {round_index}")
                rows.append({
                    "method": V3_METHOD, "seed": seed, "round_index": round_index,
                    "cost": float(item["cumulative_sampling_cost_core_hours"]),
                    "mae": float(item["mae"]), "rmse": float(item["rmse"]),
                    "n_gt": int(item["n"]),
                })
    _check_coverage(rows, (V3_METHOD,))
    endpoints = [next(row["mae"] for row in rows if row["seed"] == seed
                      and row["round_index"] == 39) for seed in range(5)]
    expected = report["summaries"]["v3"]["endpoint_mae_by_seed"]
    if not np.allclose(endpoints, expected, atol=1e-12, rtol=0):
        raise ValueError("v3 endpoint differs from the audited comparison")
    return rows


def _aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["seed"])].append(row)
    result = []
    for method in METHODS:
        series = [sorted(groups[(method, seed)], key=lambda row: row["round_index"])
                  for seed in range(5)]
        costs = [np.array([round(row["cost"], 6) for row in local]) for local in series]
        lower, upper = max(a[0] for a in costs), min(a[-1] for a in costs)
        if lower > upper:
            raise ValueError(f"No shared five-seed cost support for {method}")
        grid = sorted({float(x) for a in costs for x in a if lower <= x <= upper})
        for budget in grid:
            values = [local[int(np.searchsorted(a, budget, side="right")) - 1]["mae"]
                      for local, a in zip(series, costs, strict=True)]
            result.append({
                "method": method, "cost": budget, "mean_mae": float(np.mean(values)),
                "sd_mae": float(np.std(values, ddof=1)), "n_seeds": 5,
            })
    return result


def _draw(curves: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9, "axes.linewidth": .7,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    fig.subplots_adjust(left=.07, right=.985, top=.80, bottom=.29, wspace=.19)
    for ax in axes:
        for method, color in zip(METHODS, COLORS, strict=True):
            local = [row for row in curves if row["method"] == method]
            x = np.array([row["cost"] / 1000 for row in local])
            y = np.array([row["mean_mae"] for row in local])
            sd = np.array([row["sd_mae"] for row in local])
            if (y - sd <= 0).any() or (y + sd > 9).any():
                raise ValueError(f"Figure bounds clip {method}")
            ax.step(x, y, where="post", color=color, lw=2 if method == V3_METHOD else 1.3,
                    label=LABELS[method])
            ax.fill_between(x, y - sd, y + sd, step="post", color=color, alpha=.13, lw=0)
            ax.plot(x[-1], y[-1], "o", color=color, ms=3)
        ax.axhline(1, color="#8E949D", lw=.8, ls=(0, (4, 4)), zorder=0)
        ax.set(xlim=(0, 315), xlabel="Cumulative chemistry CPU cost (1,000 core-hours)",
               ylabel="GT MAE (kcal/mol)")
        ax.set_xticks(np.arange(0, 301, 50))
    axes[0].set(yscale="log", ylim=(.2, 9))
    axes[0].yaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4, 8]))
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[1].set(ylim=(0, 9), yticks=[0, 1, 2, 4, 6, 8])
    axes[0].set_title("a  Logarithmic error axis", loc="left", fontsize=11)
    axes[1].set_title("b  Linear error axis", loc="left", fontsize=11)
    fig.text(.07, .94, "GT error versus sampling cost", fontsize=15, weight="bold")
    fig.text(.07, .88, "Five seeds per method · mean ± sample SD · observed checkpoints only",
             color="#555B63")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.52, .12), ncol=3, fontsize=8.3, handlelength=2.8)
    fig.text(.07, .055,
             "Baselines: RitS zero-shot labels; intelligent v3: DPA-finetuned labels. "
             "Combined-method comparison, not an acquisition-only ablation.",
             fontsize=7.7, color="#555B63")
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf", "tiff"):
        options = {"pil_kwargs": {"compression": "tiff_lzw"}} if extension == "tiff" else {}
        fig.savefig(output / f"gt-error-cost-v3-four-baselines.{extension}",
                    dpi=600, facecolor="white", **options)
    plt.close(fig)


def build(baseline: Path, v3_run: Path, v3_report: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError("Result package output must be new")
    base_rows, gt_hash = _check_baseline(baseline)
    rows = base_rows + _read_v3(v3_run, v3_report, gt_hash)
    _check_coverage(rows, METHODS)
    curves = _aggregate(rows)
    output.mkdir(parents=True)
    (output / "data").mkdir()
    _write_csv(output / "data/checkpoints.csv", CHECKPOINT_FIELDS, rows)
    _write_csv(output / "data/curve-data.csv", CURVE_FIELDS, curves)
    (output / "caption.txt").write_text(CAPTION + "\n")
    (output / "README.md").write_text(
        "# Intelligent v3 and four regression baselines\n\n"
        "This package contains 1,000 observed GT evaluation checkpoints: five seeds and "
        "40 rounds for each of five methods. The figure uses the published five-seed "
        "latest-affordable-checkpoint aggregation. See `caption.txt` for interpretation "
        "limits. `data/checkpoints.csv` and `data/curve-data.csv` support independent "
        "numerical inspection; `plot.py` redraws the figure without original run records.\n\n"
        "Redraw with `python plot.py render --package . --out-dir /path/to/new-figures` "
        "using NumPy and Matplotlib.\n")
    (output / "sources.json").write_text(json.dumps({
        "baseline_report": str(baseline.resolve()), "v3_run": str(v3_run.resolve()),
        "v3_comparison": str(v3_report.resolve()), "gt_evaluation_sha256": gt_hash,
        "baseline_checkpoints_sha256": _sha(baseline / "data/checkpoints.csv"),
        "v3_comparison_sha256": _sha(v3_report),
    }, indent=2) + "\n")
    shutil.copy2(Path(__file__), output / "plot.py")
    _draw(curves, output / "figures")
    verify(output)


def verify(package: Path) -> list[dict]:
    rows = _read_csv(package / "data/checkpoints.csv")
    numeric = ("seed", "round_index", "cost", "mae", "rmse", "n_gt")
    parsed = [{key: (float(value) if key in ("cost", "mae", "rmse") else
                     int(value) if key in numeric else value)
               for key, value in row.items()} for row in rows]
    _check_coverage(parsed, METHODS)
    if len(parsed) != 1000 or any(row["n_gt"] != 2968 for row in parsed):
        raise ValueError("Expected 1,000 checkpoints on 2,968 GT paths")
    actual = _aggregate(parsed)
    saved = _read_csv(package / "data/curve-data.csv")
    if len(actual) != len(saved):
        raise ValueError("Curve-data coverage mismatch")
    for left, right in zip(actual, saved, strict=True):
        if (left["method"] != right["method"] or int(right["n_seeds"]) != 5
                or any(not np.isclose(left[key], float(right[key]), rtol=0, atol=1e-11)
                       for key in ("cost", "mean_mae", "sd_mae"))):
            raise ValueError("Curve-data values differ from observed checkpoints")
    return actual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    builder = subparsers.add_parser("build")
    builder.add_argument("--baseline-report", type=Path, required=True)
    builder.add_argument("--v3-run", type=Path, required=True)
    builder.add_argument("--v3-comparison", type=Path, required=True)
    builder.add_argument("--out-dir", type=Path, required=True)
    renderer = subparsers.add_parser("render")
    renderer.add_argument("--package", type=Path, required=True)
    renderer.add_argument("--out-dir", type=Path, required=True)
    checker = subparsers.add_parser("verify")
    checker.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.baseline_report, args.v3_run, args.v3_comparison, args.out_dir)
        print(json.dumps({"status": "published", "package": str(args.out_dir)}))
    elif args.command == "render":
        if args.out_dir.exists():
            raise FileExistsError("Figure output must be new")
        _draw(verify(args.package), args.out_dir)
        print(json.dumps({"status": "rendered", "figures": str(args.out_dir)}))
    else:
        curves = verify(args.package)
        print(json.dumps({"status": "verified", "curve_points": len(curves)}))


if __name__ == "__main__":
    main()
