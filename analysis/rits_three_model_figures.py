"""Render matched RitS geometry rates by total and heavy atom count."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("zero-shot", "epoch213", "combined-current")
COLORS = ("#66758d", "#dc8b28", "#148a87")
OFFSETS = (-0.24, 0.0, 0.24)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_dimension(
    routes: list[dict[str, str]], summaries: list[dict[str, str]],
    output: Path, *, dimension: str, scope: str, epoch: int,
    training_overlap: int,
) -> None:
    if dimension == "total":
        bins = {int(route["test_index"]): route["atom_bin"] for route in routes}
        xlabel = "Total mapped atoms per reaction"
        stem = "total-atom-generalization"
    elif dimension == "heavy":
        bins = {
            int(route["test_index"]):
            f"{int(route['heavy_atom_count']) // 10 * 10}-"
            f"{int(route['heavy_atom_count']) // 10 * 10 + 9}"
            for route in routes
        }
        xlabel = "Heavy atoms per reaction (H excluded)"
        stem = "heavy-atom-generalization"
    else:
        raise ValueError(dimension)
    by_model = {
        model: {int(row["test_index"]): row for row in summaries if row["model"] == model}
        for model in MODELS
    }
    expected = set(bins)
    if any(set(group) != expected for group in by_model.values()):
        raise ValueError("Each checkpoint must cover exactly the same selected routes")
    labels = sorted(set(bins.values()), key=lambda label: int(label.split("-", 1)[0]))
    source_rows: list[dict[str, object]] = []
    figure, axis = plt.subplots(figsize=(10.8, 5.5), facecolor="white")
    for position, label in enumerate(labels):
        indices = sorted(index for index, category in bins.items() if category == label)
        for index in indices:
            rates = [
                int(by_model[model][index]["geometry_intact"])
                / int(by_model[model][index]["samples"])
                for model in MODELS
            ]
            xs = [position + shift for shift in OFFSETS]
            axis.plot(xs, rates, color="#b8c1c9", linewidth=0.75,
                      alpha=0.52, zorder=1)
            for x, y, color in zip(xs, rates, COLORS, strict=True):
                axis.scatter(x, y, color=color, s=13, alpha=0.58,
                             edgecolors="none", zorder=2)
        for model, shift, color in zip(MODELS, OFFSETS, COLORS, strict=True):
            selected = [by_model[model][index] for index in indices]
            samples = sum(int(row["samples"]) for row in selected)
            intact = sum(int(row["geometry_intact"]) for row in selected)
            mean = statistics.mean(
                int(row["geometry_intact"]) / int(row["samples"])
                for row in selected
            )
            axis.scatter(position + shift, mean, s=95, marker="D",
                         color=color, edgecolor="white", linewidth=0.7,
                         zorder=3)
            source_rows.append({
                "atom_bin": label, "model": model, "pairs": len(indices),
                "samples": samples, "finite": sum(int(row["finite"]) for row in selected),
                "stereo_pass": sum(int(row["stereo_pass"]) for row in selected),
                "geometry_intact": intact, "geometry_intact_fraction": intact / samples,
            })
        axis.text(position, 1.045, str(len(indices)), ha="center", va="bottom",
                  fontsize=8, color="#4a5665")
    legend = ("Zero-shot", "First eight rounds, epoch 213",
              f"DPA + DFT GT, epoch {epoch}")
    for name, color in zip(legend, COLORS, strict=True):
        axis.scatter([], [], color=color, s=55, label=name)
    axis.legend(frameon=False, loc="lower left", ncol=1, fontsize=8)
    axis.set_xlim(-0.55, len(labels) - 0.45)
    axis.set_ylim(-0.025, 1.10)
    axis.set_xticks(range(len(labels)), labels)
    axis.set_ylabel("Fraction with intact raw geometry", fontsize=10)
    axis.set_xlabel(xlabel, fontsize=10)
    axis.set_title(scope, fontsize=12, loc="left", pad=15)
    axis.grid(axis="y", color="#e1e6eb", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8)
    note = (
        f"Same routes and 100 seeds per checkpoint; newest training overlaps "
        f"{training_overlap}/{len(routes)} pairs. "
        "Lines: paired routes; diamonds: bin means; numbers above: pairs."
    )
    figure.text(0.5, 0.055, note, ha="center", fontsize=7.5, color="#4a5665")
    figure.text(0.5, 0.028,
                "Finite coordinates + native stereo + all persistent heavy bonds 0.7–3.0 Å. "
                "No geometry repair or TS optimization.",
                ha="center", fontsize=7.2, color="#4a5665")
    figure.tight_layout(rect=(0.02, 0.12, 1, 1))
    figure.savefig(output / f"{stem}.png", dpi=240)
    figure.savefig(output / f"{stem}.svg")
    figure.savefig(output / f"{stem}.pdf")
    plt.close(figure)
    with (output / f"{stem}-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0]))
        writer.writeheader()
        writer.writerows(source_rows)


def main(root: Path, output: Path, scope: str, epoch: int,
         training_overlap: int) -> None:
    routes = read_csv(root / "selected-routes.csv")
    summaries = read_csv(root / "route-summary.csv")
    if len(set(row["pair_id"] for row in routes)) != len(routes):
        raise ValueError("The selected route list repeats substrate pairs")
    counts = Counter(row["model"] for row in summaries)
    if counts != Counter({model: len(routes) for model in MODELS}):
        raise ValueError(f"Unexpected route summary coverage: {counts}")
    output.mkdir(parents=True, exist_ok=True)
    for dimension in ("total", "heavy"):
        plot_dimension(routes, summaries, output, dimension=dimension,
                       scope=scope, epoch=epoch,
                       training_overlap=training_overlap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--training-overlap", type=int, required=True)
    args = parser.parse_args()
    main(args.root, args.output, args.scope, args.epoch, args.training_overlap)
