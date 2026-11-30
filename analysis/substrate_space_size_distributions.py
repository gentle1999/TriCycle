"""Summarize screened ene/diene atom counts and visualize heavy-atom cutoffs."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

CUTOFFS = tuple(range(12, 35, 2))
ROLES = ("ene", "diene")
COLORS = {"ene": "#4D8EAC", "diene": "#B56E4E"}


def weighted_quantile(counts: dict[int, int], fraction: float) -> int:
    target = fraction * sum(counts.values())
    cumulative = 0
    for value, count in sorted(counts.items()):
        cumulative += count
        if cumulative >= target:
            return value
    raise ValueError("empty histogram")


def collect(database: Path, out: Path) -> None:
    from rdkit import Chem

    out.mkdir(parents=True, exist_ok=True)
    joint: Counter[tuple[str, int, int]] = Counter()
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for role, smiles in connection.execute(
            "SELECT role, isomeric_smiles FROM molecules"
        ):
            if role not in ROLES:
                raise ValueError(f"unexpected substrate role: {role}")
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise ValueError(f"invalid classified SMILES: {smiles}")
            heavy = molecule.GetNumHeavyAtoms()
            all_atoms = Chem.AddHs(molecule).GetNumAtoms()
            joint[(role, heavy, all_atoms)] += 1
    finally:
        connection.close()
    with (out / "screened-substrate-joint-atom-histogram.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("role", "heavy_atoms", "all_atoms", "count"))
        for (role, heavy, all_atoms), count in sorted(joint.items()):
            writer.writerow((role, heavy, all_atoms, count))
    totals = {role: sum(n for (r, _, _), n in joint.items() if r == role) for role in ROLES}
    (out / "screened-substrate-atom-scan.json").write_text(
        json.dumps({
            "source_database": str(database),
            "population": "complete classified stereoisomer stock before P95 truncation",
            "atom_count_method": "RDKit MolFromSmiles, GetNumHeavyAtoms, AddHs.GetNumAtoms",
            "total_by_role": totals,
            "cutoffs": CUTOFFS,
        }, indent=2) + "\n"
    )


def render(histogram: Path, out: Path) -> None:
    import matplotlib as mpl
    import matplotlib.patheffects as path_effects
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import PowerNorm
    from scipy.ndimage import gaussian_filter1d

    out.mkdir(parents=True, exist_ok=True)
    joint: Counter[tuple[str, int, int]] = Counter()
    with histogram.open(newline="") as handle:
        for row in csv.DictReader(handle):
            joint[(row["role"], int(row["heavy_atoms"]), int(row["all_atoms"]))] += int(
                row["count"]
            )
    totals = {role: sum(n for (r, _, _), n in joint.items() if r == role) for role in ROLES}
    marginal: dict[str, dict[str, Counter[int]]] = {
        role: {"heavy": Counter(), "all": Counter()} for role in ROLES
    }
    conditional: dict[str, dict[int, dict[str, Counter[int]]]] = {
        role: {} for role in ROLES
    }
    for role in ROLES:
        for cap in CUTOFFS:
            conditional[role][cap] = {"heavy": Counter(), "all": Counter()}
    for (role, heavy, all_atoms), count in joint.items():
        marginal[role]["heavy"][heavy] += count
        marginal[role]["all"][all_atoms] += count
        for cap in CUTOFFS:
            if heavy <= cap:
                conditional[role][cap]["heavy"][heavy] += count
                conditional[role][cap]["all"][all_atoms] += count
    with (out / "screened-substrate-cutoff-summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "role", "heavy_atom_cap", "retained", "retained_percent",
            "heavy_median", "heavy_p90", "all_atom_median", "all_atom_p90",
        ))
        for role in ROLES:
            for cap in CUTOFFS:
                data = conditional[role][cap]
                retained = sum(data["heavy"].values())
                writer.writerow((
                    role, cap, retained, 100 * retained / totals[role],
                    weighted_quantile(data["heavy"], .5),
                    weighted_quantile(data["heavy"], .9),
                    weighted_quantile(data["all"], .5),
                    weighted_quantile(data["all"], .9),
                ))

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "svg.fonttype": "none", "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for i, role in enumerate(ROLES):
        for j, metric in enumerate(("heavy", "all")):
            ax = axes[i, j]
            hist = marginal[role][metric]
            x = np.arange(min(hist), max(hist) + 1)
            shares = np.asarray([100 * hist.get(int(n), 0) / totals[role] for n in x])
            ax.bar(x, shares, width=.92, color=COLORS[role], alpha=.86)
            median = weighted_quantile(hist, .5)
            p95 = weighted_quantile(hist, .95)
            ax.axvline(median, color="#18243A", lw=1.4, label=f"Median {median}")
            ax.axvline(p95, color="#C64F43", lw=1.4, ls="--", label=f"P95 {p95}")
            ax.set_ylim(0, shares.max() * 1.15)
            ax.set_xlim(x.min() - 1, x.max() + 1)
            ax.set_title(f"{role.capitalize()} · {totals[role]:,} screened stereoisomers")
            ax.set_xlabel("Heavy atoms" if metric == "heavy" else "All atoms, including H")
            ax.set_ylabel("Molecule share per count (%)")
            ax.legend(loc="upper right", frameon=False, fontsize=8)
            ax.grid(axis="y", alpha=.18)
    fig.suptitle("Size distributions of the complete chemically screened stock", fontsize=15)
    fig.savefig(out / "screened-substrate-atom-distributions.png", dpi=220)
    fig.savefig(out / "screened-substrate-atom-distributions.svg")
    plt.close(fig)

    fig, axes = plt.subplots(
        3, 2, figsize=(13, 10.5), layout="constrained",
        gridspec_kw={"height_ratios": [1.0, 2.2, 2.2]},
    )
    for j, role in enumerate(ROLES):
        retained = np.asarray([
            100 * sum(conditional[role][cap]["heavy"].values()) / totals[role]
            for cap in CUTOFFS
        ])
        top = axes[0, j]
        top.plot(CUTOFFS, retained, marker="o", color=COLORS[role], lw=2)
        top.axvline(20, ls=":", color="#64748B")
        top.set(xlim=(11, 35), ylim=(0, 101), xticks=CUTOFFS,
                title=f"{role.capitalize()} retained stock", xlabel="Heavy-atom cap",
                ylabel="Retained from full stock (%)")
        top.grid(axis="y", alpha=.18)
        for i, metric in enumerate(("heavy", "all"), start=1):
            ax = axes[i, j]
            source = marginal[role][metric]
            minimum = min(source)
            maximum = max(
                max(conditional[role][cap][metric]) for cap in CUTOFFS
            )
            atom_counts = np.arange(minimum, maximum + 1)
            distributions = [source] + [conditional[role][cap][metric] for cap in CUTOFFS]
            matrix = np.asarray([
                [100 * hist.get(int(n), 0) / sum(hist.values()) for n in atom_counts]
                for hist in distributions
            ])
            image = ax.imshow(
                matrix, aspect="auto", interpolation="nearest", origin="upper",
                cmap="YlGnBu", norm=PowerNorm(gamma=.65, vmin=0, vmax=matrix.max()),
                extent=(minimum - .5, maximum + .5, len(distributions) - .5, -.5),
            )
            ax.set_yticks(np.arange(len(distributions)),
                          ["Full"] + [f"≤{cap}" for cap in CUTOFFS])
            ax.set_xlabel("Heavy atoms" if metric == "heavy" else "All atoms, including H")
            ax.set_ylabel("Heavy-atom cap")
            ax.set_title(f"{role.capitalize()} conditional {metric}-atom distribution")
            fig.colorbar(image, ax=ax, label="Share within retained stock (%)", shrink=.82)
    fig.suptitle("How heavy-atom cutoffs change the screened stock", fontsize=15)
    fig.savefig(out / "screened-substrate-cutoff-distributions.png", dpi=220)
    fig.savefig(out / "screened-substrate-cutoff-distributions.svg")
    plt.close(fig)

    # Each slice is a conditional Gaussian-kernel smoothed count histogram.
    # The heavy-atom slice is clipped and renormalized at its exact cutoff.
    def density_slices(role: str, metric: str):
        series = [conditional[role][cap][metric] for cap in CUTOFFS]
        lo = min(min(hist) for hist in series) - 4
        hi = max(max(hist) for hist in series) + 4
        bins = np.arange(lo, hi + 1)
        dense = np.arange(lo, hi + .001, .2)
        bandwidth = 1.0 if metric == "heavy" else 1.5
        slices = []
        for cap, hist in zip(CUTOFFS, series, strict=True):
            weights = np.asarray([hist.get(int(value), 0) for value in bins], dtype=float)
            weights /= weights.sum()
            smoothed = gaussian_filter1d(weights, bandwidth, mode="constant")
            if metric == "heavy":
                smoothed[bins > cap] = 0
            smoothed /= smoothed.sum()
            x = dense[dense <= cap] if metric == "heavy" else dense
            slices.append((cap, x, 100 * np.interp(x, bins, smoothed)))
        return lo, hi, slices

    fig = plt.figure(figsize=(16, 10.5))
    fig.subplots_adjust(left=.015, right=.985, bottom=.025, top=.93,
                        wspace=.02, hspace=.03)
    for i, role in enumerate(ROLES):
        for j, metric in enumerate(("heavy", "all")):
            ax = fig.add_subplot(2, 2, 2 * i + j + 1, projection="3d")
            lo, hi, slices = density_slices(role, metric)
            color_map = mpl.colormaps["Blues" if role == "ene" else "Oranges"]
            for index, (cap, x, density) in enumerate(slices):
                color = color_map(.84 - .49 * index / (len(CUTOFFS) - 1))
                vertices = [(float(x[0]), 0.0)] + list(zip(x, density, strict=True))
                vertices.append((float(x[-1]), 0.0))
                polygon = PolyCollection([vertices], facecolor=color, edgecolor="white",
                                         linewidth=.5, alpha=.35)
                ax.add_collection3d(polygon, zs=cap, zdir="y")
                ax.plot(x, np.full_like(x, cap), density, color="white", lw=1.1)
            peak = max(float(density.max()) for _, _, density in slices)
            ax.set(xlim=(lo, hi), ylim=(11, 35), zlim=(0, peak * 1.13),
                   yticks=CUTOFFS,
                   xlabel="Heavy atoms" if metric == "heavy" else "All atoms, including H",
                   ylabel="Heavy-atom cap", zlabel="Density (% per atom)")
            ax.set_title(f"{role.capitalize()} · {'heavy' if metric == 'heavy' else 'all'} atoms",
                         pad=2, fontsize=12)
            ax.view_init(elev=26, azim=-62, roll=0)
            ax.set_proj_type("ortho")
            ax.set_box_aspect((1.55, 1.2, .75))
            ax.tick_params(labelsize=7, pad=1)
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.grid(alpha=.13)
    fig.suptitle("Screened substrate sizes under every heavy-atom cutoff (12–34)", fontsize=17)
    fig.savefig(out / "screened-substrate-cutoff-3d-kde.png", dpi=220)
    fig.savefig(out / "screened-substrate-cutoff-3d-kde.svg")
    plt.close(fig)

    ridge_peak = max(
        max(hist.values())
        for role in ROLES
        for cap in CUTOFFS
        for hist in conditional[role][cap].values()
    )
    def draw_ridgeline(caps: tuple[int, ...], *, shared_scale: bool,
                       filename: str, title: str, height: float) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, height), layout="constrained")
        for i, role in enumerate(ROLES):
            for j, metric in enumerate(("heavy", "all")):
                ax = axes[i, j]
                histograms = [conditional[role][cap][metric] for cap in caps]
                panel_peak = max(max(hist.values()) for hist in histograms)
                scale = ridge_peak if shared_scale else panel_peak
                slices = []
                for hist in histograms:
                    bins = np.arange(min(hist), max(hist) + 1)
                    counts = np.asarray([hist.get(int(value), 0) for value in bins],
                                        dtype=float)
                    edges = np.arange(bins[0] - .5, bins[-1] + 1.5)
                    slices.append((edges, counts))
                color_map = mpl.colormaps["Blues" if role == "ene" else "Oranges"]
                for index in reversed(range(len(slices))):
                    edges, counts = slices[index]
                    ridge_height = 1.4 * counts / scale
                    color = color_map(.84 - .49 * index / (len(caps) - 1))
                    ax.stairs(index + ridge_height, edges, baseline=index, fill=True,
                              facecolor=color, edgecolor="white", alpha=.9,
                              linewidth=1.1, zorder=len(slices) - index)
                    ax.stairs(index + ridge_height, edges, baseline=None,
                              color="white", linewidth=1.3,
                              path_effects=[path_effects.Stroke(linewidth=2.2,
                                                                foreground=color),
                                            path_effects.Normal()],
                              zorder=len(slices) - index + .1)
                ax.set_xlim(min(edges[0] for edges, _ in slices) - 1,
                            max(edges[-1] for edges, _ in slices) + 1)
                ax.set_ylim(-.25, len(caps) + .5)
                ax.set_yticks(range(len(caps)), [
                    f"≤{cap}  ({sum(conditional[role][cap][metric].values()):,})"
                    for cap in caps
                ])
                ax.set_xlabel("Heavy atoms" if metric == "heavy"
                              else "All atoms, including H")
                ax.set_ylabel("Heavy-atom cap (retained molecules)")
                panel_title = f"{role.capitalize()} · {'heavy' if metric == 'heavy' else 'all'} atoms"
                if not shared_scale:
                    panel_title += f" · peak {panel_peak:,} per bin"
                ax.set_title(panel_title, fontsize=12)
                ax.spines[["left", "bottom"]].set_visible(False)
                ax.tick_params(axis="both", length=0)
                ax.grid(axis="x", alpha=.13)
        fig.suptitle(title, fontsize=15)
        fig.savefig(out / f"{filename}.png", dpi=220)
        fig.savefig(out / f"{filename}.svg")
        plt.close(fig)

    draw_ridgeline(
        CUTOFFS, shared_scale=True,
        filename="screened-substrate-cutoff-ridgeline",
        title="Screened substrate atom-count histograms across all 12 cutoffs\n"
              f"Shared height scale: 1.4 row units = {ridge_peak:,} molecules per bin",
        height=10,
    )
    draw_ridgeline(
        CUTOFFS[:5], shared_scale=False,
        filename="screened-substrate-cutoff-ridgeline-small-caps",
        title="Small-cutoff detail (12–20 heavy atoms) · raw counts, linear panel scales",
        height=7,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("--database", type=Path, required=True)
    collector.add_argument("--out", type=Path, required=True)
    plotter = commands.add_parser("render")
    plotter.add_argument("--histogram", type=Path, required=True)
    plotter.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.database, args.out)
    else:
        render(args.histogram, args.out)


if __name__ == "__main__":
    main()
