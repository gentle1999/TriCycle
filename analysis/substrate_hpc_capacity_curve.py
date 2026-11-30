"""Plot a 90-day HPC concurrency requirement against a weekly core-hour quota."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def render(source: Path, output_stem: Path) -> None:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np

    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("concurrency table is empty")

    caps = np.asarray([int(row["heavy_atom_cap"]) for row in rows])
    if not np.all(np.diff(caps) > 0):
        raise ValueError("heavy-atom caps must be strictly increasing")
    days = int(rows[0]["days"])
    cores_per_job = int(rows[0]["cores_per_job"])
    weekly_quota = float(rows[0]["weekly_quota_core_hours"])
    for row in rows:
        if (
            int(row["days"]) != days
            or int(row["cores_per_job"]) != cores_per_job
            or float(row["weekly_quota_core_hours"]) != weekly_quota
        ):
            raise ValueError("planning assumptions differ across cutoffs")
    core_hours = np.asarray([float(row["hpc_total_core_hours"]) for row in rows])
    required_cores = core_hours / (days * 24)
    rounded_cores = [
        int(row["minimum_concurrent_cores_16core_granularity"]) for row in rows
    ]
    if any(
        math.ceil(float(value) / cores_per_job) * cores_per_job != rounded
        for value, rounded in zip(required_cores, rounded_cores, strict=True)
    ):
        raise ValueError("reported core counts disagree with core-hour requirements")
    quota_cores = weekly_quota / (7 * 24)

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "svg.fonttype": "none",
        "axes.spines.top": False,
    })
    fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
    ax.fill_between(caps, quota_cores, required_cores, color="#4C82A4", alpha=.12)
    ax.plot(caps, required_cores, color="#2B7098", linewidth=2.4,
            marker="o", markersize=5.5, label=f"Required in {days} days")
    ax.axhline(quota_cores, color="#B36F40", linewidth=1.8,
               linestyle="--", label="Current weekly quota")
    ax.text(caps.max(), quota_cores + 950,
            f"{weekly_quota / 1_000_000:.2f}M core-h/week ≈ {quota_cores:,.0f} cores",
            ha="right", va="bottom", fontsize=8, color="#925A33")
    for cap, required, rounded in zip(caps, required_cores, rounded_cores, strict=True):
        ax.annotate(f"{rounded:,}", (cap, required), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7)
    ax.set(xlim=(caps.min() - 1, caps.max() + 1),
           ylim=(0, required_cores.max() * 1.13),
           xticks=caps,
           xlabel="Maximum heavy atoms per substrate",
           ylabel="Average concurrent HPC cores (linear scale)")
    ax.grid(axis="y", color="#D8E0E5", linewidth=.6)
    ax.set_axisbelow(True)

    def to_weekly_millions(cores: float) -> float:
        return cores * 7 * 24 / 1_000_000

    def from_weekly_millions(millions: float) -> float:
        return millions * 1_000_000 / (7 * 24)

    right = ax.secondary_yaxis(
        "right", functions=(to_weekly_millions, from_weekly_millions)
    )
    right.set_ylabel("Required core-hours per week (millions)")
    ax.legend(loc="upper left", frameon=False)
    fig.suptitle("HPC capacity needed to finish the full campaign in 90 days",
                 fontsize=14)
    fig.savefig(output_stem.with_suffix(".png"), dpi=240)
    fig.savefig(output_stem.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()
    render(args.source, args.output_stem)


if __name__ == "__main__":
    main()
