"""Fit and plot completed Bohr substrate ORCA single-point core-hours."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

RUN_TIME = re.compile(
    rb"TOTAL RUN TIME:\s*(\d+) days\s*(\d+) hours\s*(\d+) minutes\s*"
    rb"(\d+) seconds\s*(\d+) msec"
)
HPC_TO_BOHR_ORCA_PER_ATOM_RATIO = 0.04851148 / 0.06402586


def read_attempt(output: Path, root: Path) -> dict[str, object] | None:
    input_path = output.with_suffix(".inp")
    if not input_path.is_file():
        return None
    with output.open("rb") as handle:
        handle.seek(max(0, output.stat().st_size - 8192))
        tail = handle.read()
    if b"ORCA TERMINATED NORMALLY" not in tail:
        return None
    match = RUN_TIME.search(tail)
    if match is None:
        return None
    days, hours, minutes, seconds, milliseconds = (int(v) for v in match.groups())
    elapsed = (
        86400 * days + 3600 * hours + 60 * minutes + seconds
        + milliseconds / 1000
    )
    nproc = None
    atoms = 0
    in_coordinates = False
    for raw in input_path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.lower().startswith("nprocs "):
            nproc = int(line.split()[1])
        if line.startswith("* xyz "):
            in_coordinates = True
            continue
        if in_coordinates:
            if line == "*":
                break
            if line:
                atoms += 1
    if not atoms or not nproc or elapsed <= 0:
        return None
    return {
        "output_path": str(output.relative_to(root)),
        "atoms": atoms,
        "nproc": nproc,
        "elapsed_seconds": elapsed,
        "core_hours": nproc * elapsed / 3600,
    }


def render(downloads: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    out.mkdir(parents=True, exist_ok=True)
    attempts = [
        row for output in sorted(downloads.rglob("*.orcaout"))
        if (row := read_attempt(output, downloads)) is not None
    ]
    if len(attempts) < 3:
        raise ValueError(f"insufficient completed ORCA attempts under {downloads}")
    x = np.asarray([int(row["atoms"]) for row in attempts], dtype=float)
    y = np.asarray([float(row["core_hours"]) for row in attempts])
    if np.unique(x).size < 3:
        raise ValueError("insufficient atom-count variation for ORCA fit")
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    raw_coefficient = float(np.exp(intercept))
    calibrated_coefficient = float(y.sum() / np.sum(x**slope))
    transferred_coefficient = (
        calibrated_coefficient * HPC_TO_BOHR_ORCA_PER_ATOM_RATIO
    )
    log_prediction = intercept + slope * np.log(x)
    r2_log = float(
        1 - np.sum((np.log(y) - log_prediction) ** 2)
        / np.sum((np.log(y) - np.mean(np.log(y))) ** 2)
    )
    with (out / "bohr-orca-attempts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(attempts[0]))
        writer.writeheader()
        writer.writerows(attempts)
    summary = {
        "n": len(attempts),
        "atom_min": int(x.min()),
        "atom_max": int(x.max()),
        "observed_core_hours": float(y.sum()),
        "raw_coefficient": raw_coefficient,
        "arithmetic_calibration": calibrated_coefficient / raw_coefficient,
        "bohr_calibrated_coefficient": calibrated_coefficient,
        "hpc_transferred_coefficient": transferred_coefficient,
        "exponent": float(slope),
        "r2_log": r2_log,
        "transfer_ratio": HPC_TO_BOHR_ORCA_PER_ATOM_RATIO,
        "source_directory": str(downloads),
    }
    (out / "bohr-orca-fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    groups: dict[int, list[float]] = defaultdict(list)
    for atom_count, core_hours in zip(x.astype(int), y, strict=True):
        groups[int(atom_count)].append(float(core_hours))
    group_x = np.asarray([count for count in sorted(groups) if len(groups[count]) >= 10])
    group_y = np.asarray([np.median(groups[int(count)]) for count in group_x])
    domain = np.geomspace(x.min(), x.max(), 250)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(7.2, 5), layout="constrained")
    ax.scatter(x, y, s=7, alpha=0.10, color="#64748b", rasterized=True,
               label="Bohr completed ORCA attempts")
    ax.plot(group_x, group_y, marker="o", markersize=3, linewidth=1.1,
            color="#2563a6", label="Bohr median (n ≥ 10 per count)")
    ax.plot(domain, calibrated_coefficient * domain**slope, linewidth=2,
            color="#d77f24", label="Bohr calibrated power fit")
    ax.plot(domain, transferred_coefficient * domain**slope, linewidth=1.8,
            linestyle="--", color="#c64f43", label="HPC transferred estimate")
    ax.set(xlabel="All atoms, including H", ylabel="ORCA core-hours per attempt",
           title="Substrate ORCA single-point cost vs atom count")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x.min() * 0.95, x.max() * 1.05)
    ticks = (10, 20, 30, 50, 70)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([str(tick) for tick in ticks]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="both", alpha=0.2)
    ax.text(
        0.06, 0.96,
        f"Bohr: t = {calibrated_coefficient:.4g} × N^{slope:.3f} core-h\n"
        f"HPC estimate: t = {transferred_coefficient:.4g} × N^{slope:.3f} core-h",
        transform=ax.transAxes, va="top", ha="left",
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "orca-atoms-core-hours.png", dpi=220)
    fig.savefig(out / "orca-atoms-core-hours.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.downloads, args.out)


if __name__ == "__main__":
    main()
