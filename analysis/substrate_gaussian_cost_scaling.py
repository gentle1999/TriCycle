"""Collect Gaussian substrate timings and plot observed cost scaling.

Collection uses only the Python standard library so it can run on the HPC login
host. Rendering is an offline analysis step in the local analysis environment.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

ELAPSED = re.compile(
    rb"Elapsed time:\s*(\d+) days\s*(\d+) hours\s*(\d+) minutes\s*([\d.]+) seconds\."
)
CPU = re.compile(
    rb"Job cpu time:\s*(\d+) days\s*(\d+) hours\s*(\d+) minutes\s*([\d.]+) seconds\."
)
NPROC = re.compile(r"^%nprocshared\s*=\s*(\d+)", re.IGNORECASE)
CHARGE = re.compile(r"^\s*[-+]?\d+\s+\d+\s*$")
ELEMENT = re.compile(r"^[A-Z][a-z]?$|^\d{1,3}$")
ROW_FIELDS = (
    "platform", "source", "name", "log_sha256", "log_path", "input_path",
    "atoms", "heavy_atoms", "nproc", "elapsed_seconds", "core_hours",
    "cpu_hours", "elapsed_links", "normal_links", "error_links", "ended",
    "accepted", "minimum_frequency_cm-1", "exclusion_reason",
)


def _seconds(match: re.Match[bytes]) -> float:
    days, hours, minutes, seconds = match.groups()
    return 86400 * int(days) + 3600 * int(hours) + 60 * int(minutes) + float(seconds)


def _input_counts(path: Path) -> tuple[int | None, int | None, int | None]:
    if not path.is_file():
        return None, None, None
    nproc = None
    atoms = heavy = 0
    in_coordinates = False
    try:
        with path.open(errors="replace") as handle:
            for raw in handle:
                line = raw.strip()
                if nproc is None:
                    match = NPROC.match(line)
                    if match:
                        nproc = int(match.group(1))
                if in_coordinates:
                    if not line:
                        break
                    fields = line.split()
                    if not fields or not ELEMENT.fullmatch(fields[0]):
                        break
                    atoms += 1
                    if fields[0].upper() not in {"H", "1"}:
                        heavy += 1
                elif CHARGE.fullmatch(line):
                    in_coordinates = True
    except OSError:
        return None, None, None
    return (atoms or None), (heavy or None), nproc


def _log_evidence(path: Path) -> dict[str, object]:
    data = path.read_bytes()
    elapsed_matches = list(ELAPSED.finditer(data))
    cpu_matches = list(CPU.finditer(data))
    elapsed = sum(_seconds(match) for match in elapsed_matches)
    cpu = sum(_seconds(match) for match in cpu_matches)
    elapsed_links = len(elapsed_matches)
    normal_links = data.count(b"Normal termination of Gaussian")
    error_links = data.count(b"Error termination")
    optimized = b"Optimization completed." in data
    frequencies: list[float] = []
    for raw in re.findall(rb"Frequencies --([^\r\n]+)", data):
        for value in raw.split():
            with contextlib.suppress(ValueError):
                frequencies.append(float(value.replace(b"D", b"E")))
    tail = data[-4096:]
    ended = (
        b"Normal termination of Gaussian" in tail
        or b"Error termination" in tail
    )
    accepted = bool(
        ended and elapsed_links >= 2 and normal_links >= 2
        and error_links == 0 and optimized and frequencies
        and min(frequencies) > 0
    )
    return {
        "log_sha256": hashlib.sha256(data).hexdigest(),
        "elapsed_seconds": elapsed,
        "cpu_hours": cpu / 3600,
        "elapsed_links": elapsed_links,
        "normal_links": normal_links,
        "error_links": error_links,
        "ended": ended,
        "accepted": accepted,
        "minimum_frequency_cm-1": min(frequencies) if frequencies else None,
    }


def collect(platform: str, sources: list[str], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    source_records: list[dict[str, str]] = []

    def scan_one(label: str, log: Path) -> dict[str, object] | None:
        inp = log.with_suffix(".gjf")
        if not inp.is_file():
            return None
        try:
            timing = _log_evidence(log)
        except OSError:
            return {"unreadable": True}
        atoms, heavy, nproc = _input_counts(inp)
        reason = ""
        if not atoms or not heavy or not nproc:
            reason = "input_count_unavailable"
        elif not timing["ended"]:
            reason = "log_incomplete"
        elif not timing["elapsed_links"]:
            reason = "elapsed_time_unavailable"
        return {
            "platform": platform, "source": label, "name": log.stem,
            "log_sha256": timing["log_sha256"], "log_path": str(log),
            "input_path": str(inp), "atoms": atoms, "heavy_atoms": heavy,
            "nproc": nproc, "elapsed_seconds": timing["elapsed_seconds"],
            "core_hours": (nproc * float(timing["elapsed_seconds"]) / 3600)
            if nproc and not reason else "",
            "cpu_hours": timing["cpu_hours"],
            "elapsed_links": timing["elapsed_links"],
            "normal_links": timing["normal_links"],
            "error_links": timing["error_links"],
            "ended": int(bool(timing["ended"])),
            "accepted": int(bool(timing["accepted"])),
            "minimum_frequency_cm-1": timing["minimum_frequency_cm-1"],
            "exclusion_reason": reason,
        }

    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for item in sources:
                label, separator, raw_root = item.partition("=")
                if not separator or not label or not raw_root:
                    raise ValueError(f"expected LABEL=PATH: {item}")
                root = Path(raw_root)
                if not root.is_dir():
                    raise FileNotFoundError(root)
                source_records.append({"label": label, "root": str(root.resolve())})
                for directory, _, names in os.walk(root):
                    logs = [Path(directory) / name for name in sorted(names)
                            if name.endswith(".log") and name != "worker.log"]
                    for row in pool.map(lambda log, label=label: scan_one(label, log), logs):
                        if row is None:
                            counts["missing_gjf"] += 1
                            continue
                        counts["candidate_logs"] += 1
                        if row.get("unreadable"):
                            counts["unreadable_logs"] += 1
                            continue
                        digest = str(row["log_sha256"])
                        if digest in seen:
                            counts["duplicate_log_sha256"] += 1
                            continue
                        seen.add(digest)
                        writer.writerow(row)
                        counts["unique_logs"] += 1
                        reason = str(row["exclusion_reason"])
                        if reason:
                            counts[reason] += 1
                        elif row["accepted"]:
                            counts["accepted_timed"] += 1
                        else:
                            counts["other_timed"] += 1
                    handle.flush()
    manifest = {
        "platform": platform,
        "collected_at_utc": datetime.now(UTC).isoformat(),
        "sources": source_records,
        "counts": dict(counts),
        "method": "requested cores times sum of Gaussian link Elapsed time; deduplicated by log SHA256",
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def render(hpc: Path, bohr: Path, out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter

    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "pdf.fonttype": 42,
    })
    fits: list[dict[str, object]] = []
    for platform, path in (("HPC", hpc), ("Bohr", bohr)):
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        accepted = [
            row for row in rows
            if row["accepted"] == "1" and not row["exclusion_reason"]
            and float(row["core_hours"]) > 0
        ]
        timed = [
            row for row in rows
            if not row["exclusion_reason"] and row["core_hours"]
            and float(row["core_hours"]) > 0
        ]
        if not accepted:
            raise ValueError(f"no accepted timed Gaussian rows in {path}")
        for field, title in (("atoms", "All atoms"), ("heavy_atoms", "Heavy atoms")):
            x = np.asarray([int(row[field]) for row in accepted], dtype=float)
            y = np.asarray([float(row["core_hours"]) for row in accepted])
            if np.unique(x).size < 3:
                raise ValueError(f"insufficient atom-count variation: {platform} {field}")
            slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
            prediction_log = intercept + slope * np.log(x)
            r2 = 1 - np.sum((np.log(y) - prediction_log) ** 2) / np.sum(
                (np.log(y) - np.mean(np.log(y))) ** 2
            )
            groups: dict[int, list[float]] = defaultdict(list)
            for count, hours in zip(x.astype(int), y, strict=True):
                groups[int(count)].append(float(hours))
            all_groups: dict[int, list[float]] = defaultdict(list)
            for row in timed:
                all_groups[int(row[field])].append(float(row["core_hours"]))
            grouped_path = out / f"{platform.lower()}-{field}-grouped.csv"
            with grouped_path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow((field, "accepted_n", "timed_n", "median_accepted_core_hours",
                                 "mean_accepted_core_hours", "p10_accepted_core_hours",
                                 "p90_accepted_core_hours", "sum_accepted_core_hours",
                                 "sum_all_timed_core_hours"))
                for count, all_values in sorted(all_groups.items()):
                    values = groups[count]
                    writer.writerow((count, len(values), len(all_values),
                                     np.median(values) if values else "",
                                     np.mean(values) if values else "",
                                     np.percentile(values, 10) if values else "",
                                     np.percentile(values, 90) if values else "",
                                     np.sum(values), np.sum(all_values)))
            gx = np.asarray([count for count in sorted(groups)
                             if len(groups[count]) >= 10], dtype=float)
            gy = np.asarray([np.median(groups[int(value)]) for value in gx])
            domain = np.geomspace(x.min(), x.max(), 250)
            fit_y = np.exp(intercept) * domain**slope
            fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
            ax.scatter(x, y, s=6, alpha=0.08, color="#64748b", rasterized=True,
                       label="Accepted G16 attempts")
            ax.plot(gx, gy, marker="o", markersize=3, linewidth=1.1,
                    color="#2563a6", label="Median (n ≥ 10 per count)")
            ax.plot(domain, fit_y, linewidth=1.8, color="#d77f24",
                    label="Power-law fit")
            size_symbol = "N" if field == "atoms" else "H"
            ax.set(
                xlabel=title, ylabel="G16 core-hours per attempt",
                title=(f"{platform}: Gaussian cost vs {title.lower()}\n"
                       f"t = {np.exp(intercept):.4g} × {size_symbol}^{slope:.3f} core-h"),
            )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ticks = (10, 20, 30, 50, 70) if field == "atoms" else (
                (2, 3, 5, 10, 20, 30) if platform == "HPC" else (5, 10, 20, 30)
            )
            ax.set_xlim(x.min() * 0.95, x.max() * 1.05)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FixedFormatter([str(tick) for tick in ticks]))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="both", alpha=0.2)
            ax.legend(loc="lower right", fontsize=8)
            stem = f"{platform.lower()}-{field}-core-hours"
            fig.savefig(out / f"{stem}.png", dpi=220)
            fig.savefig(out / f"{stem}.svg")
            plt.close(fig)
            fits.append({
                "platform": platform, "predictor": field, "n": len(x),
                "coefficient": float(np.exp(intercept)), "exponent": float(slope),
                "doubling_factor": float(2**slope),
                "r2_log": float(r2), "x_min": int(x.min()), "x_max": int(x.max()),
                "observed_core_hours": float(y.sum()),
                "all_timed_core_hours": float(sum(float(row["core_hours"]) for row in timed)),
                "excluded_nonaccepted_or_untimed": len(rows) - len(accepted),
                "grouped_csv": grouped_path.name, "figure": f"{stem}.png",
            })
    (out / "fits.json").write_text(json.dumps(fits, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("--platform", required=True, choices=("HPC", "Bohr"))
    collector.add_argument("--source", action="append", required=True)
    collector.add_argument("--out", type=Path, required=True)
    plotter = commands.add_parser("render")
    plotter.add_argument("--hpc", type=Path, required=True)
    plotter.add_argument("--bohr", type=Path, required=True)
    plotter.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.platform, args.source, args.out)
    else:
        render(args.hpc, args.bohr, args.out)


if __name__ == "__main__":
    main()
