"""Summarize the selected substrate and DPA worker snapshots for reporting."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/2026-11-24-campaign-1000-progress"
BASE = ROOT / "reports/2026-11-23-new-substrate-coverage/substrate-status.csv"
HPC = OUT / "hpc-staged-snapshot.json"
BOHR_RUN = Path(
    "/Users/hx_group/runs/2026-11-23/19-50-30.246051+0800/"
    "dpa-ts-1000x1000-production"
)
DPA_STATUS = BOHR_RUN / "status.tsv"
DPA_RECOVERED = OUT / "dpa-recovered-summary.json"


def summarize() -> dict:
    baseline = list(csv.DictReader(BASE.open(newline="")))
    observed = json.loads(HPC.read_text())
    remote = observed["rows"]
    if len(baseline) != 2000:
        raise ValueError("Substrate baseline must contain exactly 2,000 identities")
    stages: Counter[tuple[str, str]] = Counter()
    class_total: dict[str, set[str]] = {"ene": set(), "diene": set()}
    class_accepted: dict[str, set[str]] = {"ene": set(), "diene": set()}
    new_selected: Counter[tuple[str, str]] = Counter()
    rows = []
    for row in baseline:
        reports = remote.get(row["identity"], [])
        if reports:
            signatures = [
                {key: value for key, value in report.items() if key != "source"}
                for report in reports
            ]
            if any(signature != signatures[0] for signature in signatures[1:]):
                raise ValueError(f"Conflicting staged reports for {row['identity']}")
        latest = reports[0] if reports else {}
        complete = row["stage"] in ("accepted_prior", "accepted_new") or (
            latest.get("paired_accepted", 0) > 0
        )
        gaussian = (
            complete
            or row["stage"] == "gaussian_accepted_orca_pending"
            or latest.get("gaussian_accepted", 0) > 0
        )
        state = (
            "gaussian_orca_accepted"
            if complete
            else "gaussian_accepted_orca_pending"
            if gaussian
            else "no_accepted_gaussian"
        )
        stages[row["role"], state] += 1
        class_total[row["role"]].add(row["class_id"])
        if complete:
            class_accepted[row["role"]].add(row["class_id"])
        if row["source"] == "new":
            new_selected[row["role"], state] += 1
        rows.append({
            "role": row["role"],
            "zinc_id": row["zinc_id"],
            "fixed_substrate_id": row["fixed_substrate_id"],
            "identity": row["identity"],
            "class_id": row["class_id"],
            "conformers": row["conformers"],
            "source": row["source"],
            "baseline_stage": row["stage"],
            "latest_stage": state,
            "staged_gaussian_accepted": latest.get("gaussian_accepted", 0),
            "staged_gaussian_rejected": latest.get("gaussian_rejected", 0),
            "staged_orca_accepted": latest.get("orca_accepted", 0),
            "staged_paired_accepted": latest.get("paired_accepted", 0),
        })
    with (OUT / "substrate-status-current.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dpa = list(csv.DictReader(DPA_STATUS.open(newline=""), delimiter="\t"))
    if len(dpa) != 300 or sum(int(row["tasks"]) for row in dpa) != 37429:
        raise ValueError("DPA production assignment no longer reconciles")
    worker_states: Counter[str] = Counter()
    task_states: Counter[str] = Counter()
    for row in dpa:
        worker_states[row["result"]] += 1
        task_states[row["result"]] += int(row["tasks"])
    if sum(task_states.values()) != 37429:
        raise ValueError("DPA task status counts do not reconcile")
    recovered = json.loads(DPA_RECOVERED.read_text())
    if recovered["status_checked_at"] != dpa[0]["checked_at"]:
        raise ValueError("DPA worker status and recovered logs use different snapshots")
    if recovered["completed_worker_tasks"]["assigned"] != task_states["SUCCEEDED"]:
        raise ValueError("recovered task count differs from completed worker assignments")
    return {
        "hpc_snapshot_start_utc": observed["at"],
        "hpc_roots_scanned": observed["roots"],
        "bohr_status_checked_at_utc": dpa[0]["checked_at"],
        "substrates": {
            role: {
                "selected": 1000,
                "gaussian_orca_accepted": stages[role, "gaussian_orca_accepted"],
                "gaussian_accepted_orca_pending": stages[
                    role, "gaussian_accepted_orca_pending"
                ],
                "no_accepted_gaussian": stages[role, "no_accepted_gaussian"],
                "primary_classes": len(class_total[role]),
                "accepted_primary_classes": len(class_accepted[role]),
                "new_selected_accepted": new_selected[
                    role, "gaussian_orca_accepted"
                ],
            }
            for role in ("ene", "diene")
        },
        "dpa": {
            "total_enumerated_routes": 47401,
            "historically_accepted_dpa_optimization": 8165,
            "new_geometry_verified": 37429,
            "new_geometry_failed": 1807,
            "new_production_group": "7613418",
            "new_production_worker_states": dict(worker_states),
            "new_production_assigned_route_states": dict(task_states),
            "new_production_recovered_task_states": recovered["completed_worker_tasks"],
            "recovered_worker_logs": recovered["completed_workers"],
            "full_archives_present": recovered["full_archives_present"],
            "qualification_note": (
                "Worker logs report DPA approximate-geometry generation OK/FAILED counts. "
                "OK needs coordinate and chemistry checks before RitS cold start; "
                "formal DFT TS frequency validation is a separate stage."
            ),
        },
    }


def plot(summary: dict) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    })
    fig = plt.figure(figsize=(7.2, 4.6))
    axes = [fig.add_axes([0.12, 0.68, 0.84, 0.17]), fig.add_axes([0.12, 0.15, 0.84, 0.21])]
    roles = ("ene", "diene")
    substrate_parts = [
        ("gaussian_orca_accepted", "G16 + ORCA accepted", "#4b799c"),
        ("gaussian_accepted_orca_pending", "G16 accepted, ORCA pending", "#d49b5b"),
        ("no_accepted_gaussian", "G16 pending", "#b9b8b5"),
    ]
    for y, role in enumerate(roles):
        left = 0
        for key, label, color in substrate_parts:
            value = summary["substrates"][role][key]
            axes[0].barh(y, value, left=left, color=color, height=0.56, label=label if y == 0 else None)
            if value >= 20:
                axes[0].text(left + value / 2, y, str(value), ha="center", va="center", color="white" if key == "gaussian_orca_accepted" else "black", fontsize=7)
            left += value
    axes[0].set_yticks(range(2), ["Ene", "Diene"])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1000)
    axes[0].set_xlabel("Selected substrates")
    fig.text(0.12, 0.96, "Substrate QM coverage", fontsize=10)
    axes[0].legend(ncol=3, fontsize=6.6, loc="lower left", bbox_to_anchor=(0, 1.02))

    dpa = summary["dpa"]
    recovered = dpa["new_production_recovered_task_states"]
    dpa_parts = [
        ("Prior DPA geometries", dpa["historically_accepted_dpa_optimization"], "#4b799c"),
        ("New DPA run OK", recovered["ok"], "#6f9e86"),
        ("New DPA run failed", recovered["failed"], "#c47f78"),
        ("Completed worker: no final result", recovered["unreported"], "#9d8b8d"),
        ("New worker running", dpa["new_production_assigned_route_states"]["RUNNING"], "#d49b5b"),
        ("New worker queued", dpa["new_production_assigned_route_states"]["PENDING"], "#c7c7c5"),
        ("No verified DPA input", dpa["new_geometry_failed"], "#777f89"),
    ]
    left = 0
    for label, value, color in dpa_parts:
        axes[1].barh(0, value, left=left, color=color, height=0.55, label=label)
        if value > 3500:
            axes[1].text(left + value / 2, 0, f"{value:,}", ha="center", va="center", fontsize=6.5)
        left += value
    if left != dpa["total_enumerated_routes"]:
        raise ValueError("DPA progress categories do not reconcile")
    axes[1].set_yticks([0], ["DPA routes"])
    axes[1].set_xlim(0, left)
    axes[1].set_xlabel("Enumerated reaction routes")
    fig.text(0.12, 0.53, "DPA approximate geometries for RitS cold start", fontsize=10)
    axes[1].legend(ncol=3, fontsize=6.1, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.text(0.12, 0.04, "DPA OK is from recovered worker logs; RitS coordinate and chemistry checks remain.", fontsize=7)
    fig.savefig(OUT / "workflow-progress.png", dpi=240)
    fig.savefig(OUT / "workflow-progress.svg")
    fig.savefig(OUT / "workflow-progress.pdf")
    plt.close(fig)


if __name__ == "__main__":
    summary = summarize()
    (OUT / "progress-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(summary)
