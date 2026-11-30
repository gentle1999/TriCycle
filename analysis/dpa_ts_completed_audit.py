"""Audit completed DPA workers from recovered logs and result archives."""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/2026-11-24-campaign-1000-progress"
RECOVERY = Path(
    "/Users/hx_group/runs/2026-11-24/22-45-04.301634+0800/"
    "dpa-ts-completed-download"
)
SOURCE = Path(
    "/Users/hx_group/runs/2026-11-23/19-50-30.246051+0800/"
    "dpa-ts-1000x1000-production"
)
PROGRESS = re.compile(
    r"completed=(\d+) total=(\d+) percent=\d+ ok=(\d+) failed=(\d+) "
    r"active=(\d+) remaining=(\d+)"
)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _archive(worker: str, job_id: str) -> Path | None:
    if worker == "worker-000":
        path = SOURCE / "downloads" / worker / job_id / "out.zip"
        return path if path.is_file() else None
    for part in sorted(RECOVERY.glob("part-*/downloads")):
        matches = list((part / f"{worker}-job-{job_id}").rglob("out.zip"))
        if matches:
            if len(matches) != 1:
                raise ValueError(f"multiple archives for {worker}")
            return matches[0]
    return None


def main() -> None:
    status = {row["worker"]: row for row in _rows(RECOVERY / "source-status.tsv")}
    logs = _rows(RECOVERY / "worker-log-download.tsv")
    completed = {worker for worker, row in status.items() if row["result"] == "SUCCEEDED"}
    if len(logs) != len(completed) or {row["worker"] for row in logs} != completed:
        raise ValueError("log download does not cover all completed workers")
    details = []
    sums: Counter[str] = Counter()
    for log_row in sorted(logs, key=lambda row: row["worker"]):
        worker = log_row["worker"]
        source = status[worker]
        if log_row["status"] != "DOWNLOADED":
            raise ValueError(f"worker log missing: {worker}")
        path = Path(log_row["path"])
        matches = PROGRESS.findall(path.read_text(errors="replace"))
        if not matches:
            raise ValueError(f"worker has no progress record: {worker}")
        completed_count, total, ok, failed, active, remaining = map(int, matches[-1])
        if total != int(source["tasks"]) or completed_count != ok + failed:
            raise ValueError(f"worker progress does not reconcile: {worker}")
        if completed_count + remaining != total or active > remaining:
            raise ValueError(f"worker remaining count does not reconcile: {worker}")
        sums.update({"assigned": total, "reported_complete": completed_count,
                     "ok": ok, "failed": failed, "unreported": remaining})
        archive = _archive(worker, source["job_id"])
        archive_rows = archive_ok = archive_failed = archive_ok_xyz = None
        if archive is not None:
            with ZipFile(archive) as zipped:
                names = set(zipped.namelist())
                summary = list(csv.DictReader(io.StringIO(
                    zipped.read("results/g16-summary.tsv").decode()
                ), delimiter="\t"))
                archive_rows = len(summary)
                archive_ok = sum(row["status"] == "OK" for row in summary)
                archive_failed = sum(row["status"] == "FAILED" for row in summary)
                archive_ok_xyz = sum(
                    row["status"] == "OK" and
                    row["gjf"].removeprefix("./").removesuffix(".gjf") + ".ts.xyz" in names
                    for row in summary
                )
                if archive_rows != archive_ok + archive_failed:
                    raise ValueError(f"unexpected task status in archive: {worker}")
                if archive_ok_xyz != archive_ok:
                    raise ValueError(f"accepted optimization lacks TS geometry: {worker}")
                if archive_rows > total:
                    raise ValueError(f"archive has more tasks than assigned: {worker}")
                if (archive_rows, archive_ok, archive_failed) != (completed_count, ok, failed):
                    raise ValueError(f"archive summary differs from recovered worker log: {worker}")
        details.append({
            "worker": worker, "bohr_id": source["job_id"], "assigned": total,
            "log_complete": completed_count, "log_ok": ok, "log_failed": failed,
            "log_unreported": remaining, "log_active_at_end": active,
            "archive_path": str(archive) if archive else "",
            "archive_summary_rows": archive_rows if archive_rows is not None else "",
            "archive_ok": archive_ok if archive_ok is not None else "",
            "archive_failed": archive_failed if archive_failed is not None else "",
            "archive_ok_with_ts_xyz": archive_ok_xyz if archive_ok_xyz is not None else "",
        })
    if sums["assigned"] != 17321 or sums["reported_complete"] + sums["unreported"] != sums["assigned"]:
        raise ValueError("completed-worker task totals changed")
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "dpa-recovered-worker-audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    summary = {
        "status_checked_at": next(iter(status.values()))["checked_at"],
        "log_snapshot": str(RECOVERY / "worker-log-download.tsv"),
        "completed_workers": len(completed),
        "completed_worker_tasks": dict(sums),
        "unreported_workers": [row["worker"] for row in details if row["log_unreported"]],
        "full_archives_present": sum(bool(row["archive_path"]) for row in details),
        "full_archive_summary_rows": sum(int(row["archive_summary_rows"] or 0) for row in details),
        "full_archive_ok": sum(int(row["archive_ok"] or 0) for row in details),
        "note": "Worker log OK is DPA approximate-geometry execution success. Coordinate and chemistry checks for RitS cold start remain; formal DFT TS frequency validation is separate.",
    }
    (REPORT / "dpa-recovered-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
