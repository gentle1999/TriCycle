"""Prepare staged PBS rescues from rejected substrate frequency calculations.

The source Gaussian records remain untouched. Each selected conformer yields
two 0.1 Å displacements along its first imaginary normal mode. The existing
staged Gaussian/ORCA workers retain the original route and acceptance gates.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from . import substrate_qm_staged as staged
from .substrate_qm import _atomic_json, _sha256
from .substrate_qm_recovery import _mode_geometry


def prepare(
    run_dir: Path,
    source_stage: Path,
    candidate_csv: Path,
    source_label: str,
    identities: list[str],
) -> dict:
    if (run_dir / "request.json").exists():
        raise ValueError("rescue run is already prepared")
    source_request = staged._request(source_stage)
    rows = list(csv.DictReader(candidate_csv.open()))
    chosen = [row for row in rows if row["source"] == source_label
              and row["identity"] in identities]
    if len(chosen) != len(identities) or len({r["identity"] for r in chosen}) != len(chosen):
        raise ValueError("candidate identities are missing or duplicated")
    cases = []
    for row in chosen:
        identity = row["identity"]
        source_dir = source_stage / "results" / identity
        sampling_path = source_dir / "sampling.json"
        gaussian_path = source_dir / f"{row['representative_conformer']}.gaussian.json"
        log_path = source_dir / f"{row['representative_conformer']}.log"
        sampling = json.loads(sampling_path.read_text())
        gaussian = json.loads(gaussian_path.read_text())
        if not sampling.get("complete") or not gaussian.get("complete"):
            raise ValueError(f"source attempt is incomplete: {identity}")
        if gaussian.get("outcome") != "rejected" or gaussian.get("reason") != "imaginary or zero vibrational frequency":
            raise ValueError(f"source attempt is not a frequency rejection: {identity}")
        if _sha256(log_path) != gaussian["log_sha256"]:
            raise ValueError(f"source Gaussian log changed: {identity}")
        if any(json.loads(p.read_text()).get("outcome") == "accepted"
               for p in source_dir.glob("*.gaussian.json")):
            raise ValueError(f"source already has an accepted Gaussian conformer: {identity}")
        coordinates = sampling["conformers"][gaussian["conformer"]]["coordinates"]
        guesses = _mode_geometry(log_path.read_text(errors="replace"), len(coordinates), 0.1)
        index = gaussian["index"]
        cases.append({"identity": identity, "index": index, "source_sampling": str(sampling_path),
                      "source_gaussian": str(gaussian_path), "source_log": str(log_path),
                      "source_log_sha256": gaussian["log_sha256"],
                      "source_minimum_frequency_cm-1": row["representative_lowest_frequency_cm_minus_1"],
                      "charge": sampling["charge"], "multiplicity": sampling["multiplicity"],
                      "guesses": guesses, "name": row["representative_conformer"]})
    indices = [case["index"] for case in cases]
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate source indices")
    staged.prepare(run_dir, Path(source_request["original_dir"]), indices)
    for case in cases:
        destination = run_dir / "results" / case["identity"]
        destination.mkdir(parents=True, exist_ok=True)
        _atomic_json(destination / "sampling.json", {
            "index": case["index"], "identity": case["identity"], "complete": True,
            "charge": case["charge"], "multiplicity": case["multiplicity"],
            "conformers": [
                {"name": f"{case['name']}-mode-{direction}", "coordinates": geometry}
                for direction, geometry in zip(("plus", "minus"), case["guesses"], strict=True)
            ],
        })
    provenance = [{key: value for key, value in case.items() if key not in {"guesses"}}
                  for case in cases]
    _atomic_json(run_dir / "rescue-provenance.json", {
        "source_stage": str(source_stage), "candidate_csv": str(candidate_csv),
        "candidate_csv_sha256": _sha256(candidate_csv),
        "displacement_angstrom": 0.1, "cases": provenance,
    })
    return {"run_dir": str(run_dir), "substrates": len(cases), "gaussian_tasks": 2 * len(cases)}


def watch(run_dir: Path) -> dict:
    """Advance only after all Gaussian attempts in this rescue run are recorded."""
    staged._request(run_dir)
    mapping = json.loads((run_dir / "tasks/gaussian-000.json").read_text())
    missing = []
    for item in mapping:
        destination = staged._destination(run_dir, staged._request(run_dir), item["index"])
        sampling = json.loads((destination / "sampling.json").read_text())
        name = sampling["conformers"][item["conformer"]]["name"]
        path = destination / f"{name}.gaussian.json"
        if not path.exists() or not json.loads(path.read_text()).get("complete"):
            missing.append(name)
    if missing:
        return {"run_dir": str(run_dir), "stage": "gaussian", "missing": len(missing)}
    receipt = staged.advance_orca(run_dir, 0)
    if "orca_array" not in receipt:
        result = {"run_dir": str(run_dir), "complete": True, "accepted_orca": 0,
                  "accepted_gaussian": 0}
    else:
        orca_map = json.loads((run_dir / "tasks/orca-000.json").read_text())
        accepted = 0
        unfinished = 0
        request = staged._request(run_dir)
        for item in orca_map:
            destination = staged._destination(run_dir, request, item["index"])
            sampling = json.loads((destination / "sampling.json").read_text())
            name = sampling["conformers"][item["conformer"]]["name"]
            path = destination / f"{name}.orca.json"
            if not path.exists():
                unfinished += 1
                continue
            status = json.loads(path.read_text())
            unfinished += not status.get("complete", False)
            accepted += status.get("complete") and status.get("outcome") == "accepted"
        result = {"run_dir": str(run_dir), "complete": unfinished == 0,
                  "accepted_orca": accepted, "accepted_gaussian": receipt["accepted_count"],
                  "unfinished_orca": unfinished}
    _atomic_json(run_dir / "rescue-status.json", result)
    return result


def prepare_remaining(root: Path, source_stage: Path, source_label: str) -> dict:
    if any(not (root / f"smoke-{role}" / "rescue-status.json").exists()
           for role in ("old", "new")):
        return {"stage": "smoke_incomplete"}
    smoke = [json.loads((root / f"smoke-{role}" / "rescue-status.json").read_text())
             for role in ("old", "new")]
    if not all(status["complete"] for status in smoke):
        return {"stage": "smoke_incomplete"}
    if sum(status["accepted_orca"] for status in smoke) == 0:
        return {"stage": "smoke_failed"}
    rows = list(csv.DictReader((root / "candidates.csv").open()))
    smoke_ids = {
        case["identity"]
        for role in ("old", "new")
        for case in json.loads((root / f"smoke-{role}" / "rescue-provenance.json").read_text())["cases"]
    }
    remaining = [row["identity"] for row in rows
                 if row["source"] == source_label and row["identity"] not in smoke_ids]
    run_dir = root / f"batch-{source_label}"
    if not (run_dir / "request.json").exists():
        run_dir.mkdir(exist_ok=True)
        if not (run_dir / "source").exists():
            (run_dir / "source").symlink_to(root / f"source-{source_label}", target_is_directory=True)
        prepare(run_dir, source_stage, root / "candidates.csv", source_label, remaining)
    if not (run_dir / "gaussian-submission.json").exists():
        receipt = staged.advance_gaussian(run_dir)
        for item in receipt["chunks"]:
            subprocess.run(["qhold", item["orca_gate"]], check=True)
    else:
        receipt = json.loads((run_dir / "gaussian-submission.json").read_text())
    return {"stage": "batch_submitted", "run_dir": str(run_dir),
            "gaussian_tasks": receipt["task_count"], "receipt": receipt}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("run_dir", type=Path)
    prep.add_argument("source_stage", type=Path)
    prep.add_argument("candidate_csv", type=Path)
    prep.add_argument("source_label", choices=("old", "new"))
    prep.add_argument("identities", nargs="+")
    sub.add_parser("watch").add_argument("run_dir", type=Path)
    remaining = sub.add_parser("prepare-remaining")
    remaining.add_argument("root", type=Path)
    remaining.add_argument("source_stage", type=Path)
    remaining.add_argument("source_label", choices=("old", "new"))
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.run_dir, args.source_stage, args.candidate_csv,
                         args.source_label, args.identities)
    elif args.command == "watch":
        result = watch(args.run_dir)
    else:
        result = prepare_remaining(args.root, args.source_stage, args.source_label)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
