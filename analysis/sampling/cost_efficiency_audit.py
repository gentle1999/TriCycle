"""Retrospective cost-efficiency tables from a portable replay publication.

Uses only recorded selections, costs, metrics, and decisions. No model fitting,
counterfactual predictions, or online protocol changes are performed.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import statistics as stats
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(source: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory")
    inputs = [source / "data/checkpoints.csv", source / "data/selections.jsonl",
              source / "decision-records.jsonl.gz"]
    points = read_csv(inputs[0])
    selections = [json.loads(line)["new_ids"] for line in inputs[1].read_text().splitlines()]
    if len(points) != len(selections):
        raise ValueError("Selection/checkpoint alignment mismatch")
    pools = {}
    for space in sorted({p["space"] for p in points}):
        path = source / f"data/accounting-pools/{space}.csv"
        inputs.append(path)
        pools[space] = {r["pair_id"]: r for r in read_csv(path)}
    tracks = defaultdict(list)
    for index, point in enumerate(points):
        for field in ("cost", "mae"):
            point[field] = float(point[field])
            if not math.isfinite(point[field]) or point[field] < 0:
                raise ValueError("Invalid cost/MAE")
        for field in ("seed", "round_index", "sampled_pairs"):
            point[field] = int(point[field])
        point["index"] = index
        tracks[tuple(point[k] for k in ("cohort", "space", "variant", "seed"))].append(point)

    batches = []
    for key, track in tracks.items():
        track.sort(key=lambda p: p["round_index"])
        if [p["round_index"] for p in track] != list(range(40)):
            raise ValueError("Expected complete 40-checkpoint trajectories")
        pool, seen, total = pools[key[1]], set(), 0.0
        costs = {k: float(v["materialized_sampling_cost_core_hours"]) for k, v in pool.items()}
        for point in track:
            ids = selections[point["index"]]
            if len(ids) != 40 or len(set(ids)) != 40 or seen.intersection(ids):
                raise ValueError("Nonunique or non-40-pair acquisition")
            remaining_mean = stats.mean(v for k, v in costs.items() if k not in seen)
            batch_cost = sum(costs[k] for k in ids)
            total += batch_cost
            seen.update(ids)
            if len(seen) != point["sampled_pairs"] or not math.isclose(total, point["cost"], abs_tol=1e-6):
                raise ValueError("Cost/acquisition reconstruction failed")
            r = point["round_index"]
            stage = "initial" if r == 0 else "early:1-9" if r <= 9 else "middle:10-24" if r <= 24 else "late:25-38" if r <= 38 else "final:39"
            batches.append(dict(cohort=key[0], space=key[1], variant=key[2], seed=key[3],
                round_index=r, stage=stage, cost=batch_cost, cumulative_cost=total,
                mae=point["mae"], mae_reduction=track[r-1]["mae"]-point["mae"] if r else "",
                selected_to_remaining_known_cost=batch_cost/40/remaining_mean,
                valid_pairs=sum(pool[k]["has_valid_training_label"].lower() == "true" for k in ids),
                label_rows=sum(int(pool[k]["project_label_row_count"]) for k in ids)))
        if seen != set(pool):
            raise ValueError("Trajectory did not exhaust its pool")

    hits = []
    for key, track in tracks.items():
        for target in (5, 4, 3, 2, 1):
            first = next((p for p in track if p["mae"] <= target), None)
            sustained = next((p for i, p in enumerate(track)
                              if all(q["mae"] <= target for q in track[i:])), None)
            hits.append(dict(cohort=key[0], space=key[1], variant=key[2], seed=key[3], target=target,
                first_cost=first["cost"] if first else "", first_round=first["round_index"] if first else "",
                sustained_cost=sustained["cost"] if sustained else "",
                sustained_round=sustained["round_index"] if sustained else ""))

    thresholds = []
    for cohort in ("english", "chinese"):
        for space in pools:
            for target in (5, 4, 3, 2, 1):
                for metric in ("first_cost", "sustained_cost"):
                    grouped = defaultdict(list)
                    for h in hits:
                        if (h["space"] == space and h["target"] == target
                                and h["cohort"] == (cohort if h["variant"] == "intelligent" else "chinese")
                                and h[metric] != ""):
                            grouped[h["variant"]].append(h)
                    intelligent = grouped["intelligent"]
                    complete = {k: v for k, v in grouped.items() if k != "intelligent" and len(v) == 5}
                    best = min(complete, key=lambda k: stats.mean(h[metric] for h in complete[k])) if complete else ""
                    im = stats.mean(h[metric] for h in intelligent) if len(intelligent) == 5 else None
                    bm = stats.mean(h[metric] for h in complete[best]) if best else None
                    thresholds.append(dict(cohort=cohort, space=space, target=target, metric=metric,
                        n_reached=len(intelligent), intelligent_mean=im, best_baseline=best, baseline_mean=bm,
                        savings_percent=100*(1-im/bm) if im is not None and bm else None))

    stages = []
    groups = defaultdict(list)
    for batch in batches:
        if batch["variant"] == "intelligent":
            groups[(batch["cohort"], batch["space"], batch["stage"])].append(batch)
    for (cohort, space, stage), rows in groups.items():
        changes = [r["mae_reduction"] for r in rows if r["mae_reduction"] != ""]
        spent = sum(r["cost"] for r in rows)
        stages.append(dict(cohort=cohort, space=space, stage=stage, batches=len(rows),
            mean_cost_per_seed=spent/5, mean_batch_cost=spent/len(rows),
            mean_mae_reduction_per_seed=sum(changes)/5 if changes else None,
            mae_reduction_per_10000_hours=sum(changes)/spent*10000 if changes else None,
            regression_batches=sum(v < 0 for v in changes),
            mean_selected_to_remaining_known_cost=stats.mean(r["selected_to_remaining_known_cost"] for r in rows),
            valid_pair_fraction=sum(r["valid_pairs"] for r in rows)/(40*len(rows)),
            training_rows_per_1000_hours=sum(r["label_rows"] for r in rows)/spent*1000))

    budgets = []
    for space, pool in pools.items():
        full = sum(float(v["materialized_sampling_cost_core_hours"]) for v in pool.values())
        for fraction in (.1, .25, .5, .75, .9):
            cost = full*fraction
            means = {}
            for variant in sorted({k[2] for k in tracks}):
                affordable = []
                for seed in range(5):
                    key = ("english" if variant == "intelligent" else "chinese", space, variant, seed)
                    candidates = [p for p in tracks[key] if p["cost"] <= cost]
                    if candidates:
                        affordable.append(candidates[-1]["mae"])
                if len(affordable) == 5:
                    means[variant] = stats.mean(affordable)
            baseline = {k: v for k, v in means.items() if k != "intelligent"}
            best = min(baseline, key=baseline.get) if baseline else ""
            budgets.append(dict(space=space, full_cost_fraction=fraction, budget=cost,
                intelligent_mae=means.get("intelligent"), best_baseline=best, baseline_mae=baseline.get(best),
                difference=means["intelligent"]-baseline[best] if "intelligent" in means and best else None))

    decisions = []
    with gzip.open(inputs[2], "rt") as handle:
        for line in handle:
            record = json.loads(line)
            point = points[record["checkpoint_index"]]
            if point["variant"] != "intelligent":
                continue
            records = record["records"]
            response = json.loads(records["response.json"])
            summary = json.loads(records.get("acquisition-summary.json", "{}"))
            selection = json.loads(records["selection.json"])
            track = tracks[tuple(point[k] for k in ("cohort", "space", "variant", "seed"))]
            following = track[point["round_index"]+1]
            if set(selection["candidate_ids"]) != set(selections[following["index"]]):
                raise ValueError("Recorded decision does not match next acquisition")
            expression = response["expression"]
            decisions.append(dict(cohort=point["cohort"], space=point["space"], seed=point["seed"],
                selected_round=following["round_index"], source=summary.get("decision_source", response.get("decision_source", "unknown")),
                action=response.get("decision_action", ""),
                explicit_uncertainty=bool(re.search(r"uncertainty|variance|std", expression)),
                direct_cost_reference=bool(re.search(r"estimated_cost|estimated_core_hours", expression)),
                expression=expression, cost_expression=response["cost_expression"]))

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("batches", batches), ("threshold-seeds", hits), ("thresholds", thresholds),
                       ("stages", stages), ("matched-budgets", budgets), ("decisions", decisions)]:
        write_csv(output/f"{name}.csv", rows)
    manifest = dict(source=str(source.resolve()), checkpoints=len(points), trajectories=len(tracks),
        decisions=len(decisions), cost_reconstruction="passed", decision_selection_alignment="passed",
        source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        definitions={"cost": "Known pair-attributed CPU core-hours, including initialization/failures/retries; excludes SAR/agent overhead and unavailable timing contributions",
            "sustained": "First recorded checkpoint below target with every later observed checkpoint below target; retrospective only",
            "stages": "Descriptive round bins, not algorithm switches; initial and terminal batches separate",
            "budgets": "Retrospective pool-cost fractions; latest affordable checkpoint, all five seeds, no interpolation",
            "gain": "Observed net MAE reduction per cost; not a causal batch effect",
            "formula_flags": "Lexical presence only; no claim of ranking importance"})
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.source, args.out_dir)
    print(json.dumps({k: result[k] for k in ("checkpoints", "trajectories", "decisions", "cost_reconstruction", "decision_selection_alignment")}))


if __name__ == "__main__":
    main()
