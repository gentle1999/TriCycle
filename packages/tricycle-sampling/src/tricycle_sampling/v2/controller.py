"""Always-progress batch selection for low-cost, low-MAE complete trajectories."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, replace
from typing import Any

from .contracts import (
    SCHEMA,
    STRATEGY,
    Cost,
    Observation,
    Policy,
    Quote,
    Snapshot,
    number,
    record_hash,
    require,
)
from .estimates import (
    Gain,
    Lookahead,
    batch_cost,
    calibration,
    cost_estimate,
    describe_costs,
    similarity,
)


def decide(
    policy: Policy,
    snapshot: Snapshot,
    history: tuple[Observation, ...],
    spent: Cost,
    feedback: list[dict[str, Any]],
    *,
    model_ready: bool = True,
    overhead_history: tuple[Cost, ...] = (),
) -> dict[str, Any]:
    """Maximize estimated batch error reduction per complete incremental cost.

    Greedy proposal search is approximate. Milestones never terminate sampling.
    An execution failure must be recovered, rather than disguised as a decision.
    """
    started, cpu_started = time.monotonic(), time.thread_time()
    snapshot.validate(policy)
    require(model_ready, "Recover the failed SAR update before another acquisition")
    revealed_ids = [o.pair.pair_id for o in history]
    require(len(revealed_ids) == len(set(revealed_ids)), "Duplicate revealed pair evidence")
    require(
        not set(revealed_ids) & {p.pair_id for p in snapshot.candidates},
        "Unrevealed candidates cannot carry actual cost/outcome evidence",
    )
    for row in feedback:
        require(
            type(row["batch_size"]) is int and row["batch_size"] > 0, "Invalid feedback batch size"
        )
        for key in (
            "predicted_gain",
            "observed_gain",
            "actual_cost",
            "predicted_cost",
            "upper_cost",
        ):
            number(row[key], key, 0 if key.endswith("cost") else None)
        require(0 < row["predicted_cost"] <= row["upper_cost"], "Invalid feedback cost forecast")
    diagnostic = calibration(feedback, policy)
    monitor_ready = len({p.pair_id for p in snapshot.monitor}) >= policy.monitor_min_groups
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "strategy": STRATEGY,
        "policy_sha256": record_hash(asdict(policy)),
        "evidence_sha256": record_hash(asdict(snapshot)),
        "model_sha256": snapshot.model_sha256,
        "calibration": diagnostic,
        "selected_ids": [],
        "alternatives": [],
        "monitor_mae": snapshot.mae if snapshot.monitor else None,
        "monitor_precision_sufficient": monitor_ready,
        "target_milestone_reached": bool(snapshot.monitor and snapshot.mae <= policy.target_mae),
        "cost_milestone_reached": not spent.fits(policy.cost_milestone),
        "risk_note": "Gain and cost intervals are model estimates; local efficiency is not a global curve optimum.",
        "timing_policy": "trust_reported",
        "cost_objective": policy.objective,
        "money_unit": policy.money_unit,
        "gain_estimator": "calibrated structural residual-correction surrogate"
        if snapshot.monitor
        else "uncalibrated reducible-uncertainty transfer proxy",
    }

    def finish(action: str, reason: str, **extra: Any) -> dict[str, Any]:
        report.update(action=action, reason=reason, **extra)
        report["decision_seconds"] = time.monotonic() - started
        report["measured_decision_cpu_core_hours"] = (time.thread_time() - cpu_started) / 3600
        return report

    if not snapshot.candidates:
        return finish("completed", "Every sampling pair has been attempted and settled.")
    quote_policy = policy
    if overhead_history:
        recent_overhead = overhead_history[-policy.calibration_window :]
        mean_overhead = Cost(
            *(sum(c.values()[i] for c in recent_overhead) / len(recent_overhead) for i in range(3))
        )
        upper_overhead = Cost(
            *(max(c.values()[i] for c in recent_overhead) * 1.25 for i in range(3))
        )
        quote_policy = replace(policy, update_cost=Quote(mean_overhead, upper_overhead))
    report["update_cost_forecast"] = asdict(quote_policy.update_cost)
    estimates = {p.pair_id: cost_estimate(p, history, policy) for p in snapshot.candidates}
    report["cost_estimates"] = describe_costs(estimates)
    surrogate = Lookahead(snapshot, estimates, policy, feedback) if snapshot.monitor else None
    cap = max(policy.batch_sizes)
    if not diagnostic["reliable"] or not snapshot.monitor:
        cap = min(cap, policy.max_unreliable_batch)
    elif not monitor_ready:
        # A single failed monitor draw must not permanently force tiny batches.
        coverage = len({p.pair_id for p in snapshot.monitor}) / policy.monitor_min_groups
        cap = max(1, int(cap * math.sqrt(coverage)))
    if snapshot.monitor and abs(snapshot.mae - policy.target_mae) <= policy.monitor_effect_size:
        cap = min(cap, policy.max_unreliable_batch)
    sizes = {n for n in policy.batch_sizes if n <= cap}
    report["maximum_batch_size"] = max(sizes)
    by_id = {p.pair_id: p for p in snapshot.candidates}
    generated: dict[tuple[str, ...], dict[str, Any]] = {}
    cache: dict[tuple[tuple[str, ...], bool], Gain] = {}

    def gain(ids: tuple[str, ...], review: bool) -> Gain:
        key = (ids, review)
        if key not in cache:
            if surrogate:
                cache[key] = surrogate.gain([by_id[i] for i in ids], review=review)
            else:
                # Uncalibrated information transfer, never labelled an observed MAE gain.
                mass = 0.0
                for target in snapshot.candidates:
                    remaining = 1.0
                    for identifier in ids:
                        candidate = by_id[identifier]
                        reliability = candidate.epistemic_sd**2 / max(
                            1e-12, candidate.epistemic_sd**2 + candidate.aleatoric_sd**2
                        )
                        remaining *= (
                            1
                            - policy.learning_rate
                            * similarity(candidate.features, target.features, policy.length_scale)
                            * reliability
                            * estimates[identifier].success_probability
                        )
                    mass += target.epistemic_sd * (1 - remaining) * target.path_count
                value = mass / sum(p.path_count for p in snapshot.candidates)
                cache[key] = Gain(
                    value, -value - policy.gain_interval_floor, value + policy.gain_interval_floor
                )
        return cache[key]

    def evaluate(ids: tuple[str, ...], review: bool) -> dict[str, Any]:
        quote = batch_cost([by_id[i] for i in ids], estimates, quote_policy)
        forecast = gain(ids, review)
        cost = policy.scalar(quote.mean)
        marginal = [
            (gain(ids[: i + 1], review).mean - gain(ids[:i], review).mean)
            / max(policy.scalar(estimates[identifier].quote.mean), 1e-12)
            for i, identifier in enumerate(ids)
        ]
        return {
            "ids": list(ids),
            "quote": asdict(quote),
            "gain": asdict(forecast),
            "efficiency": forecast.mean / cost,
            "optimistic_efficiency": forecast.upper / cost,
            "marginal_efficiencies": marginal,
            "reviewed": review,
            "crosses_cost_milestone": not (spent + quote.upper).fits(policy.cost_milestone),
            "decision_fraction_ok": policy.scalar(policy.decision_cost.upper) / cost
            <= policy.decision_fraction,
        }

    # Every candidate receives a fast score. Review and greedy expansion are bounded.
    singles = [evaluate((identifier,), False) for identifier in sorted(by_id)]
    singles.sort(key=lambda r: (-r["efficiency"], r["ids"]))
    generated.update({tuple(r["ids"]): r for r in singles})
    pool = [r["ids"][0] for r in singles[: policy.proposal_pool_size]]
    for start in singles[: min(3, policy.max_review_batches)]:
        chosen = tuple(start["ids"])
        while (
            len(chosen) < min(cap, len(pool))
            and time.monotonic() - started < policy.max_decision_seconds
        ):
            options = []
            for identifier in pool:
                if identifier in chosen:
                    continue
                row = evaluate((*chosen, identifier), False)
                marginal = row["marginal_efficiencies"][-1]
                if marginal >= policy.min_efficiency:
                    options.append((marginal, identifier, row))
            if not options:
                break
            _, identifier, row = min(options, key=lambda v: (-v[0], v[1]))
            chosen = (*chosen, identifier)
            if len(chosen) in sizes:
                generated[chosen] = row
    ranked = sorted(generated.values(), key=lambda r: (-r["efficiency"], len(r["ids"]), r["ids"]))
    shortlist = ranked[: policy.max_review_batches]
    # A calibration action is justified by potential error reduction, not cheapness.
    optimistic = max(singles, key=lambda r: r["optimistic_efficiency"])
    if optimistic not in shortlist and policy.max_review_batches > 1:
        shortlist[-1] = optimistic
    reviewed: list[dict[str, Any]] = []
    for row in shortlist:
        # Always review at least one batch; the cap bounds optional additional work.
        if reviewed and time.monotonic() - started >= policy.max_decision_seconds:
            break
        reviewed.append(evaluate(tuple(row["ids"]), True))
    eligible = [
        r
        for r in reviewed
        if len(r["ids"]) == 1 or all(v >= policy.min_efficiency for v in r["marginal_efficiencies"])
    ]
    if not eligible:
        eligible = [evaluate((ranked[0]["ids"][0],), True)]
        reviewed.extend(eligible)
    winner = min(eligible, key=lambda r: (-r["efficiency"], len(r["ids"]), r["ids"]))
    # Retain signed predictions even late in a full-pool trajectory; never invent a gain.
    report["alternatives"] = reviewed
    report["fast_proposals"] = ranked[: policy.max_review_batches]
    report["fast_candidate_count"] = len(singles)
    report["decision_time_cap_reached"] = time.monotonic() - started >= policy.max_decision_seconds
    return finish(
        "sample",
        "Highest reviewed expected error reduction per complete incremental cost; continue until pool exhaustion, including when predicted gains are low or negative.",
        selected_ids=winner["ids"],
        quote=winner["quote"],
        gain=winner["gain"],
        efficiency=winner["efficiency"],
        update_required=True,
        update_method_sha256=policy.sar_method_sha256,
    )
