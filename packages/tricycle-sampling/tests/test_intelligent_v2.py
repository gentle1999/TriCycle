"""Policy, leakage, grouped inference and transactional accounting regressions."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from tricycle_core.errors import InvalidRequestError
from tricycle_core.record_ledger import RecordLedger
from tricycle_sampling.v2 import Cost, Observation, Pair, Policy, Snapshot, decide
from tricycle_sampling.v2.contracts import ZERO, MonitorPath, Quote
from tricycle_sampling.v2.estimates import Lookahead, batch_cost, cost_estimate
from tricycle_sampling.v2.session import initialize, propose, settle, status


def policy(**overrides):
    values = dict(
        target_mae=0.2,
        cost_milestone=Cost(10000, 100, 100),
        min_efficiency=0.0001,
        objective="cpu_primary",
        prices=ZERO,
        price_basis="",
        money_unit="USD",
        label_quality="GT",
        target_space_sha256="a" * 64,
        sar_method_sha256="b" * 64,
        calculation_protocol_sha256="1" * 64,
        input_cost_ledger_sha256="2" * 64,
        input_cost_project_id="test-project",
        feature_schema_sha256="c" * 64,
        update_cost=Quote(Cost(3, 0.1, 0), Cost(4, 0.2, 0)),
        decision_cost=Quote(Cost(0.001, 0, 0.001), Cost(0.002, 0, 0.002)),
        prior_success_cost=Cost(1, 0.01, 0),
        prior_failure_cost=Cost(2, 0.02, 0),
        prior_success_probability=0.9,
        prior_log_cost_sd=0.2,
        shrinkage_pairs=2,
        length_scale=0.3,
        learning_rate=0.5,
        gain_interval_floor=0.001,
        monitor_effect_size=2,
        monitor_group_variance=1,
        monitor_alpha=0.05,
        batch_size=2,
        simulation_draws=32,
    )
    values.update(overrides)
    return Policy(**values)


def snapshot(p=None, count=5, monitor_prediction=0):
    p = p or policy()
    return Snapshot(
        "d" * 64,
        p.target_space_sha256,
        p.sar_method_sha256,
        p.calculation_protocol_sha256,
        p.feature_schema_sha256,
        p.label_quality,
        tuple(Pair(f"p{i}", (i / max(count, 1),), "r", 2, 0, 0.1, 0.01) for i in range(count)),
        tuple(MonitorPath(f"m{i}", f"m{i}-0", (i / 2,), 1, monitor_prediction) for i in range(2)),
    )


def charge(identifier, kind, cpu, pair_id="", gpu=0, money=0):
    return {
        "charge_id": identifier,
        "kind": kind,
        "cost": asdict(Cost(cpu, gpu, money)),
        "pair_id": pair_id,
    }


def initial(p=None, s=None):
    p = p or policy()
    s = s or snapshot(p)
    return {
        "roles": {
            "sampling_pairs": [pair.pair_id for pair in s.candidates],
            "monitor_pairs": sorted({r.pair_id for r in s.monitor}),
            "final_test_pairs": ["final-never-read"],
        },
        "history": [],
        "charges": [
            charge("m-" + v, "monitor_labels", 1, v) for v in sorted({r.pair_id for r in s.monitor})
        ],
        "snapshot": asdict(s),
    }


def observed(decision, before, *, timing="complete", valid=2):
    after = copy.deepcopy(before)
    ids = decision["selected_ids"]
    pairs = [v for v in before["candidates"] if v["pair_id"] in ids]
    after["candidates"] = [v for v in after["candidates"] if v["pair_id"] not in ids]
    if ids and valid:
        after["model_sha256"] = (
            __import__("hashlib").sha256(str(decision["round"]).encode()).hexdigest()
        )
        for path in after["monitor"]:
            path["prediction"] = 0.3
    return {
        "round": decision["round"],
        "action_sha256": decision["action_sha256"],
        "observations": [
            {"pair": v, "cost": asdict(Cost(1, 0, 0)), "valid_paths": valid, "timing": timing}
            for v in pairs
        ],
        "charges": [charge(f"sample-{v}", "sampling", 1, v) for v in ids]
        + [
            charge("gain-" + str(decision["round"]), "gain_estimation", 0.01),
            charge("agent-" + str(decision["round"]), "agent_call", 0),
        ]
        + ([charge("update-" + str(decision["round"]), "sar_update", 1)] if ids else []),
        "snapshot": after,
        "agent_review": "No discretionary override.",
        "update_status": ("completed" if valid else "skipped_no_labels")
        if ids
        else "not_requested",
    }


def test_required_goals_prices_and_strict_oracle_boundary():
    with pytest.raises(InvalidRequestError):
        Policy.read({})
    with pytest.raises(InvalidRequestError):
        policy(objective="priced")
    assert (
        policy(objective="priced", prices=Cost(2, 8, 1), price_basis="Frozen tariff").scalar(
            Cost(1, 2, 3)
        )
        == 21
    )
    for field in ("actual_cost", "target", "optimization_success", "gt_mae"):
        candidate = asdict(snapshot().candidates[0])
        candidate[field] = 100000
        with pytest.raises(InvalidRequestError):
            Pair.read(candidate)
    with pytest.raises(InvalidRequestError):
        policy(min_efficiency=float("nan"))
    with pytest.raises(InvalidRequestError):
        policy(batch_size=0)


def test_pair_cost_mixture_failure_retry_trusted_timing_and_novelty():
    p = policy()
    candidate = snapshot(p).candidates[0]
    cheap_success = Observation(candidate, Cost(1, 0.1, 0), 1, "complete")
    expensive_failure = Observation(candidate, Cost(100, 2, 0), 0, "complete")
    known = cost_estimate(candidate, (cheap_success,) * 10, p)
    mixed = cost_estimate(candidate, (cheap_success, expensive_failure) * 5, p)
    assert mixed.quote.mean.cpu_core_hours > known.quote.mean.cpu_core_hours
    assert mixed.success_probability < known.success_probability
    assert mixed.label_fraction < 1
    censored = cost_estimate(
        candidate, (Observation(candidate, Cost(100, 0, 0), 0, "right_censored"),), p
    )
    reported = cost_estimate(
        candidate, (Observation(candidate, Cost(100, 0, 0), 0, "complete"),), p
    )
    assert censored == reported
    assert censored.success_probability < p.prior_success_probability
    unfamiliar = cost_estimate(replace(candidate, region="new"), (cheap_success,) * 10, p)
    assert unfamiliar.novelty > known.novelty
    assert unfamiliar.success_log[0][1] > known.success_log[0][1]


def test_gain_is_signed_failure_aware_and_not_uncertainty_ranking():
    p = policy()
    s = snapshot(p, monitor_prediction=1)
    estimates = {v.pair_id: cost_estimate(v, (), p) for v in s.candidates}
    gain = Lookahead(s, estimates, p, []).gain([s.candidates[0]], review=True)
    assert gain.mean < 0  # noise worsens an already accurate monitor; never truncate to zero
    s = snapshot(p)
    low_noise = Lookahead(s, estimates, p, []).gain([s.candidates[0]], review=True)
    noisy_pair = replace(s.candidates[0], aleatoric_sd=100)
    noisy = replace(s, candidates=(noisy_pair,))
    assert Lookahead(noisy, estimates, p, []).gain([noisy_pair], review=True).mean < low_noise.mean
    failed = {k: replace(v, success_probability=0) for k, v in estimates.items()}
    assert Lookahead(s, failed, p, []).gain([s.candidates[0]], review=True).mean == 0


def test_redundancy_and_complete_action_cost():
    p = policy()
    s = snapshot(p)
    first = s.candidates[0]
    second = replace(first, pair_id="duplicate-structure")
    s = replace(s, candidates=(first, second))
    costs = {v.pair_id: cost_estimate(v, (), p) for v in s.candidates}
    model = Lookahead(s, costs, p, [])
    one = model.gain([first], review=False).mean
    both = model.gain([first, second], review=False).mean
    assert 0 < both < 2 * one
    quote = batch_cost([first, second], costs, p)
    assert (
        quote.mean
        == costs[first.pair_id].quote.mean
        + costs[second.pair_id].quote.mean
        + p.update_cost.mean
        + p.decision_cost.mean
    )
    assert quote.upper.gpu_hours >= quote.mean.gpu_hours


def test_session_idempotency_full_receipts_and_target_isolation(tmp_path):
    p = policy()
    source = initial(p)
    run = tmp_path / "v2"
    initialize(run, p, source)
    decision = propose(run, source["snapshot"])
    assert propose(run, source["snapshot"]) == decision
    outcome = observed(decision, source["snapshot"])
    bad = copy.deepcopy(outcome)
    bad["charges"] = [c for c in bad["charges"] if c["kind"] != "sampling"]
    with pytest.raises(InvalidRequestError):
        settle(run, bad)
    result = settle(run, outcome)
    assert result["pending"] is None and result["status"] == "ready"
    assert len(result["history"]) == len(decision["selected_ids"])
    assert result["spent"]["cpu_core_hours"] == pytest.approx(
        2 + len(decision["selected_ids"]) + 1.01
    )
    assert result["feedback"][0]["observed_gain"] == pytest.approx(0.3)
    assert settle(run, outcome) == result
    bad = copy.deepcopy(outcome)
    bad["agent_review"] = "Change objective"
    with pytest.raises(InvalidRequestError):
        settle(run, bad)
    leaked = copy.deepcopy(outcome["snapshot"])
    leaked["monitor"][0]["target"] = 1000
    with pytest.raises(InvalidRequestError):
        propose(run, leaked)
    ledger = RecordLedger(run / "records.sqlite")
    assert ledger.verify()["entries"] > 0


def test_role_overlap_unpaid_monitor_and_quality_rejected(tmp_path):
    p = policy()
    source = initial(p)
    source["roles"]["final_test_pairs"].append("p0")
    with pytest.raises(InvalidRequestError):
        initialize(tmp_path / "bad1", p, source)
    source = initial(p)
    source["charges"] = []
    with pytest.raises(InvalidRequestError):
        initialize(tmp_path / "bad2", p, source)
    source = initial(p)
    source["snapshot"]["label_quality"] = "DPA"
    with pytest.raises(InvalidRequestError):
        initialize(tmp_path / "bad3", p, source)


def test_real_overspend_is_retained_and_stops_not_clamped(tmp_path):
    p = policy()
    source = initial(p)
    run = tmp_path / "overspend"
    initialize(run, p, source)
    decision = propose(run, source["snapshot"])
    outcome = observed(decision, source["snapshot"])
    outcome["charges"].append(charge("unexpected-overhead", "agent_call", 20000))
    result = settle(run, outcome)
    assert result["status"] == "ready"
    assert result["spent"]["cpu_core_hours"] > p.cost_milestone.cpu_core_hours


def test_cli_is_local_only_and_policy_cannot_change(tmp_path, capsys):
    from tricycle_agent.cli import main
    from tricycle_core.toml import dump_toml

    p = policy()
    config = tmp_path / "policy.toml"
    dump_toml(config, asdict(p))
    data = tmp_path / "initial.json"
    data.write_text(json.dumps(initial(p)))
    run = tmp_path / "cli"
    assert (
        main(
            [
                "intelligent-sampling-v2",
                "init",
                "--run-dir",
                str(run),
                "--policy",
                str(config),
                "--input",
                str(data),
            ]
        )
        == 0
    )
    assert status(run)["status"] == "ready"
    assert main(["intelligent-sampling-v2", "status", "--run-dir", str(run)]) == 0
    assert "ready" in capsys.readouterr().out


def test_incomplete_timing_is_trusted_in_selection_and_settlement(tmp_path):
    p = policy()
    s = snapshot(p)
    old = replace(s.candidates[0], pair_id="already-revealed")
    reported = Observation(old, Cost(3, 0.01, 0), 2, "complete")
    incomplete = replace(reported, timing="missing")
    a = decide(p, s, (reported,), ZERO, [])
    b = decide(p, s, (incomplete,), ZERO, [])
    assert a["action"] == b["action"] == "sample"
    assert a["selected_ids"] == b["selected_ids"]
    assert a["cost_estimates"] == b["cost_estimates"]
    source = initial(p, s)
    run = tmp_path / "trusted"
    initialize(run, p, source)
    decision = propose(run, source["snapshot"])
    result = settle(run, observed(decision, source["snapshot"], timing="missing"))
    assert result["status"] == "ready"
    assert len(result["feedback"]) == 1
    assert result["spent"]["cpu_core_hours"] == pytest.approx(3.01 + len(decision["selected_ids"]))


def test_actual_ledger_reveal_is_post_selection_and_input_pair_scoped(tmp_path):
    import hashlib

    from tricycle_sampling.v2.receipts import revealed_cpu_costs

    data = tmp_path / "requested-pair-costs.csv"
    data.write_text(
        "project_id,pair_id,requested_total_core_hours,requested_cost_status\n"
        + "".join(f"test-project,p{i},{i + 10},incomplete\n" for i in range(5))
        + "different-project,p0,999999,complete\n"
    )
    p = policy(input_cost_ledger_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    source = initial(p)
    run = tmp_path / "ledger"
    initialize(run, p, source)
    with pytest.raises(InvalidRequestError):
        revealed_cpu_costs(run, data)
    action = propose(run, source["snapshot"])
    costs = revealed_cpu_costs(run, data)
    assert set(costs) == set(action["selected_ids"])
    assert costs == {v: int(v[1:]) + 10 for v in action["selected_ids"]}
    assert len(costs) < 5


def test_failed_update_blocks_sampling_and_recovery_keeps_all_costs(tmp_path):
    from tricycle_sampling.v2 import recover_update

    p = policy()
    source = initial(p)
    run = tmp_path / "recovery"
    initialize(run, p, source)
    action = propose(run, source["snapshot"])
    failed = observed(action, source["snapshot"])
    failed["update_status"] = "failed"
    failed["snapshot"]["model_sha256"] = source["snapshot"]["model_sha256"]
    failed["snapshot"]["monitor"] = copy.deepcopy(source["snapshot"]["monitor"])
    state = settle(run, failed)
    assert state["status"] == "update_failed" and not state["model_ready"]
    with pytest.raises(InvalidRequestError):
        propose(run, failed["snapshot"])
    after = copy.deepcopy(failed["snapshot"])
    after["model_sha256"] = "3" * 64
    for row in after["monitor"]:
        row["prediction"] = 0.4
    receipt = {
        "failed_round": action["round"],
        "sar_receipt_sha256": "4" * 64,
        "snapshot": after,
        "charges": [
            charge("retry-model", "sar_update", 2),
            charge("retry-gain", "gain_estimation", 0.1),
            charge("retry-agent", "agent_call", 0),
        ],
    }
    state = recover_update(run, receipt)
    assert state["status"] == "ready" and state["model_ready"]
    assert state["feedback"][-1]["observed_gain"] == pytest.approx(0.4)
    assert state["spent"]["cpu_core_hours"] == pytest.approx(
        2 + len(action["selected_ids"]) + 1.01 + 2.1
    )
    assert recover_update(run, receipt) == state


def test_decision_time_limit_and_zero_agent_receipt_are_enforced(tmp_path):
    tiny = policy(max_decision_seconds=1e-15)
    assert decide(tiny, snapshot(tiny), (), ZERO, [])["action"] == "sample"
    p = policy()
    source = initial(p)
    run = tmp_path / "overhead"
    initialize(run, p, source)
    action = propose(run, source["snapshot"])
    result = observed(action, source["snapshot"])
    result["charges"] = [c for c in result["charges"] if c["kind"] != "agent_call"]
    with pytest.raises(InvalidRequestError):
        settle(run, result)


def test_synthetic_policy_example_is_valid_and_not_bound_to_real_data():
    import tomllib

    root = Path(__file__).resolve().parents[3]
    example = Policy.read(
        tomllib.loads((root / "configs/intelligent-sampling-v2.example.toml").read_text())
    )
    assert example.input_cost_project_id == "synthetic-example"
    assert example.monitor_min_groups > 8


@pytest.mark.parametrize("batch_size", [1, 2, 4, 40])
def test_full_pool_progress_despite_targets_cost_milestones_and_negative_gains(
    tmp_path, batch_size
):
    p = policy(
        batch_size=batch_size, target_mae=10, cost_milestone=Cost(0.001, 0, 0), min_efficiency=100
    )
    source = initial(p)
    run = tmp_path / "complete"
    initialize(run, p, source)
    current = source["snapshot"]
    seen = set()
    for _ in range((5 + batch_size - 1) // batch_size):
        action = propose(run, current)
        assert action["action"] == "sample"
        assert action["target_milestone_reached"]
        assert action["cost_milestone_reached"]
        assert len(action["selected_ids"]) == min(batch_size, 5 - len(seen))
        assert not seen.intersection(action["selected_ids"])
        seen.update(action["selected_ids"])
        outcome = observed(action, current)
        state = settle(run, outcome)
        current = outcome["snapshot"]
    assert state["status"] == "completed"
    assert seen == set(source["roles"]["sampling_pairs"])
    assert (
        decide(
            p,
            Snapshot.read(current),
            tuple(Observation.read(o) for o in state["history"]),
            Cost.read(state["spent"]),
            state["feedback"],
        )["action"]
        == "completed"
    )


def test_miscalibration_sparse_monitor_and_no_monitor_still_select():
    p = policy()
    s = snapshot(p)
    feedback = [
        {
            "batch_size": 1,
            "actual_cost": 100,
            "predicted_cost": 1,
            "upper_cost": 2,
            "observed_gain": -1,
            "predicted_gain": 1,
        }
    ] * 3
    for monitor in [s.monitor, s.monitor[:1], ()]:
        action = decide(p, replace(s, monitor=monitor), (), ZERO, feedback)
        assert action["action"] == "sample"
        assert len(action["selected_ids"]) == p.batch_size
    action = decide(p, s, (), ZERO, feedback)
    assert action["gain"]["mean"] < 0  # signed, not clipped to justify progress


def test_high_gain_can_beat_cheaper_candidate():
    p = policy(batch_size=1, length_scale=0.1, min_feedback_rounds=1, monitor_effect_size=0.1)
    s = snapshot(p, count=2)
    s = replace(s, monitor=tuple(replace(m, features=(0.0,)) for m in s.monitor))
    history = (
        Observation(replace(s.candidates[0], pair_id="old-expensive"), Cost(8, 0, 0), 2),
        Observation(replace(s.candidates[1], pair_id="old-cheap"), Cost(0.1, 0, 0), 2),
    )
    action = decide(p, s, history, ZERO, [])
    assert action["selected_ids"] == ["p0"]
    assert (
        action["cost_estimates"]["p0"]["quote"]["mean"]["cpu_core_hours"]
        > action["cost_estimates"]["p1"]["quote"]["mean"]["cpu_core_hours"]
    )


def test_one_failed_monitor_cannot_shrink_a_fixed_batch():
    p = policy(batch_size=4, monitor_effect_size=0.05, monitor_group_variance=0.01)
    s = snapshot(p)
    monitor = tuple(
        MonitorPath(f"m{i}", f"m{i}-0", (i / p.monitor_min_groups,), 1, 0)
        for i in range(p.monitor_min_groups - 1)
    )
    feedback = [
        {
            "batch_size": 1,
            "actual_cost": 1,
            "predicted_cost": 1,
            "upper_cost": 2,
            "observed_gain": 0.1,
            "predicted_gain": 0.1,
        }
    ] * 3
    action = decide(p, replace(s, monitor=monitor), (), ZERO, feedback)
    assert action["calibration"]["reliable"]
    assert not action["monitor_precision_sufficient"]
    assert len(action["selected_ids"]) == p.batch_size


@pytest.mark.parametrize("value", [0, -1, True, 2.0, "40", None])
def test_fixed_batch_requires_a_positive_integer(value):
    with pytest.raises(InvalidRequestError, match="batch_size"):
        policy(batch_size=value)


def test_fixed_batch_policy_roundtrip_and_obsolete_fields_rejected():
    raw = asdict(policy(batch_size=7))
    assert Policy.read(json.loads(json.dumps(raw))).batch_size == 7
    del raw["batch_size"]
    assert Policy.read(raw).batch_size == 40
    for name, value in [("batch_sizes", [1, 2, 40]), ("max_unreliable_batch", 2)]:
        with pytest.raises(InvalidRequestError, match="unknown fields"):
            Policy.read({**raw, name: value})


@pytest.mark.parametrize("count,batch_size", [(7, 4), (5, 40), (8, 3)])
def test_expired_search_fills_batch_and_reviews_only_full_proposals(count, batch_size):
    p = policy(batch_size=batch_size, proposal_pool_size=1, max_decision_seconds=1e-15)
    s = snapshot(p, count=count)
    a = decide(p, s, (), ZERO, [])
    b = decide(p, replace(s, candidates=tuple(reversed(s.candidates))), (), ZERO, [])
    expected = min(batch_size, count)
    assert a["selected_ids"] == b["selected_ids"]
    assert len(a["selected_ids"]) == len(set(a["selected_ids"])) == expected
    assert a["configured_batch_size"] == batch_size
    assert a["required_batch_size"] == expected
    assert a["decision_time_cap_reached"]
    assert a["rank_fill_count"] == expected - 1
    assert a["alternatives"] and all(r["reviewed"] for r in a["alternatives"])
    assert all(len(r["ids"]) == expected for r in a["alternatives"] + a["fast_proposals"])


def test_default_40_is_not_reduced_by_cold_start_or_target_proximity():
    p = policy(batch_size=40, target_mae=1, max_decision_seconds=1e-15)
    action = decide(p, snapshot(p, count=45), (), ZERO, [])
    assert action["calibration"]["cold_start"]
    assert action["target_milestone_reached"]
    assert len(action["selected_ids"]) == 40


def test_negative_marginals_are_reported_without_shrinking():
    p = policy(batch_size=4)
    action = decide(p, snapshot(p, monitor_prediction=1), (), ZERO, [])
    assert len(action["selected_ids"]) == 4
    assert action["gain"]["mean"] < 0
    assert any(r["marginals_below_landmark"] for r in action["alternatives"])


def test_session_rejects_underfilled_controller_action(tmp_path, monkeypatch):
    from tricycle_sampling.v2 import session

    p = policy(batch_size=4)
    source = initial(p)
    run = tmp_path / "underfilled"
    initialize(run, p, source)
    real_decide = session.decide

    def underfill(*args, **kwargs):
        decision = real_decide(*args, **kwargs)
        decision["selected_ids"] = decision["selected_ids"][:1]
        return decision

    monkeypatch.setattr(session, "decide", underfill)
    with pytest.raises(InvalidRequestError, match="fixed pair batch"):
        propose(run, source["snapshot"])
    assert status(run)["pending"] is None
