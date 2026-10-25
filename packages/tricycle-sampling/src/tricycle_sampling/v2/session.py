"""Transactional local v2 lifecycle, resource settlement for complete-pool trajectories.

No function submits computations. Accepted actions are explicit execution contracts;
caller-owned SAR/platform adapters return bound observations and itemized receipts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tricycle_core.record_ledger import RecordLedger

from .contracts import (
    SCHEMA,
    ZERO,
    Cost,
    Observation,
    Policy,
    Snapshot,
    identity,
    record_hash,
    require,
    sha,
)
from .controller import decide


def source_hashes() -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


def read(ledger: RecordLedger, name: str) -> Any:
    return json.loads(ledger.read(name))


def put(ledger: RecordLedger, name: str, value: Any, *, exclusive: bool = False) -> None:
    ledger.put(
        name, json.dumps(value, sort_keys=True, allow_nan=False).encode(), exclusive=exclusive
    )


def fields(raw: dict[str, Any], expected: set[str], name: str) -> None:
    require(
        isinstance(raw, dict) and set(raw) == expected,
        f"{name}: expected fields {sorted(expected)}",
    )


def _roles(roles: dict[str, Any]) -> None:
    fields(roles, {"sampling_pairs", "monitor_pairs", "final_test_pairs"}, "roles")
    groups = list(roles.values())
    require(all(isinstance(g, list) for g in groups), "Role groups must be lists")
    flattened = [v for group in groups for v in group]
    for v in flattened:
        identity(v, "role pair_id")
    require(len(flattened) == len(set(flattened)), "Data roles must be pair-disjoint")


def _validate_snapshot(
    snapshot: Snapshot,
    policy: Policy,
    roles: dict[str, Any],
    history: list[dict[str, Any]],
    monitor_binding: str | None = None,
    structures: dict[str, str] | None = None,
) -> None:
    snapshot.validate(policy)
    revealed = {o["pair"]["pair_id"] for o in history}
    expected = set(roles["sampling_pairs"]) - revealed
    require(
        {p.pair_id for p in snapshot.candidates} == expected,
        "Candidate space must contain exactly all unrevealed sampling pairs",
    )
    require(
        {p.pair_id for p in snapshot.monitor} == set(roles["monitor_pairs"]),
        "Monitoring group coverage changed",
    )
    if monitor_binding:
        require(
            _monitor_binding(snapshot) == monitor_binding,
            "Monitoring labels, paths or features changed",
        )
    if structures is not None:
        for pair in snapshot.candidates:
            require(
                _structure(asdict(pair)) == structures[pair.pair_id], "Candidate structure changed"
            )


def _monitor_binding(snapshot: Snapshot) -> str:
    return record_hash(
        sorted(
            [{k: v for k, v in asdict(p).items() if k != "prediction"} for p in snapshot.monitor],
            key=lambda p: p["path_id"],
        )
    )


def _structure(pair: dict[str, Any]) -> str:
    return record_hash({k: pair[k] for k in ("pair_id", "features", "region", "path_count")})


def _charges(charges: list[dict[str, Any]], used: list[str]) -> tuple[Cost, list[str]]:
    total = ZERO
    ids = list(used)
    for charge in charges:
        fields(charge, {"charge_id", "kind", "cost", "pair_id"}, "charge")
        identity(charge["charge_id"], "charge_id")
        require(charge["charge_id"] not in ids, "Duplicate cost charge")
        require(
            charge["kind"]
            in {
                "sampling",
                "monitor_labels",
                "sar_update",
                "gain_estimation",
                "agent_call",
            },
            "Unknown cost category",
        )
        require(isinstance(charge["pair_id"], str), "pair_id must be a string")
        pair_cost = charge["kind"] in {"sampling", "monitor_labels"}
        require(
            bool(charge["pair_id"]) == pair_cost, "Only label-acquisition charges have pair IDs"
        )
        cost = Cost.read(charge["cost"])
        total += cost
        ids.append(charge["charge_id"])
    return total, ids


def _pair_charges(charges: list[dict[str, Any]], kind: str) -> dict[str, Cost]:
    result: dict[str, Cost] = {}
    for charge in charges:
        if charge["kind"] == kind:
            require(
                charge["pair_id"] not in result,
                "Charge each substrate pair once, with failures/retries already included",
            )
            result[charge["pair_id"]] = Cost.read(charge["cost"])
    return result


def _kind_cost(charges: list[dict[str, Any]], kind: str) -> Cost:
    total = ZERO
    for charge in charges:
        if charge["kind"] == kind:
            total += Cost.read(charge["cost"])
    return total


def initialize(run_dir: Path, policy: Policy, initial: dict[str, Any]) -> dict[str, Any]:
    fields(initial, {"roles", "history", "charges", "snapshot"}, "initial input")
    roles = initial["roles"]
    _roles(roles)
    history = [asdict(Observation.read(o)) for o in initial["history"]]
    ids = [o["pair"]["pair_id"] for o in history]
    require(
        len(ids) == len(set(ids)) and set(ids) <= set(roles["sampling_pairs"]),
        "Invalid initial revealed pairs",
    )
    snapshot = Snapshot.read(initial["snapshot"])
    _validate_snapshot(snapshot, policy, roles, history)
    total, charge_ids = _charges(initial["charges"], [])
    require(
        set(_pair_charges(initial["charges"], "monitor_labels")) == set(roles["monitor_pairs"]),
        "Every monitoring label pair must have a recorded acquisition cost",
    )
    actual = _pair_charges(initial["charges"], "sampling")
    require(set(actual) == set(ids), "Initial pair charges must exactly match revealed history")
    for observation in history:
        require(
            actual[observation["pair"]["pair_id"]] == Cost.read(observation["cost"]),
            "Initial costs disagree",
        )
    structures = {p.pair_id: _structure(asdict(p)) for p in snapshot.candidates}
    structures.update({o["pair"]["pair_id"]: _structure(o["pair"]) for o in history})
    state = {
        "schema": SCHEMA,
        "status": "ready" if snapshot.candidates else "completed",
        "spent": asdict(total),
        "charge_ids": charge_ids,
        "history": history,
        "feedback": [],
        "update_cost_history": [asdict(_kind_cost(initial["charges"], "sar_update"))],
        "next_round": 0,
        "pending": None,
        "model_sha256": snapshot.model_sha256,
        "model_ready": True,
        "monitor_binding": _monitor_binding(snapshot),
        "structures": structures,
    }
    require(not run_dir.exists() or not any(run_dir.iterdir()), "V2 run directory must be empty")
    ledger = RecordLedger.create(run_dir / "records.sqlite")
    with ledger.transaction():
        put(
            ledger,
            "binding.json",
            {"policy": asdict(policy), "roles": roles, "source_hashes": source_hashes()},
            exclusive=True,
        )
        put(ledger, "initial.json", initial, exclusive=True)
        put(ledger, "state.json", state, exclusive=True)
    return read(ledger, "state.json")


def _open(run_dir: Path) -> tuple[RecordLedger, Policy, dict[str, Any]]:
    ledger = RecordLedger(run_dir / "records.sqlite")
    binding = read(ledger, "binding.json")
    require(
        binding["source_hashes"] == source_hashes(),
        "V2 implementation changed; do not rewrite a frozen run",
    )
    return ledger, Policy.read(binding["policy"]), binding["roles"]


def propose(run_dir: Path, evidence: dict[str, Any]) -> dict[str, Any]:
    ledger, policy, roles = _open(run_dir)
    snapshot = Snapshot.read(evidence)
    with ledger.transaction():
        state = read(ledger, "state.json")
        if state["pending"] is not None:
            pending = read(ledger, f"round-{state['pending']}.json")
            require(
                pending["evidence_sha256"] == record_hash(asdict(snapshot)),
                "A different action is awaiting settlement",
            )
            return pending
        require(
            state["status"] == "ready",
            "Run must be ready; recover failed updates before acquisition",
        )
        require(snapshot.model_sha256 == state["model_sha256"], "Unrecorded model update")
        _validate_snapshot(
            snapshot, policy, roles, state["history"], state["monitor_binding"], state["structures"]
        )
        decision = decide(
            policy,
            snapshot,
            tuple(Observation.read(o) for o in state["history"]),
            Cost.read(state["spent"]),
            state["feedback"],
            model_ready=state["model_ready"],
            overhead_history=tuple(Cost.read(c) for c in state["update_cost_history"]),
        )
        require(
            len(decision["selected_ids"])
            == len(set(decision["selected_ids"]))
            == min(policy.batch_size, len(snapshot.candidates)),
            "Acquisition must fill the fixed pair batch (except the final pool remainder)",
        )
        decision["release_monitor_labels"] = len(decision["selected_ids"]) == len(
            snapshot.candidates
        ) and bool(roles["monitor_pairs"])
        decision["round"] = state["next_round"]
        decision["action_sha256"] = record_hash(decision)
        ledger.mkdir(f"evidence-{state['next_round']}")
        put(ledger, f"evidence-{state['next_round']}/snapshot.json", evidence, exclusive=True)
        put(ledger, f"round-{state['next_round']}.json", decision, exclusive=True)
        state.update(
            status="awaiting_observation",
            pending=state["next_round"],
            next_round=state["next_round"] + 1,
        )
        put(ledger, "state.json", state)
        return read(ledger, f"round-{decision['round']}.json")


def settle(run_dir: Path, outcome: dict[str, Any]) -> dict[str, Any]:
    """Settle the selected batch and all overhead exactly once."""
    fields(
        outcome,
        {
            "round",
            "action_sha256",
            "charges",
            "observations",
            "snapshot",
            "update_status",
            "agent_review",
        },
        "outcome",
    )
    ledger, policy, roles = _open(run_dir)
    with ledger.transaction():
        saved = f"outcome-{outcome['round']}.json"
        if ledger.get(saved):
            require(
                record_hash(read(ledger, saved)) == record_hash(outcome),
                "Conflicting repeated settlement",
            )
            return read(ledger, "state.json")
        state = read(ledger, "state.json")
        require(
            type(outcome["round"]) is int and state["pending"] == outcome["round"],
            "No matching pending action",
        )
        decision = read(ledger, f"round-{state['pending']}.json")
        require(
            outcome["action_sha256"] == decision["action_sha256"],
            "Outcome does not bind the accepted action",
        )
        require(
            isinstance(outcome["agent_review"], str),
            "Agent review must be text; it has no control authority",
        )
        charges = outcome["charges"]
        cost, charge_ids = _charges(charges, state["charge_ids"])
        kinds = {c["kind"] for c in charges}
        require(
            {"gain_estimation", "agent_call"} <= kinds,
            "Record decision and agent costs, including explicit zero when unused",
        )
        require(
            sum(
                Cost.read(c["cost"]).cpu_core_hours
                for c in charges
                if c["kind"] == "gain_estimation"
            )
            >= decision["measured_decision_cpu_core_hours"],
            "Decision receipt omits measured controller CPU cost",
        )
        observations = [Observation.read(o) for o in outcome["observations"]]
        selected = decision["selected_ids"]
        require(
            len(observations) == len(selected)
            and {o.pair.pair_id for o in observations} == set(selected),
            "Return every selected pair, including failures",
        )
        actual = _pair_charges(charges, "sampling")
        require(
            set(actual) == set(selected), "Sampling costs must cover exactly the selected pairs"
        )
        require(
            not _pair_charges(charges, "monitor_labels"), "The frozen monitor is already charged"
        )
        before = Snapshot.read(read(ledger, f"evidence-{state['pending']}/snapshot.json"))
        candidate_map = {p.pair_id: p for p in before.candidates}
        for observation in observations:
            require(
                observation.pair == candidate_map[observation.pair.pair_id],
                "Return the selected pre-action pair evidence",
            )
            require(
                observation.cost == actual[observation.pair.pair_id],
                "Observed pair cost differs from its ledger entry",
            )
        state["history"].extend(asdict(o) for o in observations)
        after = Snapshot.read(outcome["snapshot"])
        _validate_snapshot(
            after, policy, roles, state["history"], state["monitor_binding"], state["structures"]
        )
        if decision["action"] == "sample":
            require("sar_update" in kinds, "Record actual SAR update cost")
            useful = any(o.valid_paths for o in observations) or decision["release_monitor_labels"]
            require(
                outcome["update_status"]
                in ({"completed", "failed"} if useful else {"skipped_no_labels"}),
                "Explicit SAR update result required",
            )
            if outcome["update_status"] == "completed":
                require(
                    after.model_sha256 != before.model_sha256,
                    "A completed SAR update requires a new model hash",
                )
            else:
                require(
                    after.model_sha256 == before.model_sha256 and after.monitor == before.monitor,
                    "An uncompleted update cannot replace the model",
                )
            if outcome["update_status"] != "failed":
                feedback = {
                    "batch_size": len(selected),
                    "predicted_gain": decision["gain"]["mean"],
                    "observed_gain": before.mae - after.mae if before.monitor else 0.0,
                    "predicted_cost": policy.scalar(Cost.read(decision["quote"]["mean"])),
                    "upper_cost": policy.scalar(Cost.read(decision["quote"]["upper"])),
                    "actual_cost": policy.scalar(cost),
                }
                state["feedback"].append(feedback)
            state["status"] = (
                ("ready" if after.candidates else "completed")
                if outcome["update_status"] != "failed"
                else "update_failed"
            )
            state["model_ready"] = outcome["update_status"] != "failed"
        state["update_cost_history"].append(asdict(_kind_cost(charges, "sar_update")))
        state["spent"] = asdict(Cost.read(state["spent"]) + cost)
        state["charge_ids"] = charge_ids
        state["model_sha256"] = after.model_sha256
        state["pending"] = None
        put(ledger, saved, outcome, exclusive=True)
        put(ledger, "state.json", state)
        return read(ledger, "state.json")


def status(run_dir: Path) -> dict[str, Any]:
    ledger, _, _ = _open(run_dir)
    return read(ledger, "state.json")


def recover_update(run_dir: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    """Record an externally completed retry of the already-required SAR update.

    This operation authorizes no computation, changes no protocol and never
    erases the original failed update or its cost. A separate SAR receipt binds
    the external execution evidence.
    """
    fields(
        receipt, {"failed_round", "sar_receipt_sha256", "snapshot", "charges"}, "update recovery"
    )
    sha(receipt["sar_receipt_sha256"], "sar_receipt_sha256")
    ledger, policy, roles = _open(run_dir)
    with ledger.transaction():
        name = f"update-recovery-{receipt['failed_round']}.json"
        if ledger.get(name):
            require(
                record_hash(read(ledger, name)) == record_hash(receipt),
                "Conflicting update recovery",
            )
            return read(ledger, "state.json")
        state = read(ledger, "state.json")
        require(
            not state["model_ready"] and state["pending"] is None,
            "No settled failed update to recover",
        )
        require(
            type(receipt["failed_round"]) is int and receipt["failed_round"] >= 0,
            "Invalid failed round",
        )
        failed = read(ledger, f"outcome-{receipt['failed_round']}.json")
        require(
            failed["update_status"] == "failed"
            and failed["snapshot"]["model_sha256"] == state["model_sha256"],
            "Recovery must bind the current failed model update",
        )
        after = Snapshot.read(receipt["snapshot"])
        _validate_snapshot(
            after, policy, roles, state["history"], state["monitor_binding"], state["structures"]
        )
        require(after.model_sha256 != state["model_sha256"], "Recovered model hash must change")
        cost, ids = _charges(receipt["charges"], state["charge_ids"])
        require(
            {c["kind"] for c in receipt["charges"]}
            == {"sar_update", "gain_estimation", "agent_call"},
            "Recovery records only model/decision overhead; never recharge selected labels",
        )
        decision = read(ledger, f"round-{receipt['failed_round']}.json")
        before = Snapshot.read(read(ledger, f"evidence-{receipt['failed_round']}/snapshot.json"))
        first_cost, _ = _charges(failed["charges"], [])
        state["feedback"].append(
            {
                "batch_size": len(decision["selected_ids"]),
                "predicted_gain": decision["gain"]["mean"],
                "observed_gain": before.mae - after.mae if before.monitor else 0.0,
                "predicted_cost": policy.scalar(Cost.read(decision["quote"]["mean"])),
                "upper_cost": policy.scalar(Cost.read(decision["quote"]["upper"])),
                "actual_cost": policy.scalar(first_cost + cost),
            }
        )
        state["update_cost_history"].append(asdict(_kind_cost(receipt["charges"], "sar_update")))
        state["spent"] = asdict(Cost.read(state["spent"]) + cost)
        state.update(
            model_ready=True,
            model_sha256=after.model_sha256,
            charge_ids=ids,
            status="ready" if after.candidates else "completed",
        )
        put(ledger, name, receipt, exclusive=True)
        put(ledger, "state.json", state)
        return read(ledger, "state.json")
