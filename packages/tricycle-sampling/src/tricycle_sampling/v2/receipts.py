"""Post-selection access to the all-input pair CPU ledger; never an acquisition input."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from .contracts import number, require
from .session import _open, read


def revealed_cpu_costs(run_dir: Path, ledger_path: Path) -> dict[str, float]:
    """Reveal only pending selected pairs from the bound requested-pair ledger.

    Values are already core-hours and include failed calculations and retries.
    Completeness columns are deliberately ignored under trust_reported. GPU time
    and monetary charges must come from their separate execution receipts.
    """
    ledger, policy, _ = _open(run_dir)
    with ledger.transaction():
        state = read(ledger, "state.json")
        require(
            state["pending"] is not None,
            "A committed sampling action is required before revealing costs",
        )
        action = read(ledger, f"round-{state['pending']}.json")
        require(action["action"] == "sample", "No sampling cost reveal was authorized")
        selected = set(action["selected_ids"])
        require(
            hashlib.sha256(ledger_path.read_bytes()).hexdigest() == policy.input_cost_ledger_sha256,
            "Input-pair ledger differs from its frozen binding",
        )
        output: dict[str, float] = {}
        with ledger_path.open(newline="") as stream:
            rows = csv.DictReader(stream)
            require(
                {"project_id", "pair_id", "requested_total_core_hours"}
                <= set(rows.fieldnames or []),
                "Use the additional all-input ledger, not native reaction timing rows",
            )
            for row in rows:
                if (
                    row["project_id"] != policy.input_cost_project_id
                    or row["pair_id"] not in selected
                ):
                    continue
                pair_id = row["pair_id"]
                require(pair_id not in output, "Input-pair ledger contains a duplicate charge")
                try:
                    reported = float(row["requested_total_core_hours"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"No numeric reported cost for {pair_id}") from exc
                output[pair_id] = number(reported, "reported core-hours", 0)
        require(set(output) == selected, "Input-pair ledger does not cover every selected pair")
        return output
