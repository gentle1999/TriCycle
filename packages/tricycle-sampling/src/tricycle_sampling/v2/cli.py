"""Local lifecycle commands; this CLI has no remote-submission path."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path
from typing import Any

from .contracts import Policy, require
from .session import initialize, propose, recover_update, settle, status


def arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "action", choices=("init", "decide", "observe", "recover-update", "reveal-costs", "status")
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--policy", type=Path, help="Explicit TOML policy (init only)")
    parser.add_argument("--input", type=Path, help="Revealed-only JSON evidence or outcome")


def execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.action == "status":
        require(args.policy is None and args.input is None, "status takes no policy or input")
        return status(args.run_dir)
    require(args.input is not None, "--input is required")
    if args.action == "reveal-costs":
        from .receipts import revealed_cpu_costs

        require(args.policy is None, "A prepared policy is immutable")
        return {"requested_total_core_hours": revealed_cpu_costs(args.run_dir, args.input)}
    evidence = json.loads(args.input.read_text())
    if args.action == "init":
        require(args.policy is not None, "init requires --policy")
        return initialize(
            args.run_dir, Policy.read(tomllib.loads(args.policy.read_text())), evidence
        )
    require(args.policy is None, "A prepared policy is immutable")
    if args.action == "recover-update":
        return recover_update(args.run_dir, evidence)
    return (
        propose(args.run_dir, evidence)
        if args.action == "decide"
        else settle(args.run_dir, evidence)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    print(json.dumps(execute(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False))
