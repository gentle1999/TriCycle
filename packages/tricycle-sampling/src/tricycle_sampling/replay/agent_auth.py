"""Resolve authentication for one replay decision process."""
from __future__ import annotations

import os
from typing import Any

API_KEY_ENV = "TRICYCLE_DECISION_AGENT_API_KEY"


def child_environment(decision_agent: dict[str, Any]) -> tuple[str, dict[str, str] | None]:
    """Keep API credentials out of argv, prompts, configuration, and run records."""
    mode = decision_agent.get("auth_mode", "inherit")
    if mode == "inherit":
        return mode, None
    if mode != "api_key":
        raise ValueError("decision_agent.auth_mode must be inherit or api_key")
    key = os.environ.get(API_KEY_ENV)
    if not key or not key.strip():
        raise RuntimeError(f"API-key decision agent requires {API_KEY_ENV} in the controller environment")
    environment = dict(os.environ)
    for name in ("OPENAI_FEDERATION_RULE_ID", "OPENAI_IDENTITY_TOKEN_FILE",
                 "CODEX_ACCESS_TOKEN", "OPENAI_API_KEY"):
        environment.pop(name, None)
    environment.pop(API_KEY_ENV, None)
    environment["CODEX_API_KEY"] = key
    return mode, environment
