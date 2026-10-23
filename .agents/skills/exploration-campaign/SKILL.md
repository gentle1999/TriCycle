---
name: exploration-campaign
description: "Supervise a persistent multi-round Bohr exploration, hand off analysis to an agent, and recover from interruptions."
---

# Persistent Exploration and Agent Handoffs

Use English for execution plans, delegated tasks, decisions, analysis, and new records even when the user writes in Chinese, unless the user explicitly requests another language. Propagate any explicit language exception to delegated agents. Preserve existing evidence in its original form.

## Select the existing workflow

Read the run-local configuration and authoritative state before acting. Do not choose a protocol from an example or chat memory.

| Task | Required operating reference |
| --- | --- |
| Matched sampling suite or historical-label replay | [Replay supervision](references/replay.md) |
| QM exploration from an existing Bohr batch | [QM campaign supervision](references/qm-campaign.md) |
| Interrupted calls, uncertain submissions, record containers, pause/resume | [Records and recovery](references/recovery.md), plus the selected workflow above |

Load only the relevant references. The replay guide includes decision correction, comparison suites, validation monitoring, and shared assets. The QM guide includes task handoff, analysis, and preparation.

## Execution boundaries

- Preserve the selected scientific protocol, model bindings, budgets, and accepted decisions. Do not refresh historical hashes to continue after source changes.
- Use existing state and receipts; never resubmit while an earlier submission outcome is uncertain.
- Monitoring and numerical validation run in the controller. Agents receive bounded analysis tasks; they do not authorize remote submissions or termination.
- Keep task-owned evidence under its existing run. Follow [run record scope](../../../docs/run-records.md) for reports, audits, shared assets, and host-service state.

## Codex invocation diagnostics

New replay calls retain `agent-launch.json`, `agent-events.jsonl`, `agent-events-summary.json`, and stderr in `agent.log`; review calls use the `review-` prefix. Timeout and rejected-attempt archives retain these records together. Read the [package contract](../../../packages/tricycle-sampling/README.md#codex-decision-call-diagnostics) before interpreting configuration fingerprints, partial events, or token usage. These diagnostics do not authorize recovery or prove scientific acceptance.
