---
name: agent-authored-acquisition
description: "Analyze reaction structures with RDKit, exploration history, estimated cost, and SAR model quality, then author and record a deterministic acquisition function for one sampling round."
---

# Agent-Authored Acquisition Functions

Use English for analysis, decisions, formulas' explanations, delegated tasks, and new narrative records even when the user writes in Chinese, unless the user explicitly requests another language. Pass that language choice to every delegated agent. Existing evidence remains unchanged.

V3 is the adopted default for new intelligent sampling tasks. Use
`configs/intelligent-sampling-v3.toml` and the shared replay lifecycle. Explicit
protocols in existing runs remain binding; do not migrate historical trajectories.

## Select the round protocol first

Read `metadata.agent_acquisition.schema`, or replay `task.json`, `response-schema.json`, and experiment configuration. A particular experiment recipe is not a global skill default.

Replay `decision_protocol` rejects unknown fields. `feedback` and `review` are booleans. Core-hour evaluation budgets and `guidance` apply only to the core-hour protocol. Protocol name determines `objective`; persisted values must agree. Correct misspellings/conflicts rather than silently disabling feedback/review.

| Context | Response and scientific constraints |
| --- | --- |
| Generic `exploration.round`, `tricycle.agent-acquisition/v1` | Expression must reference novelty, sampled distribution, model metrics, and cost; cost must use product count and mean product atom count |
| `autonomous-mae-v1` / `autonomous-core-hours-mae-v1`, acquisition schema v2 | May retain/adjust/replace; return seven scientific fields under the task schema. Core-hour mode uses calibrated core-hour costs, without v1 mandatory feature references |
| `autonomous-core-hours-mae-v3`, acquisition schema v2 | Same seven-field response, full-pool ranking and one review; only main-model pre-update errors, no auxiliary model or validation panel |
| Compact replay without those autonomous protocols | Return formula, cost, rationale, and analysis under the generated response schema. Input-brief format version is not acquisition-protocol version |

Generic QM rounds are recorded by `exploration.round`; historical-label replay uses package `tricycle_sampling.replay.selection.select_round`. Both share sampling/evidence validation without depending on one another's controllers. When replay has already generated and verified structural evidence, review the supplied materials without rerunning structure tools.

## Single-model v3 replay

For v3, read [the protocol guide](../../../docs/intelligent-sampling-v3.md).
Use the existing campaign/suite lifecycle and preserve the selected v1 reference
training, data, cost, model and execution bindings. Prepare a new run; never relabel
old trajectories. No initial validation subset or auxiliary training is allowed.
Initial/no-new-label feedback is unavailable, not zero; subsequent errors come
from the previous main checkpoint before learning the new labels. Decision
materials omit auxiliary validation trends and regional validation features.
Group pre-update errors by selected-batch structure with support counts, without
calling them population accuracy, comparable cross-round trends or causal gains.
Keep full-pool coverage/cost guidance, bounded review, and GT isolation.

## Scope and execution boundary

Use when substrate-pair priors have expanded into the complete possible-product pool and a round needs a formula informed by sampled coverage, estimated next-batch cost, and current SAR quality. Author or retain a protocol-compliant rule from the actual trajectory rather than reducing this capability to a fixed uncertainty baseline.

Generic QM decisions use `exploration.round`; replay controllers record replay decisions. Local decisions call neither database nor Bohr adapters. Structural evidence comes from the tools below or validated replay preparation. Formulas are safe numerical expressions, never ad hoc executable Python. Acquisition and submission are separate phases: do not decide/submit the next batch while current calculations run, or submit new candidates within the same computation job.

## Read only the selected workflow

- For an autonomous MAE or core-hour protocol, read [protocols](references/protocols.md) and select the matching section. Preserve the configured feedback, review, and guidance settings.
- For generic QM evidence preparation, RDKit analysis, and execution, read [QM evidence](references/qm-evidence.md). Skip those preparation steps when the replay controller has already supplied verified evidence.
- Before authoring or validating an expression, read [the expression contract](references/expressions.md) together with the task's generated schema. Protocol-specific constraints above take precedence over generic examples.
- For replay response delivery, use the material and response rules below. Do not load unrelated QM preparation instructions.

## Reproducibility and constraints

- `exploration.round` requires `model_snapshot.snapshot_id`. Complete payloads, observed metrics, seed, expressions, context, costs, and evidence enter provenance.
- Every decision references downloaded, locally validated batch reports. Sampling has no Bohr submit/status/download adapter and cannot share a run task with the QM worker lifecycle.
- `rounds/NNNN/acquisition-function.toml` stores formula/context/evidence/costs/function hash. `model-scores.tsv`, `selection-decisions.tsv`, and `selected-candidates.tsv` preserve scores/per-candidate costs. Manifest and trace cover the function file.
- The current sampling safe interpreter evaluates formulas. Imports, file/network access, arbitrary calls, randomness, system time, and external state are forbidden. Invalid fields, nonpositive costs, or nonfinite scores fail the whole round.
- Every candidate supplies `[0, 1]` `sampled_novelty`. V1 must actually reference it, metrics, and sampled distribution; autonomous MAE retains evidence requirements without forcing those signals.
- Changed later-round functions use a new `function_id` or version. Never overwrite completed rounds. Recovery requires matching request hash and manifest-validated `resume = true`.

## Concise decision output

Write `rationale` as 2–4 concise English sentences, preferably at most 120 words, explaining priorities, evidence, cost tradeoffs, and key limitations. Keep `author_notes` within 600 words, carrying candidate IDs, structural examples, grouped errors, coefficient rationale, and evidence references. Detailed raw evidence remains in linked artifacts. These language defaults also apply to `hypothesis`, `expected_effect`, and review/summary text, unless the user explicitly requests another language.

The replay supervisor writes rationale, full formula, cost expression, selected count, and original-evidence links to each round's `decision/ACQUISITION.md` and updates trajectory/experiment `ACQUISITION.md`. No additional model-summary call is needed.

### Replay decision materials and response

The controller runs RDKit over the full pool, validates evidence hashes, unique/unsampled IDs, structural-route coverage, and feature aggregation, then generates `decision-brief.json` in current `tricycle.replay-decision-brief/v2` format. Materials include full-pool feature/cost distributions; low/mid/high representative structures; correlations; ring-count coverage; grouped validation errors/support; worst validation errors/structures; error changes; exploration/high-uncertainty intersections; and the last three formulas. Representatives are not preselection: the final formula still scores every unsampled candidate. Review supplied materials without rerunning analysis or reading complete raw tables.

Follow current `response-schema.json`: basic responses return expression, cost_expression, rationale, author_notes; autonomous MAE also requires decision_action, hypothesis, expected_effect. Brief format does not change the selected acquisition protocol.

Read model/reasoning settings from `decision_agent`. Invocations disable shell/unified_exec/sleep and web search. No tool calls, log reading, provenance transcription, or hash generation/calculation are allowed inside the decision call. After process return, the controller validates the original task and binds hashes, retaining raw output separately from bound response, then validates safe DSL across the full pool and selects deterministically.

Each invocation uses the smaller of `agent_timeout_seconds` and 600 seconds. `max_decision_attempts` defaults to three including the initial attempt. Preserve timeout/invalid-output records and return concrete errors for correction. `decision-input.json` stores prompt, material hashes, preparation duration, and character counts; `agent-exit.json` records invocation duration; `decision-validation.json` records full-pool validation duration. Retain complete raw candidates/evidence. Implementation updates never justify redoing completed selections.
