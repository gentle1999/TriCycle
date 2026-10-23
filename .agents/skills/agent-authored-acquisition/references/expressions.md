# Acquisition Expression Contract

## Expression format

Use `tricycle.safe-numeric-expression/v1`, not executable Python files. Allowed inputs are numeric payload fields, `candidate.field`, `candidate["field"]`, nested `context`, and `estimated_cost`. Allowed operators are `+ - * / // % **`, comparisons/conditionals, and pure functions `abs`, `exp`, `log`, `log1p`, `max`, `min`, `sqrt`. Outputs must be finite; rank descending with ascending `candidate_id` ties.

Example only, to reassess against each round's evidence:

```text
(epistemic_variance * sampled_novelty
    + context.model_metrics.validation_mae
      * (1 - pool_local_density)
      * context.sampled_distribution.coverage_gap) / estimated_cost
```

This is a generic v1 fragment. Autonomous MAE and staged-cost requests use their generated round schema instead:

```toml
strategy = "agent-authored-acquisition"

[metadata.agent_acquisition]
schema = "tricycle.agent-acquisition/v1"
function_id = "adaptive-round-0001"
version = "1.0.0"
authored_by = "agent-authored-acquisition"
expression = "(epistemic_variance * sampled_novelty + context.model_metrics.validation_mae * (1 - pool_local_density) * context.sampled_distribution.coverage_gap) / estimated_cost"
cost_expression = "product_count * mean_product_atom_count"
rationale = "Example: prioritize validation error, novelty, and local sparsity, normalized by expected cost. Rewrite this explanation using the actual round evidence."
author_notes = "Record structure-tool versions and hashes, distributions, grouped validation errors, representative candidate IDs, signal choices, and cost-proxy limitations."

[metadata.agent_acquisition.context.sampled_distribution]
sampled_count = 12
coverage_gap = 0.35
novelty_definition = "1-minus-max-mean-reactant-product-Morgan-Tanimoto-radius2-2048-chiral-v1"
structure_analysis_source = "sha256:<structure-analysis.json SHA-256>"

[metadata.agent_acquisition.context.model_metrics]
validation_mae = 0.21

[metadata.agent_acquisition.evidence]
sampled_set = "sha256:<selected-data-hash>"
candidate_space = "sha256:<candidate-pool-hash>"
model_evaluation = "sha256:<evaluation-artifact-hash>"

[metadata.agent_acquisition.evidence.structure_analysis]
feature_table_path = "/absolute/path/to/structure-features.csv"
feature_table_sha256 = "<structure-features.csv SHA-256>"
analysis_report_path = "/absolute/path/to/structure-analysis.json"
analysis_report_sha256 = "<structure-analysis.json SHA-256>"

[metadata.agent_acquisition.evidence.calculation_status]
manifest_path = "/absolute/path/to/run/status.tsv"
sha256 = "<status.tsv SHA-256>"

[metadata.agent_acquisition.evidence.downloaded_results]
manifest_path = "/absolute/path/to/run/download-results.tsv"
sha256 = "<download-results.tsv SHA-256>"
```

Actual requests retain original metrics, structure/error summaries, cost basis, tool artifact paths/hashes, and analysis. Do not copy example values/rationale as evidence.
