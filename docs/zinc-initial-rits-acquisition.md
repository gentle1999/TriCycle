# Initial RitS dataset acquisition from the frozen ZINC space

## Status and objective

The acquisition selector is implemented in `tricycle_sampling.initial_pairs`;
complete parallel enumeration is implemented in
`tricycle_reactionopt.enumeration_batch`. Native RitS batch inference and
`tricycle_rits.batch_handoff` produce one ranked guess per route for the established
DPA TS preparation workflow. The chosen checkpoint, pair budget, reserve and
execution bindings belong to each task request and manifest.

Use the frozen space and identity contract in
[ZINC target-space generation](zinc-target-space.md). The design covers every
identity in the selected ene and diene tables using an explicitly configured
budget of distinct ordered substrate pairs. The full parent Cartesian space
contains `n_ene × n_diene` pairs. Preserve specified stereoisomers even when
connectivity or fingerprints coincide. A validated success-preserving promotion
of a frozen selection is an accepted input when its manifest and baseline hashes
are bound.

Priorities, in order:

1. Include every frozen substrate in the planned acquisition.
2. Cover every occupied ene-class/diene-class combination and diversify partners.
3. Improve coverage of substrates represented by accepted optimized TS records.
4. Keep the configured unique-pair budget unless explicitly revised.
5. Measure progress toward the configured unique-route target without
   inflating counts through equivalent mappings, conformers, or reverse rows.

Selected-pair coverage, valid-guess coverage, and accepted-TS coverage are separate
metrics. Structural selection can guarantee the first; chemistry and optimization
can prevent the others. Report uncovered identities at each stage.

## Budget and execution order

| Allocation | Unique pairs | Purpose |
| --- | ---: | --- |
| Initial design | B − R | All substrates, all occupied class combinations, and structural diversity |
| Reserved acquisition | R | Repair accepted-TS coverage, then enrich underrepresented pair regions |
| Total | B | Count each ordered pair once across all batches and retries |

`B` is the total pair budget and `R` the reserved repair budget.
The initial design must already satisfy complete substrate coverage. The reserve
is allocated only after initial optimization outcomes are available. Its priority
is a substrate with no accepted TS record, paired with a structurally different
partner. Remaining slots improve accepted class coverage and pair diversity.
Failed pairs stay in the ledger. Retry attempts do not count as new pairs, and
retries follow the established execution policy. Exhausting the reserve leaves
an explicit coverage deficit; it does not authorize exceeding the pair budget.

An initial operational pilot is a subset of the initial design, not an additional
budget. Select it across reaction-center classes, sizes, and flexibility to
measure inference and optimization throughput under the unchanged protocol.
Do not silently replace difficult molecules after pilot failures.

## Class quotas and molecule-level coverage

Read primary classes and populations from the frozen selected tables, not from
raw ZINC populations or a visualization embedding. Let `n_a` and `m_b` be the
selected populations of ene class `a` and diene class `b`. Define integer quotas
`q_ab` for the initial design:

```text
1 <= q_ab <= n_a * m_b
sum_ab q_ab = B - R
sum_b q_ab >= n_a    for every ene class a
sum_a q_ab >= m_b    for every diene class b
```

These constraints allocate capacity for all molecules and at least one pair in
every occupied class cell. Solve quota allocation before choosing molecule pairs.
Among feasible quotas, minimize total absolute deviation from
`(B - R) * n_a * m_b / (n_ene * n_diene)`; resolve equivalent allocations by stable class-ID
order. This preserves the selected-space population weighting as far as the
coverage floors permit. Do not apply a second square-root population weighting:
the substrate space has already undergone stratified selection.

Realize quotas using distinct molecule pairs with a hard degree floor of one for
each identity. Prefer even degrees within each primary class and distinct partner
classes before reusing similar partners. Validate actual molecule-level coverage;
class row/column totals alone are not proof that every molecule was used. Use
coverage-preserving reassignment if a greedy construction cannot complete.

For a `B`-pair design, the nominal averages are `B/n_ene` partners per ene and
`B/n_diene` partners per diene. They are not universal caps: a rare class may require many partners per molecule
to cover its class combinations. Report degree min/median/max by role and class,
and identify molecules whose high degree is caused by class coverage floors.

## Structural diversity within quotas

Reuse the frozen chiral ECFP6 representation and its recorded bit length. For two
ordered pairs `p=(e,d)` and `p'=(e',d')`, use the role-preserving distance

```text
D(p,p') = (1 - Tanimoto(e,e') + 1 - Tanimoto(d,d')) / 2
```

After meeting coverage obligations and balancing degrees within classes, prefer
the pair with the largest minimum distance to already selected pairs. Also retain
the minimum distance between each molecule's chosen partners as an audit metric.
Never swap ene/diene roles, merge identities by fingerprint equality, or select
using PCA/UMAP screen coordinates. Do not use unavailable ground-truth labels,
future optimization success, or fabricated model uncertainty in the initial
selection. A poor predicted success rate must not remove mandatory coverage.

Implementation must record the deterministic candidate order, tie rule, seed,
and any candidate-shortlisting approximation. The implemented selector accepts a seed and a shortlist size. It fixes integer
class quotas first, then prioritizes uncovered identities, low total degree and
partner-class diversity. SHA256 order forms the declared shortlist; role-preserving
MaxMin and canonical pair IDs resolve the final choice. This is an explicit
shortlist approximation, not exhaustive global MaxMin. `--previous` preserves an
existing selection and constrains new quotas by its class counts. For an initial
selection, `--historical-accepted-csv` may instead seed every matching accepted
DPA pair from a complete prior package. Each such pair consumes one budget slot;
its accepted routes are indexed by canonical isomeric reactant and product
identities and later matched against complete native enumeration. Do not treat
every pathway in a historical pair as already optimized. The seed file, package
manifest and matched route hashes remain in the pair-selection run record. The
two options are mutually exclusive.
The manifest records implementation and input hashes. This workflow does not
register a new generic `candidate.select` strategy name.

## Enumeration and the route budget

Completely enumerate each selected pair through the existing
[DA enumeration contract](../.agents/skills/reactionopt-enumerate-da/SKILL.md),
using reactant-constrained stereochemistry without truncation. Retain complete
sidecars and distinct stereo products. A zero-product result, incomplete result,
or enumeration error is a visible exception requiring investigation.

For this acquisition, a route is an existing enumerator candidate: an ordered
pair plus a canonical stereo-distinct primary adduct, with its mapped reaction
and raw traversal evidence preserved. This operational definition does not claim
to enumerate all physically distinct mechanisms leading to the same product.
Equivalent site mappings, raw traversal counts, and attempted stereo assignments
do not each become an independent TS task. Distinct regioisomers, enantiomers,
and diastereomers remain separate candidates under the existing contract.

Before generating TS guesses, report the exact candidate count and per-pair
distribution, including class-conditioned totals and unusually large enumerations.
Use this count for compute planning. Existing class-representative audits are a
feasibility reference, not an unbiased estimate of the final selection. Ten
thousand pairs do not guarantee one hundred thousand routes. If the counts differ
materially, retain the coverage and pair-budget priorities and report the actual
yield. Do not truncate routes, duplicate conformers, or change the pair budget
merely to reach a round number.

## One selected TS guess per route

Bind the actual selected fine-tuned RitS checkpoint, its hash, its training-data
receipt, the inference source/fork revision, and the existing native inference
configuration before preparing RitS jobs. Example configurations and official default
weights do not establish the current finetuned checkpoint. Keep this binding fixed
throughout initial and reserve acquisition.

Use the reaction-level RitS branch described in the
[profile contract](../.agents/skills/reactionopt-profile/SKILL.md). Multiple raw
samples per route are still needed to compare conformers; retaining one final
guess does not mean setting `n_samples=1`. Preserve the existing stereo filter,
clustering, and g-xTB single-point ranking settings. From the retained cluster
representatives, select the globally lowest finite g-xTB energy for that route;
break exact energy ties by stable sample index. Record all candidate energies,
filter outcomes, and the selected sample. An unavailable ranking or no valid
candidate is a failed route, not permission to substitute an arbitrary geometry.

The selected geometry is the lowest-energy valid candidate found by this sampling
and ranking procedure, not a proven global minimum or a DPA-optimized TS. Do not
compare energies between different reactions to choose which route survives.
The existing adapter returns one minimum per retained cluster; the acquisition
handoff must explicitly reduce these to one per route before generating tasks.

Prepare one DPA TS optimization task per selected route geometry through
[DPA-Berny preparation](../.agents/skills/dpa-berny-prepare/SKILL.md). Preserve
the current optimizer/model/environment binding, GPU requirement, mapping and
atom order, and result acceptance policy. The sampling design does not require
running independent reactant/product conformer branches solely to supply RitS.

## Accepted training data and provenance

Generated guesses and optimizer attempts are not training labels. Only results
accepted by the established TS validation workflow enter the expansion dataset.
Keep geometry provenance, convergence and available TS verification evidence,
failures, retries, and all map-order checks. Bind the current acceptance policy
before submission; missing policy evidence does not authorize inventing a weaker
criterion.

Preserve the initial RitS dataset and its test/validation membership. Compare
new accepted reactions with existing data using stereo-aware mapped reaction
identity, keeping source provenance for overlaps. Group related pair routes and
any forward/reverse augmentation together for future split planning; do not
silently reshuffle existing splits or count augmentation as new physical TS data.
Use the database-authoritative
[RitS export workflow](../.agents/skills/reaction-db-export-rits/SKILL.md) after
validated results are imported, then the chosen model's preprocessing contract.

The acquisition manifest and ledgers must bind:

- Frozen substrate tables, selection freeze, source hashes, identity ordering,
  class quotas, request, selector implementation, seed, and tie rules.
- Selected pair IDs and selection reasons; per-substrate and per-class coverage
  at planned, guessed, submitted, and accepted stages; reserve decisions.
- Complete route enumeration, selected conformer evidence, inference checkpoint,
  DPA model, source/environment revisions, task IDs, and failure/recovery records.
- Accepted-data hashes, overlap disposition, original dataset/split references,
  and export receipts.

The selector and coverage-driven reserve decisions belong in
`tricycle-sampling`; enumeration and conformer handoff belong in
`tricycle-reactionopt`/`tricycle-rits`; optimization preparation belongs in
`tricycle-bohrsubmit`. Offline coverage figures belong in `analysis/`. Bindings
belong in configuration and run manifests. Validate quotas, unique identities, complete enumeration, one-guess-per-route
behavior, and failure accounting before any cloud submission.

## Executable batch handoff

Use `python -m tricycle_sampling.initial_pairs --help` for frozen-selection,
coverage, budget, seed and shortlist inputs. This opt-in workflow requires the
sampling `acquisition` extra. `--previous` must refer to a verified prior selection
from the same frozen tables; all prior pairs remain present.

Use `python -m tricycle_reactionopt.enumeration_batch --pairs <pairs.csv>
--output <new-directory> --workers <count>` to produce ordered `routes.csv`,
`reactions.smi`, per-pair counts and complete JSONL traversal audits. With
`--previous <enumeration-directory>`, a verified identical pair prefix is reused.
Errors and zero-product pairs remain visible and fail completion.

For a selection seeded from an accepted DPA package, run
`python -m tricycle_sampling.dpa_route_reuse --pair-selection <selection>
--enumeration <enumeration> --output <new-directory>` before generating TS
guesses. The complete enumerated route ledger remains the denominator for the
optimization budget. Only exact stereo-aware reactant/product matches enter
`reused-routes.csv`; `pending-routes.csv` is reindexed for the remaining guess
and optimization work. The matching receipt preserves the source row and
reaction hash for each reused route.

Resolve the configured RitS GitHub ref and bind the full commit before live work.
Submit multi-reaction files to native `scripts/run_ts_pipeline.py --generate`,
using `hybrid` queue order, the approved atom budget, and disjoint original
`--start-reaction`/`--end-reaction` ranges. Each process loads the model for an
entire range; do not invoke the single-profile adapter separately per route.
Preserve checkpoint/config hashes and any delivered compatibility patch.

After each range finishes, `python -m tricycle_rits.batch_handoff` reduces native
retained cluster minima to one XYZ per route. It validates reaction identity,
map-ordered elements, finite energy/coordinates and charge, records missing routes,
and produces the selected-route ledger. DPA preparation consumes only this `xyz/`
directory, not all cluster representatives. A pre-frozen `.pth` model requires
`no_freeze=true` and its explicit model filename. Preparation creates inputs and
worker plans; cloud optimization submission is a separate operation.

## Product-backward acquisition alternative

When explicitly selected, product-backward generation replaces the RitS inference
stage. It uses `tricycle_reactionopt.product_backward_batch` with the
`product-backward` dependency extra. Bind `routes_csv`, a new `output_dir`, the
g-xTB executable path and SHA256, the approved process count, and the established
`[product_backward]` parameters in a TOML request. Keep `num_threads = 1`; route
parallelism uses independent spawned processes. Review with `plan`, then execute
with `run`; `--limit` runs a partial pilot without changing the route ledger.
Each route runs in its own child process. `max_retries` bounds retries after
route errors or native crashes, without cancelling other routes. Preserve attempt
logs, process exit codes and signals, and do not reset retry counts on resume.

The batch retains all generated candidate coordinates and g-xTB single-point
results, then exports one minimum-energy TS guess per successful route. Product
conformer energies are provenance only and do not rank TS guesses. Failures stay
in the route ledger, and successful-substrate coverage is reported separately
from planned coverage. Resume only with identical inputs, source, environment,
and request bindings. A process-count change requires a new output directory.
For an authorized supervisor-only repair, `--recover-from` can import verified
successes and attempt history into a fresh output while enforcing unchanged
scientific bindings and preserving the original run.

After generation completes, prepare bounded native DPA input batches:

```bash
python tools/prepare_product_backward_dpa.py \
  --handoff <completed-generation-directory> \
  --request <bound-dpa-request.toml> --output <new-preparation-directory> \
  --workdir <workspace> --chunk-size 512
```

The tool verifies per-route evidence, rederives each energy minimum, and checks
that each exported XYZ is exactly the selected candidate before invoking native
DPA preparation. For a downloaded handoff, `--routes-csv` supplies a relocated
route ledger whose original hash must match. `--allow-partial` is required to
prepare a completed partial pilot. The output retains native `batch.toml`, task
tables, worker input references, and a preparation manifest; it never submits
optimization. Record unresolved routes and substrate coverage deficits instead
of replacing them silently or expanding the approved pair budget.
