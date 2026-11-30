---
name: reactionopt-profile
description: "Build a mapped ReactionOpt profile using explicit RitS or local product-backward TS generation."
---

# Mapped ReactionOpt Profile

With default `ts_method = "rits"`, a fully atom-mapped reaction SMILES drives three independent branches: reactant conformers, product conformers, and a RitS pipeline that generates and selects TS conformers directly from mapped reactant/product connectivity. Merge only in the final profile. Alternatively, explicitly select `ts_method = "product-backward"` to use the local 4+2 product-stretch implementation. Do not switch methods as an automatic failure fallback.

Use current fields: `rits.code_artifact`, `rits.checkpoint_artifact`, `rits.checkpoint_path`, and `rits.input_directory` bind source, weights, container weight path, and upload directory respectively. Old aliases are not supported.

## Inputs and outputs

- TOML requires `reaction_smiles`; optional fields are `reaction_id`, `ts_method`, `[sampling]`, `[rits]`, `[product_backward]`, and `output_dir`. Product-backward requires `output_dir` and rejects RitS settings and sampling overrides.
- Every hydrogen must be a separate `[H:<map>]` atom with a unique positive map. Heavy atoms cannot retain implicit hydrogens or hydrogen attributes such as `[CH3:...]`. Reactants and products must contain the same complete mapped atom set and elements.
- `sampling` applies independently to reactant/product branches. Multiple components may be merged within one branch for sampling; the two sides share neither embedding coordinates nor a required conformer count.
- `[rits.pipeline]` uses fork-added `scripts/run_ts_pipeline.py`, not an official RitS release entry point. It generates candidates, then applies stereo filtering, Kabsch RMSD clustering, and g-xTB energy selection. `code_artifact`/`input_directory` must identify a fork checkout containing that script.
- `source_repository`/`source_revision` default to configured source provenance from the [RitS model configuration](../../../packages/tricycle-rits/src/tricycle_rits/assets/rits-model.toml), consistently for Python and TOML. Explicit values take precedence. Verify the executable source against the configured GitHub repository; record weight provenance separately.
- `device` must be supported upstream, such as `cuda:0` or `cpu`, not `auto`.
- The RitS branch consumes mapped reaction connectivity, not reactant/product branch 3D structures. For this single-profile adapter, invoke its pipeline once per reaction; `n_samples` controls raw candidates, while stereo/clustering/g-xTB stages determine final TS count.
- Outputs are `profile.json`, reactant/product conformer files, and `transition_states` SDF/XYZ. In RitS mode no `pre/ts/post` path is generated automatically. Product-backward exports paired P/TS collections plus independent per-substrate precursor ensembles; it does not construct a combined R pose. Product/TS use global atom-map order; each precursor retains its subset. Cache receipts and statuses are in `product-backward/precursors.json`.

## Execution

Review the side-effect-free plan:

```bash
uv run --package tricycle-agent tricycle-agent plan \
  reactionopt.profile configs/example-reactionopt-profile-request.toml
```

Real construction in RitS mode requires an application-injected pipeline adapter implementing `RitsTransitionStateSampler`: `sample(request)` returns `RitsTransitionStateResult`. Plain callables and bare structure lists are rejected. `LocalRitsPipelineSampler` can call a local RitS checkout; cloud adapters can submit/download Bohr workers using the same `RitsInferenceConfig.build_pipeline_command()`. The component reads no credentials, accesses no network, and does not choose transport. Without an adapter dry-run planning works, but live execution fails explicitly.

## Product-backward execution

Use [the product-backward request](../../../configs/example-reactionopt-product-backward-request.toml)
and the [package guide](../../../packages/tricycle-reactionopt/README.md#product-backward-profiles).
`product_backward.py` owns the request and profile integration;
`product_geometry/` owns the migrated algorithms. Install the workspace
`product-backward` extra for RDKit/NumPy/ASE/GFN-FF/joblib execution.
No external ReactionOpt installation, source checkout, interpreter path or
worker implementation is used. Independent precursor cache misses run the local
packaged precursor module in an isolated process. The removed `python_executable` setting is rejected.
Local code hashes and fully resolved parameters are recorded with each result.
No RitS sampler is needed in this mode.

Preserve `output_dir/product-backward/request.json`, `execution.log`, and
`result.json`; retries use a new output directory. An empty accepted path set
fails explicitly. TS `Energy` values are inherited product energies: do not use
them as TS energies or silently add a new ranking/acceptance protocol. This skill
does not authorize full acquisition, DPA submission, or automatic method changes.

## Recovery and boundaries

Dry-run does not optimize conformers, call RitS, or submit remotely. Each actual TS sample retains its RitS sample index and fixed source revision. On failure, inspect run state and profile outputs; repair the adapter/input and retry with a new run ID. Do not automatically fall back between TS methods. RDKit embedding retries random-coordinate embedding; if no conformer remains, inspect the molecular graph/stereochemical constraints. Do not fabricate coordinates or remove stereochemistry to pass.

In product-backward mode, initial conformer recovery tries configured embedding,
ETDGv2 with random coordinates, then ETDGv2/ETDG. All recovery attempts disable
`useBasicKnowledge` (no K) and retain experimental torsion preferences. The
configured first attempt and downstream stereochemical/geometry filters remain
unchanged. Random-coordinate recovery retains the seed and attempt budget.
After these stages, recognized neutral N/O/S-bridged bicyclo[2.2.1] cores may
use one local-bounds ETDGv2 random recovery. The same stage also recognizes
a saturated carbon bridge in that topology when a neutral three-single-bond
SP2 N bridgehead needs a pyramidal bounds-building proxy. This extension does
not explicitly widen carbon-bridge angles. Both cases keep internal chirality enforcement
retained. The geometry guide defines the structural scope and proposal bounds;
never broaden them automatically to rescue a failure. Inspect
`product-backward/embedding.json` for matched motifs, original/revised distance
intervals, generated/accepted counts and errors. This file is retained on
success and failure, independently of downstream molecule properties. A repaired
embedding remains subject to the original optimization, geometry and stereo
acceptance; it is not by itself an accepted path.
Inspect the `EmbeddingAttempts` generated/accepted counts in an empty-product
seed error to distinguish missing embeddings from stereoisomer rejection. This
error occurs before product boat sampling; do not label it optimization or boat
filter failure. Changing source requires a fresh bound run; do not replace a
running batch's delivery or reuse its cached results under the new protocol.

Implementation: `packages/tricycle-reactionopt/src/tricycle_reactionopt/reaction_profile.py`.

For multi-route acquisition, use the [batch inference workflow](../rits-infer/SKILL.md) instead of looping over single-profile adapter calls.

For explicitly selected product-backward acquisition, use
`python -m tricycle_reactionopt.product_backward_batch plan|run request.toml`.
Use the enumerator's mapped reaction SMILES with explicit Kekulé bonds at the
reacting diene. The product-backward parser preserves those bond orders so
aromaticity perception cannot move the selected `C=C-C=C` path. Do not replace
the mapped reaction with lowercase aromatic atoms at the reacting site.
The batch takes the complete enumeration `routes_csv`, an `output_dir`, a
checksum-bound `gxtb_binary`, `workers`, `energy_timeout`, `max_retries` and `[product_backward]`.
Set the inner `num_threads=1`; route workers use independent spawned processes.
Use g-xTB TS ranking only when selected by the user. This additional batch stage
does not reinterpret inherited product `Energy` properties as TS energies.
`--limit` leaves an explicit partial pilot; the identical request resumes verified
terminal records. Each route has an isolated child process; errors and native
crashes retry up to `max_retries` (default 2) with unchanged scientific settings.
Each attempt also preserves `embedding.json` when geometry generation returns or
raises, recording recovery stages and local bound changes before energy ranking.
A native process abort can prevent this final write; inspect its process log and
exit signal instead of treating a missing ledger as zero attempted embeddings.
An exhausted failure stays terminal; resumes do not reset its attempt count.
After an authorized supervisor repair, `--recover-from <inactive-output>` imports
verified successes and attempt history into a fresh output, enforcing identical
scientific bindings and retaining original provenance. If the user authorizes
a worker-count change, add
`--allow-worker-change` during recovery; all other scientific bindings remain
enforced and exhausted failures are retained without new attempts. Preserve the candidate
archive and energy logs. Inspect actual successful substrate coverage before
handing the selected XYZ ledger to DPA preparation; never fill failed routes with
arbitrary or unranked geometries. Optimization submission remains separate.

For an explicitly authorized failed-only retest after a chemistry implementation
change, freeze the source terminal failures and create a separate subset ledger
and output directory. The batch CSV still requires contiguous local route
indices from zero; preserve original reaction IDs and an explicit source-index
and source-record-hash mapping. Do not use `--recover-from` to bypass a scientific
binding mismatch. Record interrupted/unobserved routes separately, and keep
retrospective substrate-rule annotations distinct from the execution selection.

For a user-authorized exclusion of already-screened substrates from an inactive
batch, create a contiguous subset CSV and use `--recover-from <source>
--allow-route-subset`. Preserve all identity fields except `reaction_index`;
reuse only hash-verified unchanged reactions under identical scientific bindings.
The runner preserves interrupted/failed attempt counters and evidence, remaps
terminal indices and selected XYZ paths, and records the source mapping. Do not
modify an active ledger; first obtain authorization to stop the source and retain
a stop receipt and its pre-stop manifest. Excluded outputs remain historical
evidence, outside the destination selection.

For an explicitly authorized replacement by a newly sampled route ledger, use
`--recover-from <inactive-output> --allow-route-reselection`. Stop the original
controller and its owned workers only with authorization, preserve its manifest
and stop receipt, and remove its coordinator lock only after proving it inactive.
Matching reaction IDs must retain every identity field except local route index;
new IDs enter pending. Copy verified terminal results and attempt history into
the new task directory, remap selected XYZ names, and preserve the original run.
Exhausted failures retain their retry counters. Scientific runtime, executable,
geometry, enumeration and numerical bindings must match. Only the supervisor
and unused stock-selection module may differ; the receipt names these exclusions.
The precursor cache path may change in this mode. Copy an inactive source cache
to the new directory if desired; native per-key bindings/checksums still govern
reuse. Report matching, reused-successful, retained-failed, imported-pending,
new and excluded counts. Do not claim every matching route was computed already.

## Independent precursor sampling

Product-derived TS generation uses reactant connectivity/maps/stereo only.
It neither embeds/optimizes combined reactants nor reconstructs R endpoints.
`optimize_reactant_endpoints` is removed and rejected. Preserve all product/TS
geometry checks and precursor stereochemical checks.

Use `product_backward.precursor_cache_dir` for reuse across independent runs;
otherwise the profile/batch uses its own `precursor-cache/`. Single-molecule
cache entries are keyed by map-free canonical stereochemical graph, explicit H,
charge/isotopes, numerical parameters, retry budget, source and runtime versions.
Per-key POSIX locks and atomic checksummed records prevent concurrent duplicate
work. Cache reads validate identity and restore current atom order/maps.
Do not clear live cache entries or reuse them under changed scientific bindings.
Successful and exhausted-failure entries are reused. Native precursor crashes
are isolated; record failures without rejecting unrelated valid TS guesses.
Inspect per-key attempt logs and each route's `precursors.json`. Independent
precursor XYZ/SDF files belong to their own molecules, not to a relative R pose.
The TS minimum remains selected separately using the authorized g-xTB protocol.


## Labile nitrogen in boat-core construction

Neutral unspecified trivalent N in the reacting ring or bridging it is sampled
with temporary tetrahedral tags on proposal copies only. The existing conformer
budget is divided across N orientations; do not treat these as new enumerated
reaction paths or add permanent N stereochemistry to exported identities.
Boat proposals retain ET, disable K, enforce specified chirality and reuse the
recognized bridge-bounds correction. Inspect conformer `TemporaryNitrogenStereo`
for atom maps, temporary tags and budget allocation. Branch-specific improper
dihedral restraints protect the sampled N geometry and specified core centers
during boat cleanup, using the existing force constant/tolerance settings.
Original stereo and geometry acceptance remain authoritative. Invalid carbon
stereo must not be accepted because a neighboring N is invertible. Validate
failed cases and a successful control under a new source-bound isolated run;
do not hot-patch running deliveries or restart full acquisition implicitly.
