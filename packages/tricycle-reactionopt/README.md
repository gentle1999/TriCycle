# tricycle-reactionopt

`tricycle-reactionopt` builds a ReactionOpt profile from strictly validated mapped reaction SMILES. The default `ts_method = "rits"` feeds three independent branches: reactant conformer sampling, product conformer sampling, and a RitS pipeline that generates, filters, clusters, and selects TS conformers from mapped reaction connectivity.

For the maintained prospective ZINC recipe, configuration order, frozen-data
handoff, and rebuild boundaries, start with
[ZINC target-space generation](../../docs/zinc-target-space.md).

`reactionopt.enumerate-da` also generates fully atom-mapped Diels–Alder reaction SMILES candidates from multiple ene/diene substrate pairs and writes `mapped-reactions.csv` plus a same-stem `.audit.json` traversal record. By default, it preserves specified input E/Z constraints and enumerates unspecified, noninvertible product stereocenters. Invertible atoms receive no product stereochemical annotation and are not enumerated as separate stereoisomers. This step only creates candidate lists; it neither creates nor submits calculation jobs automatically. See the [reactionopt-enumerate-da skill](../../.agents/skills/reactionopt-enumerate-da/SKILL.md) and `configs/example-reactionopt-da-enumerate-request.toml`.

`reactionopt.screen-substrates` screens mounted ZINC stock files into ene/diene
collections using versioned chemical rules, including a rooted-radius bound on terminal alkyl
substituents without a heavy-atom limit or requirement that molecules be locally symmetric. The current policy excludes
benzene-ring sites, caps independent ene and accepted diene symmetry-class counts,
and limits atoms belonging to at least three perceived rings and whole-molecule
NonStrict rotatable-bond counts, and caps RDKit bridgehead atoms. It preserves source records
and hashes, reports exclusion counts, and performs no 3D sampling or reaction
enumeration. See the [rulebook](../../docs/substrate-screening.md) and
[operating skill](../../.agents/skills/reactionopt-screen-substrates/SKILL.md).
The alkyl gate uses `max_alkyl_radius`: the external attachment is layer zero
and the first branch carbon is layer one. With radius two, ethyl, isopropyl
and tert-butyl pass, while propyl fails; total branch carbon count is unrestricted.
The saturated acyclic branch includes C/H/F trees: partial and full fluorination
do not interrupt the carbon skeleton. H/F atoms do not add radius layers;
CF3 and C2F5 tails pass, whereas n-C3F7 tails fail at radius two.
`screening_rules.py` owns the graph predicates; `screening.py` owns the typed
request and streaming file execution; `screening_parallel.py` owns spawned
file workers and deterministic merging. Optional `workers` enables parallel full
scans through the same serial chemical evaluator. Default planning never opens NAS inputs.
The current request permits nitrile functional groups and C≡C ene centers, and
classifies each C/N diene path independently. For each perceived ring containing the central
single bond, exactly one flanking double bond in that same ring blocks the site.
The other double bond may belong to a different ring in a fused system; global
ring membership alone is insufficient. Another accepted site
retains the molecule subject to molecule-level site-count limits.
Diene constituent double bonds from all accepted paths do not count as independent ene sites.
Full-molecule symmetry merges equivalent bonds and paths, preserving isotopes,
charges and specified stereochemistry; reversed diene paths are also merged.
`ScreeningSites` retains every raw accepted path plus `ene_classes` and
`diene_classes`; its count properties and CSV counts report equivalence classes. Both
per-role caps and `max_total_sites` are one in the project request. Exactly one
class in total is required: ene `(1,0)` or diene `(0,1)`. Mixed `(1,1)` molecules
are rejected even though each per-role bound is met. Molecules with
accepted diene sites enter only the diene collection. Unrelated rings do not veto
a site under the diene topology predicate; the separate molecule-wide
`max_multi_ring_atoms` gate still applies. No scaffold-specific whitelist is required. O/S reacting atoms remain outside
scope. The product enumerator now consumes these same accepted sites, including
C≡C dienophiles, and enforces exactly one exclusive role class. `diels_alder.py`
owns canonical graph construction, all raw-path/orientation traversal, atom
mapping and stereo-aware product deduplication; `da_stereo.py` owns site-local
suprafacial parity constraints. The canonical Kekulé graph is fixed before
explicit hydrogen addition to prevent resonance-dependent path mismatches.

`multi_ring_atom_count` in `screening_rules.py` counts sanitized RDKit SymmSSSR
membership equivalent to `[R{3-}]`. `max_multi_ring_atoms` is a nonnegative integer;
the configured boundary is inclusive. It counts all atoms and fragments, including
aromatic atoms, rather than total rings or chemical bridgeheads. The screening
request records the cap, rule version and RDKit/source bindings. Enumeration uses
site predicates only and does not silently acquire this stock-population gate.

`rotatable_bond_count` in `screening_rules.py` explicitly uses RDKit
`NumRotatableBondsOptions.NonStrict` on sanitized source graphs before hydrogen
addition. `max_rotatable_bonds` is an inclusive nonnegative integer cap across
all fragments, applied to both roles; rejection records use
`too_many_rotatable_bonds`. The current value is bound in the screening requests.
It controls stock admission only and does not change enumeration or geometry
acceptance. Revised screening requires a fresh complete target-space rebuild.

`bridgehead_atom_count` explicitly uses RDKit `CalcNumBridgeheadAtoms` over the
whole sanitized source molecule. `max_bridgehead_atoms` is an inclusive
nonnegative cap; the current requests set zero. Both roles use the gate, with
`too_many_bridgehead_atoms` recorded after the rotatable-bond gate. Ordinary
epoxides, epoxides fused along one edge, fused steroid skeletons and spiro
junctions are not prohibited by this descriptor alone. Actual bridged frameworks
are excluded regardless of the presence of an epoxide. Enumeration still uses
site predicates only; this is a stock-population restriction.

`has_ring_ee_diene` owns the special `exclude_ring_ee_dienes` population gate.
The boolean flag excludes molecules with a neutral C/N conjugated diene whose
two double bonds are explicitly E and whose three bonds share one RDKit
perceived ring, at any ring size. It records `ring_ee_diene` after the bridgehead
gate. Open-chain E,E, cyclic E,Z/Z,Z and nonconjugated cyclic double bonds are
not rejected by this predicate. Both roles and all fragments are checked;
shared reaction-site enumeration predicates remain unchanged. This structural
exclusion does not constitute an s-cis accessibility calculation.

The enumeration schema `tricycle.reactionopt/da-candidates-v2` adds reacting atom
maps and ene bond order to CSV rows, and records expected/visited pathways and
stereo assignments in the audit sidecar. Defaults traverse all recognized
assignments; explicit limits mark outputs incomplete. `max_products_per_pair`
counts raw site/orientation pathways, and `max_isomers_per_product` counts
attempted stereo assignments per pathway, both before final deduplication.
Original atom identities, explicit hydrogens, spectator fragments and remote
specified non-invertible stereo are conserved. The existing invertible-center
exception still applies. Equivalent mappings collapse to one product,
while distinct stereoisomers remain separate. Only the shared site policy and
exclusive role counts are required at this boundary; ZINC population gates are
not reapplied implicitly. Primary [4+2] graph completeness is not evidence of
reactivity, conformer completeness or downstream elimination coverage. See the
[enumeration skill](../../.agents/skills/reactionopt-enumerate-da/SKILL.md).

RitS is a reaction-level TS generator consuming mapped reaction connectivity directly. Reactant conformers, product conformers, and RitS TS structures remain independent until final profile assembly. Select `ts_method = "product-backward"` explicitly to use the local `4+2-product-stretch` implementation instead. The two methods never fall back to one another.

Request parsing accepts current fields only. Profiles use `reaction_smiles`, `ts_method`, `sampling`, `rits`, `product_backward`, and `output_dir`; enumeration uses `output_dir`. Within `rits`, source/checkpoint assets are `code_artifact` and `checkpoint_artifact`, the container checkpoint path is `checkpoint_path`, and the upload directory is `input_directory`. Unknown fields and legacy spellings are errors.

## Input contract

Mapped reaction SMILES support two forms:

```text
reactants>>products
reactants>agents>products
```

The middle `agents` segment is accepted for format compatibility but does not participate in structure construction or RitS input. Both reactant and product sides must satisfy all of these conditions:

1. Every atom has a unique positive-integer atom map, such as `[C:101]` or `[H:102]`.
2. Reactant and product atom-map sets are identical.
3. A given atom map identifies the same element on both sides.
4. Hydrogens appear as separate, mapped `[H:<map>]` atoms bonded to their heavy atoms.
5. Neither implicit hydrogens nor hydrogen counts embedded in heavy-atom tokens such as `[CH3:1]` or `[NH2:2]` can substitute for separate hydrogen atoms.
6. Multiple molecular components use `.` separators; every atom in every component follows the complete-mapping and explicit-hydrogen requirements.

This example satisfies the contract:

```text
[C:1]([H:2])([H:3])([H:4])([H:5])>>[C:1]([H:2])([H:3])([H:4])([H:5])
```

These examples are rejected because hydrogens are implicit or are not separately mapped atoms:

```text
CC>>CC
[CH3:1][CH3:2]>>[CH3:1][CH3:2]
```

Parsing does not add hydrogens, guess atom maps, or repair unmapped atoms. It sorts both sides by atom map, checks atom counts, mapping sets, and elements, and derives forming/breaking bonds from the two bond matrices. Failed validation prevents conformer sampling and RitS inference submission.

## Product-backward profiles

Select `ts_method = "product-backward"` with `[product_backward]` and a required
`output_dir`; see [the runnable request](../../configs/example-reactionopt-product-backward-request.toml).
This mode is implemented directly in this package's
[product_geometry modules](src/tricycle_reactionopt/product_geometry/README.md).
It performs constrained product sampling, precursor stereo checks, forming-bond
stretching, path geometry filtering and TS RMS pruning. Unsupported mapped
4+2 topologies fail explicitly.

Product-backward parsing preserves the explicit Kekulé bond orders in mapped
reaction SMILES instead of letting RDKit reassign an aromatic resonance form.
This matters for annulene dienes: a mapped `C=C-C=C` reaction site must remain
that same four-atom path after parsing. The DA enumerator already writes the
reacting diene with explicit bond orders; lowercase aromatic notation at the
reacting site does not specify which Kekulé phase the TS path should use.
Product conformers are Kekulized again after embedding because RDKit can
aromaticize spectator rings during conformer generation. The mapped endpoint
bond-order check remains strict, and TS guesses retain the explicit graph.
Other reaction-profile modes retain their established parsing behavior.

Install the optional chemistry dependencies through the workspace:

```bash
uv sync --all-packages --extra product-backward --locked
uv run --all-packages --extra product-backward tricycle-agent plan reactionopt.profile configs/example-reactionopt-product-backward-request.toml
```

No external ReactionOpt package, Git checkout, Python executable path, source
manifest, or externally maintained worker is required. `product_backward.py` owns request
validation, local execution and profile assembly. The request exposes
`force_field`, `target_confs`, `num_threads`, `max_steps`, `fmax`,
`max_product_confs`, `product_rms_threshold`, `ts_rms_threshold`, and
`precursor_cache_dir`. The obsolete `optimize_reactant_endpoints` option is
rejected: there is no combined reactant embedding, optimization or R endpoint
construction. Product/TS geometry and precursor stereochemical constraints remain
enforced. All resolved product/TS parameters
are recorded. The profile boundary requires explicit mapped H, so no additional
hydrogens are generated. `sampling` overrides and nonempty `rits` settings are
rejected in this mode, as is the removed `python_executable` field.

Product-backward embedding first uses its configured distance-geometry settings.
If too few stereo-consistent conformers survive, it retries with ETDGv2 random
initial coordinates, retaining the seed, chirality enforcement, sampling controls
and attempt budget, then retains the existing ETDGv2/ETDG fallbacks. All recovery
attempts use `useBasicKnowledge=False` (no K), with experimental torsion preferences
enabled. The configured first attempt is unchanged. Each attempt records generated
and stereo-accepted counts in the returned molecule's `EmbeddingAttempts`
property. An empty initial product pool fails explicitly with these diagnostics,
before boat sampling. An empty product result is not retried with identical
parameters. A final structure-aware ETDGv2 recovery uses corrected local bounds
only for recognized neutral N/O/S-bridged bicyclo[2.2.1] motifs. It permits
pyramidal matched neutral nitrogen and compressed bridge angles in
the proposal matrix, preserves bonded-pair bounds, and retains chirality
checks and all downstream acceptance criteria. See the
[geometry guide](src/tricycle_reactionopt/product_geometry/README.md) for motif
scope, element-specific proposal envelopes, exclusions and failure handling.
The profile saves a complete recovery/matrix ledger in `embedding.json` on
success or failure. This recovery does not relax geometry or stereochemical filters.

Live execution needs no RitS adapter. It retains `product-backward/request.json`,
`execution.log`, and `result.json` inside `output_dir`, including failure evidence.
Reusing that execution directory is rejected; retries require a new output path.
Profile exports contain paired P/TS conformers. Reactant precursors are sampled
independently and exported individually under `product-backward/precursors/`,
with cache receipts and mapped coordinates in `precursors.json`. No combined
reactant XYZ or artificial relative pose is generated. Precursor failures are
recorded without rejecting otherwise valid product-derived TS guesses.
Original atom maps and full precision coordinates are
retained in the result JSON; SDF/XYZ use their standard output precision.
Per-path metadata, local implementation hashes and numerical-library versions
are recorded. Missing diagnostic values (NaN/Infinity) become JSON null;
nonfinite coordinates fail explicitly.

**The TS `Energy` property is inherited from the product and is not a TS energy.**
This mode does not rank candidates by DPA/g-xTB TS energy, prove a saddle point,
or submit optimization jobs. Downstream selection must use the separately
selected energy/optimization protocol.

### Independent precursor cache

`precursor_cache_dir` explicitly selects a shared persistent cache. When omitted,
a profile uses its output's `precursor-cache/`; a batch uses
`output_dir/precursor-cache/`. Use one explicit directory to reuse precursors
across separate runs. Dry-run planning does not access this cache.

Cache identities use canonical isomeric molecular graphs with explicit hydrogen,
charge and isotope identity, independent of reaction partner, atom order and map
numbers. Keys include sampling parameters, retry budget, source hashes and
numerical-library versions. Retrieval restores the request's atom order/maps and
checks finite coordinates, energy and original stereochemistry. Records include
atomic payload checksums. Invalid entries are reported, never silently reused.
POSIX per-key file locks prevent duplicate work across processes; atomic writes
and OS-released locks permit interruption recovery. Never delete a live cache.

Each cache miss samples one connected molecule using the established force-field
protocol in a disposable process. Native aborts remain isolated precursor failures.
Per-substrate attempts and exhausted failures are retained, so every pairing does
not retry the same failed precursor. Batch retry budgets apply to these independent
attempts; profiles use two retries. No cross-fragment embedding, force-field energy,
relative positioning or Cartesian conformer-product enumeration is performed.
Cached conformers are independent structures, never TS coordinate inputs.

### Process-parallel acquisition preparation

`python -m tricycle_reactionopt.product_backward_batch plan request.toml` validates
a batch request without reading the route ledger, loading chemistry libraries or
running calculations. `run request.toml` consumes the complete ordered
`enumeration_batch` route CSV. Bind `routes_csv`, `output_dir`, `gxtb_binary`, its
`gxtb_sha256`, `workers`, `energy_timeout`, `max_retries` and `[product_backward]` explicitly.
The batch requires `product_backward.num_threads=1`. Supervisor threads manage
at most `workers` independent spawned child processes; chemistry runs only in
those children, each with native numerical threads pinned to one. A native
crash affects only its route, without invalidating a shared process pool.
`max_retries` defaults to 2 (at most three attempts in total). Both ordinary
route errors and abrupt process exits are retried with identical parameters in
fresh processes. Every attempt retains logs, exit code and signal evidence.
When geometry generation returns or raises a Python exception, `embedding.json`
also records its embedding attempts and structural bounds corrections. Native
process aborts may prevent that write; their signal/log evidence remains
separate from chemical rejection.

This opt-in workflow calls the same local product-backward geometry pipeline,
then evaluates its accepted TS candidates using `xtb --gxtb --sp`. It keeps the
lowest finite successful TS single-point energy, breaking ties by candidate
index. Inherited product energies never determine the selected TS. Failed
single points are retained; a route without any valid energy has no selected
XYZ. Neutral mapped atom order and existing geometry/stereo checks are retained.
These are ranked initial guesses, not optimized or verified saddle points.

`--limit N` executes at most N pending routes for a pilot and leaves the batch
partial. Repeating `run` verifies request, source, environment, binary and cached
artifact bindings before continuing uncompleted routes. Exhausted terminal
failures are not retried automatically; restarting does not reset attempt counts.
Each route retains compressed candidate geometries,
single-point output, energies, process ID and exception evidence. An interrupted
unverified XYZ is archived outside the submission set before that route resumes.
Do not delete a coordinator lock without first confirming its process is gone.

For an authorized newly sampled acquisition ledger, the batch runner supports
`--recover-from <inactive-output> --allow-route-reselection`. It verifies and
imports unchanged matching reaction identities, including terminal failures and
unfinished attempt histories, while new identities stay pending. It remaps route
indices and XYZ paths without rewriting original evidence. Geometry, enumeration,
runtime, binary and numerical bindings remain strict; only the supervisor and
unused stock-selection module may differ. The receipt records this comparison
scope and all matching/new/excluded counts. A new precursor cache path is allowed;
copied inactive entries still undergo native identity and checksum verification.
Stopping an active predecessor requires authorization and an inactivity receipt.

After an authorized supervisor repair, `run request.toml --recover-from <source>`
imports an inactive run into a new output directory. It verifies and reuses
successful records, preserves failed/interrupted attempts and their retry counts,
and retains original bindings in `recovery.json`. Only the batch supervisor
implementation, output directory and retry budget may differ; chemistry code,
environment, route ledger, model/executable bindings and numerical settings must
match. Original run records remain untouched. Subsequent resumes omit
`--recover-from` and use the new request unchanged.
An explicitly authorized concurrency change additionally requires
`--allow-worker-change`. It permits only the `workers` binding to differ;
numerical thread counts and all scientific settings remain fixed. Recovery
preserves exhausted failures byte for byte and never resets their retry budget.
An explicitly authorized screening exclusion may use `--allow-route-subset` with
`--recover-from`. The destination CSV must be a nonempty subset of the original
reaction identities, with every field unchanged except contiguous local indices.
Source CSV hashes, scientific bindings, and reused artifacts remain verified.
Selected XYZ paths and terminal indices are remapped; attempt evidence and retry
counts are retained. `recovery.json` records original bindings, index mappings
and excluded counts. This option cannot alter a reaction or relax geometry rules.


`selected-routes.csv`, `failed-routes.csv`, `xyz/` and `manifest.json` distinguish
selected-pair coverage from successfully generated-guess coverage. Only verified
selected XYZ files feed the separate DPA preparation capability. This module
neither prepares Bohr submissions nor starts DPA optimization.

## From reaction SMILES to a RitS profile

```mermaid
flowchart TD
    A["mapped reaction SMILES<br/>complete explicit H + atom maps"] --> B["Parsing / strict validation<br/>sort by atom map"]

    subgraph GEN["1. Candidate generation"]
        direction TB
        R1["Reactants<br/>RDKit ETKDGv3"]
        P1["Products<br/>RDKit ETKDGv3"]
        T1["TS<br/>fork run_ts_pipeline.py<br/>calls RitS candidate generator"]
    end

    subgraph GEO["2. Geometry processing"]
        direction TB
        R2["Reactants<br/>UFF / MMFF94 / optional gfnff"]
        P2["Products<br/>UFF / MMFF94 / optional gfnff"]
        T2["TS<br/>retain RitS coordinates<br/>no RDKit force field"]
    end

    subgraph STEREO["3. Stereochemical constraints"]
        direction TB
        R3["Reactants<br/>ETKDG enforceChirality"]
        P3["Products<br/>ETKDG enforceChirality"]
        T3["TS<br/>mapped tetrahedral / E-Z filter"]
    end

    subgraph SELECT["4. Diversity and energy selection"]
        direction TB
        R4["Reactants<br/>energy window + greedy RMSD"]
        P4["Products<br/>energy window + greedy RMSD"]
        T4["TS<br/>Kabsch complete-linkage<br/>medoid + staged g-xTB"]
    end

    subgraph POOL["5. Branch outputs"]
        direction TB
        R5["reactant conformer pool"]
        P5["product conformer pool"]
        T5["selected_xyz<br/>TS conformer pool"]
    end

    B --> R1
    B --> P1
    B --> T1

    R1 --> R2 --> R3 --> R4 --> R5
    P1 --> P2 --> P3 --> P4 --> P5
    T1 --> T2 --> T3 --> T4 --> T5

    R5 --> Z["Only aggregation point<br/>assemble ReactionOptProfile"]
    P5 --> Z
    T5 --> Z
    Z --> O["profile.json + SDF/XYZ<br/>restore and preserve original atom maps"]
```

Each stage groups comparable functions across independent branches. Alignment does not imply shared implementations or mandatory parallel execution. Current Python orchestration may invoke branches in a fixed order. The TS branch's `run_ts_pipeline.py` is maintained in a RitS fork and is not part of the official release. Its final selected output, rather than raw RitS candidates, supplies the TS results.

### 1. Parsing and strict validation

`ReactionProfileRequest` represents the profile request. `Reaction.from_rxn_smiles(...)` constructs `Reaction` and endpoint `Species`, preserving original mapped SMILES, molecular components, atom maps, and explicit hydrogens.

Validation requires complete inputs: it never adds hydrogens, guesses maps, or automatically maps atoms. After sorting by atom map, it stores reactant/product bond matrices and forming/breaking bonds. This connectivity supplies RitS inputs; endpoint 3D coordinates are not required.

### 2. Branches A/B: independent reactant and product conformers

The reactant and product sides independently use `ConformerSamplingConfig`. Defaults are identical, but candidate conformers, coordinates, and random sampling results are not shared. The entry points are `Reaction.sample_reactant_conformers(...)` and `Reaction.sample_product_conformers(...)`. The profile builder neither combines both sides into one sampling task nor sends either side's coordinates to RitS:

- `reactant_conformers`: the combined reactant-side conformer pool.
- `product_conformers`: the combined product-side conformer pool.

Within one side, multiple `.`-separated components may be combined into a single RDKit structure to generate that side's pool. This is an internal branch representation; it does not combine reactant and product pools or pass their 3D coordinates to RitS.

Each side follows these steps:

1. Use RDKit ETKDG embedding on the complete explicit-hydrogen graph to attempt the target number of 3D conformers. An empty result or exception triggers random-coordinate embedding. If that still yields no conformers, fail explicitly instead of inventing linear coordinates for optimization.
2. Optimize candidate geometries with UFF or MMFF94; GFN-FF is available when its optional dependencies are installed and requested.
3. Remove high-energy or duplicate conformers using the optimized energy window and RMSD threshold.
4. Retain the resulting pool with atom maps.

#### RDKit and RitS sampling responsibilities

RDKit endpoint branches do not reuse `run_ts_pipeline.py` or copy RitS TS postprocessing. Both generate multiple candidates and select by energy/structural difference, but their implementations and targets differ:

| Stage | RDKit reactant/product branches | Reaction-level RitS TS pipeline |
| --- | --- | --- |
| Generation | `ETKDGv3` + `EmbedMultipleConfs` produce 3D conformers | RitS generates TS candidates from mapped reaction connectivity |
| Geometry optimization | UFF/MMFF94 per candidate; optional Python `gfnff`/ASE optimizer when requested | Uses RitS TS coordinates without these RDKit force-field optimizers |
| Stereochemistry | `enforceChirality=True` constrains embedding; this is not mapped tetrahedral/E-Z output filtering | Pipeline mapped tetrahedral/E-Z stereo filter |
| Diversity | Sort by force-field energy, then greedily deduplicate aligned RMSD under `rms_threshold` and `max_conformers`; currently compares whole-molecule coordinates | Heavy atoms by default, complete-linkage clustering using Kabsch RMSD, then a medoid per cluster |
| Energy selection | UFF/MMFF94/GFN-FF optimizer energies with optional `energy_window`, not g-xTB energies | Configured `xtb --gxtb --sp` medoid prescreening followed by staged evaluation of retained cluster members |
| Output | `reactant_conformers` or `product_conformers` | Lowest-energy TS conformer per retained cluster in `selected_xyz` |

RDKit branches implement their own generation, force-field energy ordering, and RMSD deduplication. They do not perform RitS-specific TS generation, mapped tetrahedral/E-Z filtering, complete-linkage/medoid clustering, or staged g-xTB ranking. RitS does not read RDKit endpoint coordinates. `gfnff` is an optional endpoint conformer optimizer; `g-xTB` is the TS cluster selection's `xtb --gxtb --sp` single-point evaluation.

If requested GFN-FF cannot initialize a molecular graph despite installed dependencies, the implementation records the failure and falls back to UFF. Missing GFN-FF dependencies are a configuration error. This fallback affects only reactant/product optimization; RitS remains the sole TS generator.

Pool sizes depend jointly on `sampling.target_conformers`, `sampling.max_conformers`, the energy window, and the RMSD threshold. Reactant and product pools need not have equal sizes.

#### Fork pipeline ownership and runtime inputs

`scripts/run_ts_pipeline.py` is added and maintained in the RitS fork used by this project, outside the official RitS release. It can reuse official models, checkpoints, and candidate generators; its candidate organization, stereo filtering, clustering, and g-xTB ranking are defined by the fork. Downloading official RitS alone does not provide this entry point.

`code_artifact`/`input_directory` must point to the fork checkout containing that script. Reproducible provenance should record the fork repository and commit as the pipeline code source. The model revision in [RitS model assets](../tricycle-rits/src/tricycle_rits/assets/rits-model.toml) identifies the default model/checkpoint source, not `run_ts_pipeline.py`.

`RitsInferenceConfig()` and `from_mapping()` read default `source_repository` and `source_revision` from the same model asset configuration. Explicit request values take precedence; Python source stores no separate revision.

### 3. Branch C: reaction-level RitS TS pipeline

`RitsTransitionStateInput` defines the RitS input boundary:

- Original mapped `reaction_smiles`.
- Atom-map-sorted `reactant_smiles`.
- Atom-map-sorted `product_smiles`.
- `RitsInferenceConfig`, whose `[rits.pipeline]` contains `run_ts_pipeline.py` parameters.

It contains no `reactant`/`product` 3D molecules. `Reaction.build_profile(...)` can start this branch directly from parsed connectivity, calling `sampler.sample(request)` once for the entire reaction. `RitsInferenceConfig.n_samples` controls raw TS candidate count; stereo filtering, clustering, and energy selection determine the final count.

The RitS adapter:

- Calls `tricycle_rits.commands.build_ts_pipeline_command` from `RitsInferenceConfig`.
- Writes one mapped reaction to the pipeline's `--reactions` file; the pipeline then invokes the RitS generator.
- Uses pipeline stereo filtering, Kabsch RMSD clustering, and g-xTB ranking without sending reactant/product XYZ to RitS.
- Pins and records RitS source revision for traceable inference.
- Reads `selected_xyz` and `summary.json`, parsing selected XYZ into TS structures.
- Checks TS atom counts, elements, and ordering against the reactant template, then copies mapped template topology and atom maps.

The fork's preprocessing requires consecutive maps `1..N`. Only in temporary worker input does the adapter renumber original maps in ascending order, preserving profile semantics. After reading `selected_xyz`, it restores user atom maps from the original reaction template. All three final pools and `profile.json` therefore use the original mapping.

By default, `run_ts_pipeline.py`:

1. Generates `n_samples` TS candidates from mapped connectivity with RitS.
2. Filters stereochemical constraints using mapped tetrahedral/E-Z signs.
3. Performs complete-linkage Kabsch RMSD clustering on heavy atoms and identifies cluster medoids.
4. Evaluates medoid g-xTB single-point energies and retains clusters within the reaction-specific energy window.
5. Evaluates all members of retained clusters with g-xTB and selects each cluster's lowest-energy member.

Here, g-xTB is a pipeline-configured `xtb` executable supporting `--gxtb`. It is not the GFN2-xTB checkpoint's training energy reused as a runtime energy. RitS generates TS directly from endpoint connectivity without manual TS guesses. The RitS mode never falls back to product-backward; the alternative must be selected explicitly in a separate request.

### 4. Final profile assembly

The three branches combine into `ReactionProfile` only after completion. Before assembly there are no structural-data dependencies between branches. The profile contains three independent structure collections:

```text
ReactionProfile
├── reaction                    # Mapped reaction and bond changes
├── reactant_conformers         # Independent reactant-side conformer pool
├── product_conformers          # Independent product-side conformer pool
└── transition_state_conformer_set  # Reaction-level RitS TS pool
```

`ReactionProfile.atom_map_numbers` defines global reaction atom order. Every molecule in every pool must use exactly those maps and that order. `profile.json` stores top-level `atom_map_numbers` and `atom_order`, plus complete mapping, elements, and bond changes in `reaction`. SDF preserves molecular atom properties. XYZ contains only elements, coordinates, and atom order, so restoring maps requires `profile.json` or the original reaction template.

Profiles store branch results without automatically generating `pre/ts/post` paths. Downstream components needing bond matrices, difference structures, or stereochemical references can separately call `build_reaction_path_context()` for `ReactionPathContext`; it is not an input to the current RitS sampler. Legacy path-guess APIs are outside the reaction-level profile workflow, preventing silent fallback to old TS strategies.

## Call graph

```text
ReactionOptPlugin.plan_profile(...)
└─ Reaction.from_rxn_smiles(...)
   └─ Reaction.plan_rits_jobs(...)
      └─ RitsInferenceConfig.to_bohr_job(...)
         └─ build_ts_pipeline_command(--reactions, --generate, ...)

ReactionOptPlugin.execute_profile(..., sampler, ...)
├─ plan_profile(...)                  # Validate and create one reaction-level plan
├─ Reaction.from_rxn_smiles(...)
└─ Reaction.build_profile(...)
   ├─ sample_reactant_conformers(...)
   │  └─ sample_conformer_ensemble(reactants, ...)
   ├─ sample_product_conformers(...)
   │  └─ sample_conformer_ensemble(products, ...)
   └─ sample_transition_states(sampler, ...)
      ├─ RitsTransitionStateInput(...)
      ├─ sampler.sample(request)       # Once per reaction; adapter runs full pipeline
      ├─ Validate RitsTransitionStateResult return type
      └─ normalize_transition_state_structures(...)
```

`plan_profile` performs no conformer sampling. It creates one reaction-level RitS pipeline job description, defaulting to `outputs/reaction-ts-pipeline`, and records the mapped reaction content to write to `inputs/reaction.smiles` in plan parameters. During live execution, the adapter stages this file and invokes `run_ts_pipeline.py` internally.

Samplers must implement `sample(request)` returning `RitsTransitionStateResult`; ordinary callables and bare structure lists do not satisfy the interface.

## Planning and execution boundary

The profile workflow separates deterministic local logic from external inference:

- `plan_profile(...)` parses/validates the reaction and generates a JSON-safe ReactionOpt/RitS job plan. Its default path reads no credentials, sends no network requests, and submits no jobs, supporting local development, review, and dry-run.
- `execute_profile(...)` requires an explicitly injected RitS sampler adapter in `rits` mode and executes independent reactant, product, and reaction-level TS branches. In `product-backward` mode it executes the local product/TS pipeline and separately caches individual precursor ensembles. Results can be written to a specified output directory.
- `RitsInferenceConfig` holds model, image, resources, sample count, `run_ts_pipeline.py` parameters, and provenance. A default configuration describes a job; it does not mean submission has occurred.

Pipeline `device` must use an upstream generator-supported name such as `cuda:0` or `cpu`, not `auto`: `run_ts_pipeline.py` passes it to `generate_reaction_queue.py`.

Typical dry-run:

```bash
uv run --frozen --all-packages tricycle-agent plan \
  reactionopt.profile \
  configs/example-reactionopt-profile-request.toml \
  --run-id profile-smoke
```

This produces plan JSON only. Live execution requires an application-registered `reactionopt_profile_adapter` that injects actual RitS execution. The plugin hardcodes no cloud platform, credentials, or network client.

## Outputs

A successful `ReactionProfile` contains at least:

- The original reaction and verified complete atom mapping / explicit-H annotations.
- An independent reactant conformer pool.
- An independent product conformer pool.
- A reaction-level RitS TS conformer pool.
- RitS configuration, sampling metadata, and adapter-supplied job/source information when available.

With an output directory and `file_format="both"`, the layout is:

```text
<output_dir>/
├── profile.json
├── reactants.sdf
├── reactants.xyz
├── products.sdf
├── products.xyz
├── transition_states.sdf
└── transition_states.xyz
```

`transition_states.sdf` and `transition_states.xyz` contain selected TS conformers from `run_ts_pipeline.py`, not all unfiltered candidates. Adapter-returned pipeline `summary.json`, cluster, and energy provenance remain in profile metadata. Profiles do not create `paths/` by default because they do not artificially bind one reactant, TS, and product conformer into a path.

## Development and validation

Run from the repository root:

```bash
uv run --frozen --all-packages pytest
uv run --frozen --all-packages ruff check .
```

See [`configs/example-reactionopt-profile-request.toml`](../../configs/example-reactionopt-profile-request.toml). Implementation and tests:

- [`src/tricycle_reactionopt/reaction_profile.py`](src/tricycle_reactionopt/reaction_profile.py): reaction parsing, independent endpoint pools, and profile assembly.
- [`src/tricycle_reactionopt/conformers.py`](src/tricycle_reactionopt/conformers.py): endpoint conformer sampling and deduplication.
- [`src/tricycle_reactionopt/rits.py`](src/tricycle_reactionopt/rits.py): RitS pipeline configuration/commands, `LocalRitsPipelineSampler`, and TS parsing.
- [`tests/`](tests/): complete explicit hydrogens, complete mapping, independent endpoint branches, pipeline commands, atom-map restoration, dry-run, and output round trips.

## Unsupervised substrate collection selection

`substrate_selection.py` selects actual stock molecules from a complete strict
screening result. It groups accepted records by canonical isomeric SMILES,
retaining distinct specified enantiomers, diastereomers and E/Z forms. Only
identical stereoisomer graphs share duplicate-source counts. Each distinct
stereoisomer is weighted equally. Chirality-aware radius-three ECFP bit vectors are
clustered using sparse BisectingKMeans with Euclidean distance. Each cluster
contributes its actual nearest-centroid molecule, with stable isomeric-SMILES
order breaking ties. This is not Tanimoto/Butina clustering.

The request specifies `screening_dir`, `output_dir`, `ene_count`, `diene_count`,
`random_seed`, `fingerprint_bits`, `fingerprint_threads`, `fingerprint_chirality`,
`n_init` and `max_iter`. `fingerprint_chirality` defaults to true.
It accepts no historical-reference or anchor input. Selection lists and source
hashes are frozen before an offline historical comparison can read them. The
original accepted records remain in the screening outputs; clustering does not
change chemical admission rules. Install the package's `clustering` extra for
its SciPy/scikit-learn dependencies.

```bash
python -m tricycle_reactionopt.substrate_selection /path/to/request.toml
python -m tricycle_reactionopt.substrate_selection /path/to/request.toml --live
```

The first command plans without reading the screened collection. Live selection
requires a fresh output directory and writes stereoisomer pools, sparse ECFP6
matrices, cluster assignments/centers, selected CSVs with reaction-site counts, and a source-bound selection
record. CSVs contain both `isomeric_smiles` (selection identity) and
`connectivity_smiles` (stereo-independent historical matching); pool reports
separate stereoisomer and connectivity counts. Fixed-size clustering does not
guarantee selecting every stereoisomer of a connectivity. Failed selections preserve their error state; completed outputs are
never overwritten. The separate analysis environment provides the pinned
`chemical-space` group for a reproducible selection/projection workflow.

The selected role pools must have disjoint connectivity identities before the
selection is frozen. Original source provenance and strict revalidation remain
mandatory; historical molecules cannot supply selection anchors.

## Structural substrate classes

`substrate_classes.py` owns site-bound structural labels and the versioned
792-cell primary catalog, including globally `011`/`110` paths admitted by the
ring-relative screening predicate. `classify_substrates.py` annotates complete screened or frozen
stereoisomer pools using these runtime predicates and bounded file workers.
It preserves every candidate and its provenance, annotates the previous selected
lists without replacing them, and performs no new sampling. See the
[classification contract and procedure](../../docs/substrate-classification.md).

Classification accepts exactly one input kind: `screening_dir` for a complete
current strict scan, or `pool_dir` for complete frozen stereoisomer pools. Direct
screening input deduplicates only identical canonical isomeric graphs using the
shared native pool builder, retains duplicate provenance counts and specified
stereo, and performs no preliminary clustering or representative selection.
Rule, RDKit, source hash and conservation checks precede downstream sampling.
Use `configs/zinc-substrate-classification.toml` for the current input binding.

## Stratified MaxMin substrate selection

`stratified_substrate_selection.py` selects directly from a successful complete
structural classification. It is a separate selection policy from centroid
clustering: class quotas use a capped minimum followed by square-root weighting,
and each class uses RDKit MaxMin with Tanimoto distance on chiral ECFP6. It does
not change the classified candidate pools. An explicitly configured fixed list
reserves part of each total role budget; it is not a MaxMin seed or a prior weight.

The TOML request specifies `classification_dir`, a fresh `output_dir`,
`ene_count`, `diene_count`, `minimum_per_class`, `random_seed`, `fingerprint_bits`,
`fingerprint_chirality`, `workers` and `batch_size`. See
[`configs/zinc-stratified-maxmin-selection.toml`](../../configs/zinc-stratified-maxmin-selection.toml).
Planning does not read classification inputs:

```bash
python -m tricycle_reactionopt.stratified_substrate_selection /path/to/request.toml
python -m tricycle_reactionopt.stratified_substrate_selection /path/to/request.toml --live
```

Optional `fixed_substrates_csv` and `fixed_substrates_sha256` must be supplied
together. The CSV has exactly `role,substrate_id,smiles,screening_reason` columns.
Use `accepted` for normal admission; any exception requires explicit protocol
authorization and the exact current evaluator reason in this checksum-bound
list. Fixed molecules still need a supported unique reacting-site class and
must satisfy the role's heavy-atom cap. Preserve registry IDs as
`fixed_substrate_id`; do not fabricate ZINC identifiers for external sources.
Duplicate canonical isomeric graphs or IDs within a role fail validation.

Optional `excluded_substrates_csv` and `excluded_substrates_sha256` bind exact
role-specific isomeric identities to omit before quota allocation and MaxMin.
The CSV requires `role,isomeric_smiles,reason` and may contain further evidence
columns. Excluded fixed identities must also be removed from the fixed registry;
a fixed/excluded conflict fails validation. The selection record reports the
exclusion counts and binds the CSV checksum. This excludes individual graphs;
it does not alter chemical admission rules or exclude their entire class.

`ene_count` and `diene_count` remain final totals, including fixed rows. Before
quota allocation, remove exact fixed identities from the stock inventory and
subtract the number of fixed rows from the corresponding target. Apply the
unchanged minimum/square-root/MaxMin method to this residual inventory and
budget, then merge the fixed rows exactly once. Fixed rows do not count toward
the residual stock class minimum or enter MaxMin distance initialization.
Report residual `quota`, separate `fixed_quota`, and combined `total_quota`.

For inventory N in a class, the base quota is `min(minimum_per_class,N)`.
Remaining seats use fixed weights `sqrt(N-base)`. Saturated classes are capped
and their excess redistributed before deterministic largest-remainder rounding;
class IDs break exact remainder ties. A target below the sum of base quotas or
above total inventory fails. Empty theoretical cells receive no seats.

Candidates are ordered by canonical isomeric SMILES. Independent 31-bit class
seeds are derived from SHA256 of `random_seed:role:class_id`, so process scheduling
cannot change selection. Classes run in separate processes, with one fingerprint
thread each. When a quota equals inventory, all members remain in lexical order;
otherwise `LazyBitVectorPick` returns their MaxMin selection order. Fingerprint
collisions never merge molecular records. Distinct stereoisomers remain separate
candidates, although a limited quota need not retain every stereo form.

Outputs include all theoretical class quotas, selected role CSVs and per-class
checkpoints, and `selection.json` binding inputs, code, RDKit, method and output
hashes. Selected rows retain ZINC/source provenance and primary class IDs,
pick rank, class seed, minimum distance to earlier picks, and ECFP6 on-bit indices.
The first CSV column is the original `zinc_id` (empty for fixed registry rows);
`fixed-<role>.csv` preserves fixed provenance and named exceptions separately.
The merged role table labels these rows `selection_mode=fixed`; their pick rank
is zero and no MaxMin distance is asserted. Synthetic hash `structure_id`
and nested `features_json` values from source pools are omitted. Detailed
classification features remain in the classified source pool.
Molecular uniqueness still uses canonical
isomeric SMILES, preserving distinct source stereoisomers.
The first pick has no earlier-pick distance. For all-member classes the reported
distances refer to lexical order, not a MaxMin trajectory. Strict admission and
class membership are revalidated on every selected original stock molecule.
Failure preserves partial class outputs; restart requires a fresh output.
Fixed-list selections mark `historical_prior_used=true` and explicitly describe
the revalidation scope; they must not be described as history-independent.
Analysis entry points requiring history independence reject them. Use a report
that distinguishes fixed members from newly sampled stock members.

For a completed-result preference that preserves prospective diversity, first
freeze the normal MaxMin selection with exclusions. Then call
`tricycle_reactionopt.success_preserving_selection.promote_successes` with that
baseline, either a frozen earlier selection or the baseline's frozen classified
pool, and a checksum-bound CSV with `role,isomeric_smiles` success keys. An
earlier selection must use the same fingerprint, classification version and
screening rules. Classified-pool candidates must match the baseline's exact
classification and SQLite hashes; only successful structures admitted to that
pool can be promoted, preserving their original stock provenance. This permits
reusing successful structures after a screening-rule revision without treating
an old selection as if it used the new rules. For each class, the promotion replaces only nonfixed,
unsuccessful baseline rows with successful candidates from that class. It
accepts a replacement only if the class's minimum pairwise ECFP6 Tanimoto
distance remains at least its baseline value. Class quotas and role totals stay
fixed. The final output records each class's before/after distance and success
count; promoted rows have `selection_mode=success_swap`. Fixed members and the
original MaxMin baseline remain available as separate evidence.

If a selected stock molecule demonstrably fails stereochemistry-preserving
embedding, `python -m tricycle_reactionopt.embedding_replacement request.toml`
can replace exactly that nonfixed member with a molecule from the same frozen
classified pool and class. The request names `source_selection_dir`,
`failed_sampling_json`, `output_dir`, `role`, `failed_zinc_id`, and
`replacement_zinc_id`. The command verifies the failure, source and classified
pool hashes, reruns the established ReactionOpt conformer sampler for the
candidate, and requires that the class minimum ECFP6 distance does not fall.
It writes a new selection and provenance manifest; it never edits the source
selection. Substrate QM acceptance remains a separate calculation gate.
Selection is frozen before subsequent comparison, and the original classification
and prior selected lists remain unchanged. No extra clustering dependencies are
required. This output uses `stratified-substrate-selection-v1`; consumers must
explicitly support this schema rather than treating it as centroid-cluster output.

## Post-screening heavy-atom tail truncation

`substrate_sizes.py` profiles complete classified inventories and applies an
explicit or empirical-percentile heavy-atom cap after chemical admission and before class counts and
sampling quotas are recomputed. All molecular fragments contribute to RDKit
`GetNumHeavyAtoms`; explicit or isotopic hydrogens do not count. The gate retains
`heavy_atom_count <= cap`, including all ties at the boundary. A profiling
percentile uses the inverse empirical CDF (nearest-rank) of distinct admitted
stereoisomers within each role. Percentile ties can retain more than the nominal
fraction. For automatic role-specific P95, set `quantile_probability = 0.95` in
[`configs/zinc-heavy-atom-truncation.toml`](../../configs/zinc-heavy-atom-truncation.toml).

```bash
python -m tricycle_reactionopt.substrate_sizes profile \
  --classification /path/to/full-classification --out /path/to/new-profile --live
python -m tricycle_reactionopt.substrate_sizes truncate /path/to/truncation.toml
python -m tricycle_reactionopt.substrate_sizes truncate /path/to/truncation.toml --live
```

Without `--live`, both commands plan without opening source collections. The
truncation request has `classification_dir`, a fresh `output_dir`, and `workers`.
Choose either `quantile_probability` in `(0,1]` or both explicit
`ene_max_heavy_atoms` and `diene_max_heavy_atoms`; mixed modes are rejected.
Percentile mode recomputes both caps from the complete current admitted role
inventories on every run, rejects already size-truncated input, and records
the full histograms and derived caps. It never reuses a previous inventory cap. Frozen source hashes,
classification predicates and RDKit must match. Retained molecular graphs and
their site-bound class labels are unchanged, so verified labels are reused;
this is equivalent to classifying the retained graphs after size truncation.
Recompute the complete class-count table, including zero cells, and quotas from
the retained population. Never reuse the pre-truncation class proportions.

Outputs are a new classified SQLite pool with per-molecule `heavy_atom_count`,
a source-row-bound `sizes` table covering every original candidate, complete and
nonempty class-count tables, and `classification.json` recording role-specific
removed/retained counts, caps, provenance and hashes. Existing full inventories
and selected lists remain unchanged. Point the stratified selection request at
this new classification directory; the selected CSVs include heavy-atom counts
for direct size verification. This post-screening population gate does not alter
the versioned chemical screening predicates. Failures preserve partial outputs;
recovery requires a fresh destination.

## PBS substrate quantum chemistry campaign

`tricycle_reactionopt.substrate_qm` runs a frozen ene / diene selection
through the existing `sample_conformer_ensemble` implementation. Both role
tables must be nonempty; the first row of each role is used for smoke checks.
Each PBS array element handles one substrate, including all retained conformers.
The worker uses local `/tmp` scratch, copies inputs and logs to its run record,
and records a separate result for every conformer. It uses Gaussian 16
`B3LYP/def2SVP Opt Freq EmpiricalDispersion=GD3BJ` on 16 cores with 32 GB,
then ORCA 6.1 `WB97M-V/def2-TZVPP` single points on 16 cores with
`%maxcore 4000`. The ORCA input retains `RIJCOSX def2/J TightSCF DefGrid3
NoAutoStart` and the 300-cycle SCF cap used in prior successful jobs.

Prepare a new task run directory with `python -m
tricycle_reactionopt.substrate_qm prepare RUN_DIR ENE_CSV DIENE_CSV`. The
command copies and hashes the two selected CSVs and binds the source modules.
Stage the current `tricycle-core`, `tricycle-reactionopt`, and `tricycle-rits`
package sources under `RUN_DIR/source/` before preparing. `submit RUN_DIR`
submits the two smoke indices (first ene and first diene). Inspect their
`results/*/status.json`, Gaussian logs and ORCA outputs. Only after both smoke
jobs have a validated ORCA single point does `submit RUN_DIR --batch` submit
the full PBS array. The batch gate is enforced in code and submission receipts
remain in the run directory. The array worker skips substrates already marked
complete by smoke. Jobs use the low-priority `pool` queue on node1–24; the
array has no concurrency slot limit.
ORCA uses OpenMPI 4.1.8 from the `orca/6.1.1` module and forces its single-node
`ob1`/`self,vader` shared-memory transport, avoiding the cluster's unreliable
InfiniBand/UCX initialization path. The worker rejects a PBS allocation that
spans more than one node.

The Gaussian gate requires normal termination, completed optimization, a
complete vibrational-frequency set, and every frequency strictly above zero.
Only then is the final optimized orientation written to ORCA. Gaussian or ORCA
failures remain in each conformer's status and output files; no protocol
parameter is changed automatically. An incomplete substrate may be rerun with
the same worker command and index after inspecting the failure record.

`tricycle_reactionopt.substrate_qm_recovery` handles a separately authorized
failure rescue. Its `prepare RECOVERY_DIR SOURCE_DIR FAILURE_AUDIT_JSON` command
checks the original source and each audited status hash before writing a new
request and PBS launcher. Stage copies of the original bound package sources in
`RECOVERY_DIR/source/`, then add the recovery module there; the original run
must remain untouched. The recovery request binds its module hash, source audit,
case order, and rescue settings. `worker RECOVERY_DIR CASE_NUMBER` handles one
audited substrate in `/tmp` and records every attempt under the new directory.
Use single-case smoke jobs for the three categories before a PBS array covering
the cases whose category passed smoke; the worker skips already completed smoke
cases. The recovery queue is `pool`, with 16 cores on one node and no array slot
limit. `submit-batch RECOVERY_DIR` checks each smoke's `complete` and `success`
fields, records failed categories, and submits arrays only for passed categories.
The generated `batch-gate.pbs` may be submitted with PBS `afterany` dependencies
on the three smoke jobs to perform that gate automatically.

The authorized rescue uses deterministic alternative ETKDGv3 seeds for failed
embedding while keeping specified stereochemistry, both directions of each
distinct imaginary normal mode followed by Gaussian optimization and frequency
analysis, or the last Gaussian geometry after an optimization step-limit
failure. The original electronic methods and strict positive-frequency gate
still apply. An exhausted rescue remains an explicit failure, never a usable
substrate result.

### Split PBS execution for a frozen substrate campaign

`tricycle_reactionopt.substrate_qm_staged` can migrate selected, unstarted
substrates from a frozen `substrate_qm` campaign into separate PBS jobs. Each
one-core sampling job calls the same ReactionOpt ensemble sampler once for one
substrate and saves all retained conformer guesses. Each 16-core Gaussian job
optimizes and frequency-checks exactly one retained conformer. Only accepted
Gaussian conformers receive a separate 16-core ORCA single-point job. Inputs,
routes, acceptance criteria, single-node execution, and local `/tmp` scratch
remain bound to the original campaign. The original run directory and results
are never edited by the staged worker.

Stage the original campaign's bound package sources under the new run's
`source/`, add the staged module there, and put the selected substrate indices
in a JSON list. Run `python -m tricycle_reactionopt.substrate_qm_staged prepare
RUN_DIR ORIGINAL_DIR INDICES_JSON`, then `submit-samples RUN_DIR` from the login
host. The sample array has no slot limit. Its dependent one-core gate retains
the original bulk-submission behavior: it submits every Gaussian array, with
one ORCA array per chunk for accepted Gaussian results. To select rolling
submission for a larger campaign, run `plan-gaussian RUN_DIR` from the login
host instead of using the automatic Gaussian gate. This writes
`gaussian-plan.json` and task maps without submitting Gaussian arrays. Prepare
a separate `substrate_qm_waves` run, staged with the same bound source, using
`prepare WAVE_RUN CAMPAIGN_RUN`, then `start WAVE_RUN` after checking scheduler
health. The wave controller queues Gaussian chunks of at most 2,000 tasks. Run
`tick WAVE_RUN` periodically on the submit host: when fewer than 5% of the
current chunk's Gaussian elements remain unfinished, it submits the next chunk
once. A newly submitted array must be at least five minutes old before it can
trigger another release, allowing PBS to expose all its elements. Each chunk's
dependent gate submits ORCA only after its own Gaussian array
finishes. It sets no PBS array slot limit. Gates use noninteractive SSH back to the login
host because this PBS server accepts submissions only from designated submit
hosts. Every stage records job IDs and missing or failed input/output indices.
If a gate or submission is interrupted, rerun `submit-samples`,
`advance-gaussian`, or `advance-orca RUN_DIR CHUNK` from the login host after
inspecting the receipts. Do not select running elements from the original array
for migration; let them finish there. Test this staged route end to end on a
small smoke run before holding and replacing queued elements.
If a prior bulk `gaussian-submission.json` must be replaced, cancel only its
unstarted arrays and dependent gates, preserve that receipt, record the
cancellation, and point `substrate_qm_waves prepare` at the frozen task maps.

`tricycle_reactionopt.substrate_qm_recovery_staged` applies the same stage
boundary to the approved failure rescue. Prepare a new root with `prepare
ROOT ORIGINAL_RECOVERY_DIR` after staging the original recovery's bound sources
and both staged modules under `ROOT/source/`. `submit-smokes ROOT` starts the
three representative cases. Each case uses a one-core guess-generation task,
one Gaussian task per guess, and one ORCA task per accepted Gaussian result.
For embedding failures, one approved seed is tried at a time; a dependent gate
starts the next seed only if the current seed has no accepted ORCA result.
When all three smoke cases finish, the gate records their outcomes and starts
remaining cases only for categories whose smoke succeeded. The original
recovery request, failure audit, seed order, methods, and acceptance criteria
remain bound and unchanged. Inspect `case-results/`, `smoke-submission.json`,
and `batch-submission.json` for the durable rescue state.

For a later selection already using `substrate_qm_staged`,
`substrate_qm_staged_imaginary_rescue` prepares a separate rescue run directly
from rejected staged Gaussian logs. Its `prepare RUN_DIR SOURCE_STAGE CANDIDATES_CSV
SOURCE_LABEL IDENTITY...` command requires a candidate table with `identity`,
`source`, `representative_conformer`, and
`representative_lowest_frequency_cm_minus_1`. It verifies the rejected log hash,
retains the source record, and prepares two guesses displaced by 0.1 Å along
the first imaginary mode. Stage the source campaign's bound package files under
`RUN_DIR/source/`, then submit Gaussian with `substrate_qm_staged
advance-gaussian RUN_DIR`. After all Gaussian status files are complete, use
`substrate_qm_staged_imaginary_rescue watch RUN_DIR` on the submit host to
advance accepted conformers to ORCA and record completion. A campaign controller
may call `prepare-remaining ROOT SOURCE_STAGE SOURCE_LABEL` after the old and
new smoke runs both finish and at least one ORCA smoke is accepted. This
submission is idempotent; inspect the per-run receipts and rescue status before
resubmitting after an interruption. The source route, 16-core single-node
policy, and frequency/ORCA acceptance gates are reused without alteration.

### Hybrid PBS and Bohr substrate campaign

`tricycle_reactionopt.substrate_qm_hybrid` assigns whole, unstarted Gaussian
chunks between PBS and Bohr using the observed PBS slot count and requested Bohr
worker count. It leaves the active first PBS chunk in place. Its `prepare`
command writes an immutable allocation manifest and one partition per Bohr
worker, balancing a deterministic atom-count-cubed estimate. The partitions
contain the frozen sampled conformers and source hashes; the worker runs one
Gaussian optimization and frequency check per conformer, followed by ORCA only
when the Gaussian result passes the original acceptance gate. Run the chemical
and platform smoke checks before preparing and submitting the Bohr batch.

Pass the allocation manifest to `substrate_qm_waves prepare --allocation-manifest`
for the PBS continuation. If its first array is already queued or running,
`adopt-first` attaches that array to the replacement wave and submits its new
dependent gate without duplicating work. The old held gate can be cancelled
after the replacement gate is confirmed. The original bulk submission path in
`substrate_qm_staged` remains available.

For a stopped Bohr batch, `python -m tricycle_reactionopt.substrate_qm_bohr_recovery`
reads the
downloaded worker artifacts and the original partition hashes. It independently
revalidates each Gaussian optimization and frequency log before creating
ORCA-only tasks. A task with no accepted Gaussian result remains a Gaussian
task; completed scientific failures stay in the failure ledger. The command
requires the allocation directory, the stopped batch run, both excluded smoke
sources, and a representative ORCA-only smoke name. Its output contains a
complete inventory, a separate smoke partition, and bounded continuation
partitions. It does not submit jobs.

`python -m tricycle_reactionopt.substrate_qm_bohr_submit` combines that inventory
with the frozen campaign
runtime and the image-specific worker script. It replaces only the Bohr worker
module in the runtime tar, leaving the bound chemistry source unchanged, and
writes one Bohr request per wave with at most 300 workers. See the
[Fortran-enabled ORCA image recipe](docker/bohr-orca-mpi-fortran/README.md).
The `tools/submit_substrate_qm_bohr_recovery.py` controller defaults to a
read-only plan check. With `--live --watch`, it submits one ORCA-only smoke,
downloads and validates its result, then submits each remaining wave in order.
Each worker receives at most the inventory's configured number of conformers.
Before releasing the next wave, the controller checks complete worker summaries,
the Gaussian-reuse markers, and the absence of the observed Open MPI startup
failure. Its per-step receipts support restarting after an interruption without
redoing accepted Gaussian work.

## Acquisition enumeration batches

`python -m tricycle_reactionopt.enumeration_batch --pairs <ledger.csv> --output
<new-directory> --workers <count>` runs complete native DA enumeration in parallel
while preserving pair order, atom mapping and full traversal audits. A verified
`--previous <directory>` reuses an identical pair prefix with matching native source
hashes. No-product, incomplete or failed pairs remain in the failure ledger and
prevent a successful completion manifest. Output `reactions.smi` and indexed
`routes.csv` feed native RitS multi-reaction batch inference.
