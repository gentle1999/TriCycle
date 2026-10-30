---
name: reactionopt-screen-substrates
description: "Screen mounted ZINC stock files with versioned Diels–Alder substrate rules and retain source provenance."
---

# Screen Diels–Alder Substrates

Use `reactionopt.screen-substrates` for local collection of an ene/diene space.
For the complete current generation order and exploration handoff, read
[ZINC target-space generation](../../../docs/zinc-target-space.md).
Read the [rulebook](../../../docs/substrate-screening.md) and the selected TOML
request before execution. The project request is
[`configs/zinc-substrate-screening.toml`](../../../configs/zinc-substrate-screening.toml).

1. Confirm the selected rule semantics from the task instructions. Do not
   introduce atom limits, symmetry requirements, scaffold selection, embedding,
   extra chemical exclusions or result-count limits without authorization.
2. Plan offline; planning must not list the NAS or access credentials:

   ```bash
   uv run --package tricycle-agent tricycle-agent plan \
     reactionopt.screen-substrates configs/zinc-substrate-screening.toml
   ```

3. Execute the authorized local scan:

   ```bash
   uv run --package tricycle-agent tricycle-agent run \
     reactionopt.screen-substrates configs/zinc-substrate-screening.toml \
     --run-id zinc-substrate-screening --live
   ```

   Here `--live` enables filesystem execution against the mounted input.
   It does not submit a cloud job. Use an OS temporary directory with
   `--run-dir` and an explicit `max_records` for disposable probes.

4. Inspect `screening/summary.toml`. Check status, completeness, accepted and
   first-failure counts, input/output hashes and RDKit version. Do not equate
   accepted source-row counts with unique molecules; canonical structure IDs
   preserve duplicate provenance.
5. Retain failures and partial outputs. A truncated probe is not a complete
   sampling space. There is no resume operation: rerun into a fresh directory.
   Do not overwrite previous outputs or alter source molecules to pass rules.

The request requires `source_dir`; `input_glob` selects mounted `.smi` files.
Unknown fields fail validation. `[rules]` contains the rule version, allowed
elements, terminal alkyl rooted-radius bound (`max_alkyl_radius`), per-role site-class caps and `max_total_sites`. Source bindings belong in the
request, and actual implementation/RDKit bindings are recorded in outputs.
Changing acceptance-rule semantics requires a reviewed protocol update; a user's explicit
rule decisions supply authorization for that update. Archive the prior request
and guidance, update the configured version and tests, and replay historical
coverage before reporting a revised space. Do not silently reinterpret an older
version. Preserve historical run outputs and their original bindings.

The terminal alkyl gate counts carbon layers from the attachment: the external
atom is layer zero and the first branch carbon is layer one. The configured
radius permits branching within those layers, so isopropyl and tert-butyl pass
a radius of two; propyl does not. The branch boundary stays saturated, acyclic,
C/H/F with one attachment, including tails attached through heteroatoms. Partial and full fluorination do
not break the carbon skeleton; H/F are decorations, not radius layers or
attachment anchors. Other functional-group boundaries remain unchanged.

The current rulebook excludes benzene-ring reacting sites, limits independent
ene and accepted diene site counts, and assigns any molecule with accepted
diene sites only to the diene collection. Constituent double bonds of accepted
diene paths are not counted as independent ene sites. Counts use canonical
Kekule graphs for raw matches, then merge reverse and full-molecule symmetry-equivalent
paths. The project permits exactly one inequivalent class in total: `(ene,diene)`
counts `(1,0)` or `(0,1)`. `max_total_sites` rejects a mixed `(1,1)` molecule even
when each per-role limit is met. The limits count inequivalent classes, preserving isotope, charge and
specified stereochemical distinctions. Source atom maps do not break equivalence;
aromatic symmetry is measured before Kekulization. Inspect raw paths and
`ene_classes`/`diene_classes` when auditing a count. All accepted diene constituent
double bonds are omitted from the ene pool before symmetry grouping. A diene cannot borrow either reacting double bond from an aromatic six-carbon
ring, including fused systems and paths extending outside that ring. A remote
phenyl substituent does not veto a fully independent diene.

The current rulebook admits C≡C ene centers and allows nitriles as functional
groups. Diene ring screening is site-based: a ring central single bond with
exactly one ring flanking double bond blocks that path, and any accepted path
retains the molecule. Unrelated rings cannot veto a valid path. There are no
family exceptions. C≡N itself is not an ene center. O/S reacting atoms
remain intentionally excluded, although O/S elsewhere in a molecule is allowed.
Keep these distinctions in validation examples. Substrate acceptance does not
extend a separate reaction-enumeration template to alkynes.

For an explicitly requested parallel full scan, set `workers` in the request.
Files run independently through the same strict serial evaluator; the coordinator
merges outputs by sorted source path and original line number. Inspect both the
parent summary and retained shard summaries. Never report success when any shard
fails. Bounded `max_records` probes require `workers=1`. Download and validate a
local source mirror before screening when the task requests a local collection.

When centroid-based unsupervised selection is explicitly requested, use the native
`tricycle_reactionopt.substrate_selection` module after strict screening is
complete. Its TOML request binds counts, seed, ECFP bit size, fingerprint threads
chirality encoding and clustering iterations. The module deduplicates only
identical canonical isomeric graphs, retaining specified enantiomers, diastereomers
and E/Z forms as independent candidates. `fingerprint_chirality` enables stereo-aware
ECFP6 and defaults to true. The module has no historical-reference or anchor
input. It preserves distinct source stereoisomers, selects unique isomeric graphs and
freezes output hashes. Historical comparisons must run only after this freeze.
Read the package README for the clustering metric and representative definition;
do not substitute a different algorithm to obtain a requested count. The full
Cartesian product denotes substrate pairs, not enumerated products or executed
reactions. Label any sampled visualization and retain its seed and pair indices.

Use isomeric identities for selected-row uniqueness and Cartesian pair indices.
Report eligible and selected stereoisomer counts separately from connectivity
counts. Historical coverage still removes stereo so missing source annotations
do not invalidate an overlap. Joint projection takes explicit source historical
pairs retaining available stereo; leave missing annotations unspecified. Do not
merge different selected stereoisomer pairs through their connectivity keys.

When the user requests structural classification before a new sampling decision,
read the [classification contract](../../../docs/substrate-classification.md) and
`configs/zinc-substrate-classification.toml`. Use the native
`tricycle_reactionopt.classify_substrates` entry point on a complete strict screening output (`screening_dir`) or the complete
frozen stereoisomer pools (`pool_dir`); exactly one input kind is required.
Prefer direct screening input for classification before sampling: it uses the
native stereo-preserving pool builder without preliminary clustering or picks. Planning is offline; `--live` enables local annotation.
Inspect the conservation and source-integrity checks, all 672 theoretical cells
including zeros, nonempty cells and multi-label auxiliary totals. Classification
alone does not authorize category quotas or a new representative selection.

When the user explicitly chooses class quotas and class-local MaxMin sampling,
use `tricycle_reactionopt.stratified_substrate_selection` with
`configs/zinc-stratified-maxmin-selection.toml` and the complete classified pool.
Read the owning README's capped minimum, square-root weighting, largest-remainder
rounding and per-class seed contract. Plan first; `--live` performs authorized
local sampling only. Do not substitute centroid clustering, presample class
inventories, seed with historical substrates, or deduplicate by fingerprints.
Inspect exact role totals, every nonempty class quota, selected stock IDs,
stereoisomer uniqueness, strict class revalidation, source integrity and output
freeze hashes. Keep failed/partial outputs and rerun into a fresh destination.
This selection has its own output schema; downstream consumers must support it
explicitly. Do not relabel MaxMin picks as cluster centroids or cluster members.

For user-requested heavy-atom tail truncation after screening, use the native
`tricycle_reactionopt.substrate_sizes` profile and truncate commands. Profile all
admitted stereoisomers, not only the current selected sample. Define percentile
and boundary-tie handling. For the authorized P95 protocol, set
`quantile_probability = 0.95` to recompute role-specific caps from the complete
current inventory, retaining all boundary ties; do not reuse old integer caps.
Bind this mode in `configs/zinc-heavy-atom-truncation.toml`. Read the
package README's post-screening size-gate contract. The size gate precedes class
population counts and quota allocation; immutable per-molecule labels can be
reused because truncation does not change molecular graphs or site rules.
Verify retained plus removed identities against the full source, every retained
size against its role cap, class conservation, source hashes and original IDs.
Archive the prior sampling request before rebinding it to the new classified
pool. Execute the authorized MaxMin protocol again into a fresh output and
verify its selected heavy-atom counts. Keep the prior selection as historical
evidence; do not rewrite it or its freeze hashes.

Fluorinated tails belong inside R07 of the original streaming screen. Apply the
same carbon-radius bound to saturated terminal C/H and C/H/F branches in that
single gate; do not implement a post-selection or post-classification fluoroalkyl
cleanup. After a change to this boundary, rerun the local raw stock scan and
rebuild complete pools, class populations, size truncation, and authorized
stratified sampling under new bindings. Preserve superseded outputs as evidence.
