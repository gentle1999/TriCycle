---
name: reactionopt-screen-substrates
description: "Screen mounted ZINC stock files with versioned Diels–Alder substrate rules and retain source provenance."
---

# Screen Diels–Alder Substrates

Use `reactionopt.screen-substrates` for local collection of an ene/diene space.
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
elements and terminal alkyl carbon bound. Source bindings belong in the
request, and actual implementation/RDKit bindings are recorded in outputs.
Changing acceptance-rule semantics requires a reviewed protocol update; a user's explicit
rule decisions supply authorization for that update. Archive the prior request
and guidance, update the configured version and tests, and replay historical
coverage before reporting a revised space. Do not silently reinterpret an older
version. Preserve historical run outputs and their original bindings.

The current rulebook excludes benzene-ring reacting sites, limits independent
ene and accepted diene site counts, and assigns any molecule with accepted
diene sites only to the diene collection. Constituent double bonds of accepted
diene paths are not counted as independent ene sites. Counts use canonical
Kekule graphs for raw matches, then merge reverse and full-molecule symmetry-equivalent
paths. Both limits count inequivalent classes, preserving isotope, charge and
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

When a fixed-size unsupervised substrate collection is requested, use the native
`tricycle_reactionopt.substrate_selection` module after strict screening is
complete. Its TOML request binds counts, seed, ECFP bit size, fingerprint threads
and clustering iterations. The module has no historical-reference or anchor
input. It preserves source stereoisomers, selects unique connectivities and
freezes output hashes. Historical comparisons must run only after this freeze.
Read the package README for the clustering metric and representative definition;
do not substitute a different algorithm to obtain a requested count. The full
Cartesian product denotes substrate pairs, not enumerated products or executed
reactions. Label any sampled visualization and retain its seed and pair indices.
