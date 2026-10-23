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
Changing R01–R10 semantics requires a reviewed protocol update; a user's explicit
rule decisions supply authorization for that update. Archive the prior request
and guidance, update the configured version and tests, and replay historical
coverage before reporting a revised space. Do not silently reinterpret an older
version. Preserve historical run outputs and their original bindings.

The current rulebook admits C≡C ene centers and allows nitriles as functional
groups. Diene ring screening is site-based: a ring central single bond with
exactly one ring flanking double bond blocks that path, and any accepted path
retains the molecule. Unrelated rings cannot veto a valid path. There are no
family exceptions. C≡N itself is not an ene center. O/S reacting atoms
remain intentionally excluded, although O/S elsewhere in a molecule is allowed.
Keep these distinctions in validation examples. Substrate acceptance does not
extend a separate reaction-enumeration template to alkynes.
