---
name: reactionopt-enumerate-da
description: "Expand ene/diene substrate pairs into atom-mapped Diels–Alder reaction candidates and save a local CSV."
---

# Enumerate Diels–Alder Reactions from Ene/Diene Pairs

Use substrate pairs to generate mapped reaction SMILES candidates for later conformer generation or computation preparation.

## Inputs and outputs

- TOML contains one or more `[[pairs]]` with `ene_smiles`, `diene_smiles`, and optional stable `ene_id`/`diene_id`.
- Output is `mapped-reactions.csv` plus `mapped-reactions.audit.json` in the run directory. The CSV contains one fully atom-mapped, stereo-distinct primary adduct per row; the sidecar records raw-site/orientation and stereoisomer traversal, source hashes and policy version. An explicit CSV name uses the same stem for its audit JSON.
- By default, preserve specified substrate E/Z relationships and enumerate unspecified non-invertible product stereocenters.
- Invertible atoms (`[#8,#16,#34;X3;v3;+1]`, `[#7,#15,#33;X3;v3;+0]`, `[#9,#17,#35,#53;X3;v3;+2]`) receive no product stereotags and do not define separately enumerated stereoisomers.
- `stereochemistry = "all"` disables filtering by substrate E/Z relationships at reaction sites.
- No Bohr connection or calculation creation/submission occurs.

```bash
uv run --package tricycle-agent tricycle-agent run \
  reactionopt.enumerate-da configs/example-reactionopt-da-enumerate-request.toml \
  --run-id da-candidates
```

`metadata.candidate_count` records the count; `metadata.enumeration_complete` reports whether a count limit truncated enumeration. Optional `max_products_per_pair` caps accepted raw-site/orientation pathways before final deduplication; `max_isomers_per_product` caps attempted stereo assignments per pathway before stereospecific filtering. Neither is a cap on final distinct products. Truncated CSV rows have `enumeration_complete = false`. Enumeration grows quickly with stereocenter count.

```toml
stereochemistry = "reactant-constrained"

[[pairs]]
ene_id = "ene-001"
ene_smiles = "C=C"
diene_id = "diene-001"
diene_smiles = "C=CC=C"
```

Optional `output_csv` specifies the CSV path and `output_dir` the directory; otherwise output goes to the run directory. Relative paths resolve against `--workdir`.

## Scope

The enumerator calls the current `SubstrateScreener.reactive_sites` predicates directly. Each ene must have exactly `(1,0)` ene/diene equivalence classes; each diene must have `(0,1)`. Every accepted raw path within that class and both end-to-end orientations are visited, then products are deduplicated by canonical **isomeric** identity. Alternative equivalent mappings do not become duplicate product rows; pathway evidence remains in the sidecar.

Supported ene centers are neutral C=C, C=N, N=N and C≡C; supported diene paths contain four neutral C/N atoms. Benzene-contained ene bonds, diene paths borrowing a benzene double bond, D-type constrained paths, nitrile ene centers, O/S reacting centers and molecules with multiple non-equivalent site classes are rejected. Nitriles and O/S elsewhere may remain. This site check does not silently apply the separate ZINC population filters (elements, molecular net charge, alkyl radius or fully specified stereo).

Alkyne adducts retain a double bond between the ene atoms. Canonical Kekulé assignment is fixed before explicit hydrogen addition. All atoms, isotopes, formal charges and disconnected spectator components are retained. Remote specified non-invertible stereochemistry is retained; the existing invertible-atom exception still applies. Site-local tetrahedral permutation parity transfers specified E/Z relationships without 2D wedge inference; implicit cis constraints apply to small-ring alkenes only, not unspecified macrocyclic alkenes. Product identity preserves enantiomers and diastereomers.

Default enumeration is unbounded (`maxIsomers=0` internally), with neither random stereo sampling nor 3D embedding rejection. Inspect sidecar expected/visited counts and `complete`; never label a capped output exhaustive. Enumeration is exhaustive only for primary atom-conserving [4+2] graph adducts at the accepted canonical-Kekulé sites and RDKit-recognized stereo elements, subject to the existing invertible-atom policy. It does not enumerate downstream nitrogen loss, rearrangements or all conformers, and does not establish reaction viability or filter endo/exo by energetic preference. It performs no remote inference.

For offline regression on a frozen selection, use `analysis/literature/da_enumeration_audit.py` with `configs/da-product-enumeration-audit.toml`. The audit verifies every selected substrate against two simple partners and every occupied class pair using one representative, preserves actual product CSV and pathway JSONL, and checks class-matrix connectivities against an independent RDKit reaction template. These probes do not constitute enumeration of the full Cartesian pair space. Use a fresh audit destination; failures and source drift must remain visible.
