# Structural classification of screened DA substrates

Structural labels belong to `tricycle-reactionopt/substrate_classes.py`; complete
pool annotation and deterministic file workers belong to `classify_substrates.py`.
The input is either a complete successful strict screening output or the complete
stereoisomer pools from a successful frozen selection. Classification never uses
only selected representatives. Direct screening input builds the complete
canonical isomeric pools before annotation, without any preliminary representative
selection or clustering. Classification does not change screening or use history.

## Primary classification contract

`da-structural-classes-v2` declares 792 Cartesian cells, including empty and
chemically impossible combinations:

- Ene: 18 center/substitution profiles × four ring topologies = 72 cells.
- Diene: 120 center/substitution profiles × six ring masks = 720 cells.

The centers and accepted paths come from the authoritative screening SMARTS and
site exclusions. Exactly one inequivalent site class must exist in the requested
role. Every symmetry-equivalent raw site must yield the same primary class.

For each reacting atom, count all non-H neighbors outside the two-/four-atom
core, including ring-continuation edges and non-single external bonds. Canonicalize
atom types and substitution vectors jointly under reversal. Ene center types are
`CC_double`, `CN_double`, `NN_double` and `CC_triple`. Neutral terminal N has at most
one outside neighbor; internal diene N has none. Terminal diene C permits zero to
two outside neighbors and internal C zero to one. These bounds yield the declared
profile catalog. Aromatic/cumulated cores retain graph-count classes and auxiliary
flags; ordinary-alkene H-count shortcuts are not applied to these sites.

Ene topology distinguishes ring reaction bonds (`endocyclic`), non-ring bonds with
zero ring endpoints (`acyclic`), one (`exocyclic`), or two (`inter_ring`). Diene
masks give ring membership of the three ordered core bonds, merging reversal:
`000`, `001`/`100`, `010`, `011`/`110`, `101`, `111`. The `011`/`110` class can
contain accepted fused-ring paths whose central and terminal ring bonds do not
share the same perceived ring. Admission is still decided by the ring-relative
screening predicate, not by the global three-bit mask. Adding the class does not
admit a path rejected by screening. Primary mask normalization is independent of substitution orientation;
`oriented_ring_bonds` retains the alignment needed for later finer subdivisions.

## Class identifier naming

```text
ENE_<atom types>_<double|triple>_S<s1><s2>_<ring topology>
DIENE_<atom types>_S<s1><s2><s3><s4>_<ring mask>
```

`S` contains one direct core-external non-H neighbor count per reacting atom,
including ring continuations; it is not limited to pendant carbon substituents.
For example, `ENE_CN_double_S21_endocyclic` means a ring C=N site with two outside
neighbors on C and one on N. `DIENE_CNNC_S2002_111` means a C=N-N=C path with
neighbor counts (2,0,0,2) and all three core bonds in rings. Plot labels replace
machine syntax with bond symbols, an explicit count tuple, and a ring label;
`R111` is the display form of `_111`.

Canonical reversal compares the atom string and count vector together, with
atom types taking priority; individual counts are not sorted. The primary ring
mask merges reversal independently, so `001` includes `100` without preserving
alignment to the displayed vector. Use `oriented_ring_bonds` for alignment.
`111` does not denote ring size, ring count, aromaticity, or a guarantee that one
common cycle contains the full path. An ene `acyclic` site can have rings
elsewhere in its molecule. Primary labels omit full substituent identity,
stereochemistry and ring sizes; different stereoisomers remain separate records
with potentially identical labels.

## Auxiliary descriptors

- `extra_substitution_counts` omits outside-core connections that are ring bonds.
  An unsubstituted cyclohexene has site distribution `(1,1)` and extra distribution
  `(0,0)`. This count concerns direct core attachments; other decorations of the
  local ring system are counted separately.
- Per-core-bond minimum ring size is the shortest alternate endpoint path plus
  one after removing that bond. This is not an atom's smallest SSSR ring size.
- A common diene cycle is the shortest cycle containing the full ordered path,
  found by joining its endpoints while avoiding its two internal atoms.
- The local ring system is the connected ring-bond component touching a core
  atom. Its element composition and monocyclic/fused/spiro/bridged tags are
  descriptors, not conformational-feasibility tests. Multi-label ring-system
  topology is allowed. SSSR-based fused tags do not define a unique ring basis.
- Functional queries anchor on a selected core atom; the rest of the local query
  must be outside the core. Family queries map exactly to the selected core.
  Aromatic attachments distinguish carbon-only versus heteroaromatic components.
  `matching-schemes.json` exports all actual SMARTS and matching boundaries.
- Source-specified bond stereo and atom stereo are retained. No s-cis/s-trans
  conformer is inferred. No normalization merges different stereoisomers.

## Execution and outputs

An explicitly requested post-screening heavy-atom gate can reduce the candidate
population before class counts and sampling quotas are recomputed. Use the
native `substrate_sizes` procedure documented in the owning package README.
The gate retains complete molecular graphs, so existing verified per-molecule
labels can be reused exactly; the full class table must be recounted on the
retained population. A percentile cap is based on the full admitted role pool,
not the already selected subset, and includes all boundary ties. Set
`quantile_probability = 0.95` for automatic P95 recomputation on each current
full inventory; previously truncated inputs and mixed percentile/explicit-cap
requests are rejected. Size limits
are separate from the chemical screening rule version. Preserve the original
classification and write the truncated pool and its size evidence separately.

Use [`configs/zinc-substrate-classification.toml`](../configs/zinc-substrate-classification.toml).
Planning reads the request only and does not open substrate pools:

```bash
uv run --package tricycle-reactionopt python -m tricycle_reactionopt.classify_substrates configs/zinc-substrate-classification.toml
uv run --package tricycle-reactionopt python -m tricycle_reactionopt.classify_substrates configs/zinc-substrate-classification.toml --live
```

Live execution requires a fresh explicit output directory and reads source pool
SQLite databases in read-only mode. It binds source hashes, screening rules,
selected-list hashes, code and RDKit. Workers process bounded batches, and output
order follows role and canonical isomeric SMILES. Failures preserve partial files
and failed state; reruns require a fresh directory.

Outputs include one compressed CSV per role, a queryable annotated SQLite pool,
the complete 792-row class table, a nonempty-class table, auxiliary tag counts,
existing selected-list annotations, matching schemes and `classification.json`.
Identity and duplicate-source totals must be conserved exactly. SQLite keys retain
isomeric SMILES; connectivity is a separate comparison field. Existing selection
lists, fingerprints and projections are not rewritten.

Theoretical cells, occupied cells, stereoisomers, connectivities and raw source
records are separate quantities. Auxiliary tags overlap and their counts must not
be summed as disjoint strata. A positive graph match does not establish DA
reactivity, stability or a concerted mechanism. A later stratified sampling task
must bind its own quotas and collection policy.

### Input modes

The TOML request requires `output_dir` and exactly one of `screening_dir` or
`pool_dir`; `workers` and `batch_size` configure deterministic parallel annotation.
Use `screening_dir` for the normal screen → deduplicate → classify → size-gate →
stratified MaxMin workflow. Both input modes require complete, source-bound
screening under the current rule and RDKit bindings. The direct mode preserves
all original ZINC provenance, counts duplicate source rows, retains stereoisomers
independently, and writes its complete deduplicated input databases under
`source-pools/`. Its metadata records `input_mode=complete-strict-screening` and
no prior selection freeze; no representative list is fabricated. Existing
`pool_dir` requests remain available for annotating a previously frozen full pool.
Fluorinated and ordinary alkyl tails are already checked together by R07 in the
original screening evaluator, not by a separate classification filter.
