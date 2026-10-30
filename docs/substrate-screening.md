# Diels–Alder substrate screening

`reactionopt.screen-substrates` converts stock SMILES files into source-bound,
mutually exclusive ene and diene collections. Runtime graph predicates belong
to `tricycle-reactionopt/screening_rules.py`; streaming and file workers belong
to `screening.py` and `screening_parallel.py`. Planning does not open source
files, download data, or read credentials.

The mounted-source request is
[`configs/zinc-substrate-screening.toml`](../configs/zinc-substrate-screening.toml).
The local-copy request is
[`configs/zinc-instock-local-screening.toml`](../configs/zinc-instock-local-screening.toml).
The reference notebook records ancestry; the current chemical policy is the
approved version below, rather than the notebook's original filters.

## Rulebook: `da-substrates-v8`

| ID | Scope | Acceptance condition |
| --- | --- | --- |
| R01 | Both | RDKit parses and sanitizes a nonempty SMILES. Invalid structures are rejected without repair. |
| R02 | Both | Elements belong to the configured subset of C, H, O, N, F, Cl, S, P. |
| R03 | Both | Total formal charge is zero. Internally opposite charges can remain. |
| R04 | Both | No atom has radical electrons. |
| R05 | Both | Triple bonds and nitrile substituents are permitted. C≡N itself is not an ene center. |
| R06 | Sites | Neutral C/N double bonds or neutral C≡C supply raw ene matches. A neutral C/N double–single–double four-atom path supplies a raw diene match. |
| R07 | Both | Every detachable terminal saturated acyclic C/H/F branch has rooted carbon-layer radius at most `max_alkyl_radius`, two in the project request. The first branch carbon is layer one; the external attachment is layer zero. |
| R08 | ZINC only | No unspecified stereochemistry under the explicit-H double-bond/ring and stereo-enumeration checks described below. |
| R09 | Diene site | Reject a path whose central single bond is a ring bond and exactly one flanking double bond is a ring bond. |
| R10 | Sites | An ene bond in an aromatic six-carbon ring is excluded. A diene path is excluded if either reacting double bond belongs to such a ring, including fused systems and paths extending outside the ring. |
| R11 | Both | At most `max_ene_sites` symmetry-inequivalent independent ene sites and `max_diene_sites` accepted diene site classes, both one in the project request. Exceeding either limit rejects the entire molecule. |
| R11c | Both | The sum of independent ene and accepted diene equivalence-class counts is at most `max_total_sites`, one in the project request. Together with site presence this requires exactly one class in total; mixed (1,1) molecules are rejected. |
| R12 | Classification | Any molecule with at least one accepted diene path enters only the diene collection. A molecule with no accepted diene path and at least one independent ene site enters the ene collection. |

O/S/P reacting atoms remain excluded. These elements can occur elsewhere.
C=O, C=S, N=O and O/S-containing four-atom paths do not establish eligibility.
A furan or thiophene carbon-only conjugated path can qualify. Enyne-only paths
are not dienes: the query requires two double bonds. There is no heavy-atom
cap, requirement for local symmetry or mirror equivalence, scaffold quota, 3D embedding,
conformer search or energy filter. Graph admission does not prove useful
uncatalyzed DA reactivity.

## Site identity and counts

Counting uses a canonical isomeric-SMILES round trip followed by RDKit Kekulé
conversion, with aromatic flags retained. The canonical order prevents source
atom numbering from changing the chosen Kekulé representation or site counts.
This is one deterministic Kekulé representation, not enumeration of all
resonance structures. Aromatic six-carbon cycles are identified by aromatic
carbon atoms and aromatic bond flags, including after Kekulization.

All eligible reaction bonds and accepted four-atom paths are retained for diagnostics.
The limits count **symmetry-inequivalent site classes**, not raw matches. Two ene
bonds are equivalent if a full-molecule graph automorphism maps their endpoints
onto each other. Two diene paths are equivalent if such a mapping preserves the
ordered four positions, allowing reversal. Element, isotope, formal charge,
bond type, fragments and specified stereochemistry are preserved. Source atom-map
annotations are ignored. Aromatic symmetry is evaluated on the aromatic parent,
not broken by the selected Kekule double-bond placement. This does not expand
the raw matches to additional resonance forms.

The implementation canonicalizes position-colored molecular graphs, merging
reverse orientations. Atom symmetry ranks prepartition candidates but cannot
alone prove equivalence of a complete path. There is no capped automorphism
enumeration or substructure-match truncation. Different central bonds and
symmetry-related positions may share a class if a full-graph mapping exists;
sharing atoms or belonging to one conjugated system is not sufficient.

First apply the benzene and D-type site checks. A cross-boundary path cannot
borrow even one double bond from a benzene ring; thus styrene remains an ene,
not a diene. This exclusion also applies to the six-carbon aromatic rings in
naphthalene and anthracene. A remote phenyl group does not veto an otherwise
independent side-chain diene. Then remove from the ene set
every double bond belonging to any accepted diene path. A double bond shared
by multiple diene paths is removed once. Thus diene constituent double bonds
**do not count toward the independent ene limit**. The symmetry classes are formed only after removing all accepted diene
constituent double bonds, including paths other than the class representative.

The project requires exactly **one site class in total** after all site exclusions.
An admitted ene has `(ene_site_count, diene_site_count) = (1, 0)`; an admitted
diene has `(0, 1)`. A `(1, 1)` molecule fails the total cap even though each
role individually satisfies its bound. Multiple symmetry-equivalent bonds or
paths can remain within that single class. This is a class-count constraint,
not a requirement for exactly one raw bond/path. Both role caps are checked
before the total cap, and no role fallback rescues an excess.

A path blocked by R09 does not supply a diene class. Its remaining ene bonds
still enter symmetry grouping and must satisfy the single-class requirement.
Another accepted diene path prevents a site-level veto, but the entire molecule
must still have exactly one class after subtracting all diene constituent doubles.

| Example | Inequivalent ene classes | Inequivalent diene classes | Role before other gates |
| --- | ---: | ---: | --- |
| Ethene `C=C` | 1 | 0 | Ene |
| Separated terminal alkenes `C=CCCCCC=C` | 1 | 0 | Ene |
| Three equivalent vinyl groups `C=CC(C=C)C=C` | 1 | 0 | Ene |
| Three inequivalent vinyl groups `C=CC(CC=C)CCC=C` | 3 | 0 | Reject: ene limit |
| Butadiene `C=CC=C` | 0 | 1 | Diene |
| Symmetric hexatriene `C=C/C=C/C=C` | 0 | 1 | Diene |
| Symmetric octatetraene `C=C/C=C/C=C/C=C` | 0 | 2 | Reject: diene limit |
| Asymmetric octatetraene `C=C/C=C/C=C/C=C/F` | 0 | 3 | Reject: diene limit |
| Cyclopentadiene `C1C=CC=C1` | 0 | 1 | Diene |
| Furan `c1ccoc1` | 0 | 1 | Diene |
| 1,2,4,5-Tetrazine `c1nncnn1` | 0 | 2 | Reject: diene limit |
| Benzene / naphthalene / anthracene | 0 | 0 | No eligible site |
| Styrene `C=Cc1ccccc1` | 1 | 0 | Ene; the ring double bond cannot supply a diene |
| Phenylbutadiene `C=C/C=C/c1ccccc1` | 0 | 1 | Diene; the side-chain path remains eligible |
| D-type `C=C1C=COC1` | 2 | 0 | Reject: two inequivalent ene classes after its diene path is blocked |
| Diene plus independent ene `C=C/C=C/OCC=C` | 1 | 1 | Reject: total class limit |

Unsubstituted tetrazine has three raw paths: one carbon-terminated path and
two symmetry-related nitrogen-terminated paths. They form two classes and exceed
the current single-class limit; there is no family exception. These graph matches do not prove
three independent reaction channels. Original historical reaction records remain
in the literature reference regardless of prospective admission.

## Terminal alkyl and stereo boundaries

R07 examines both sides of every non-ring single bond. A qualifying branch has
one attachment to the rest of the graph and contains only neutral, nonradical,
non-ring sp3 carbons decorated by H and/or terminal neutral F. Measure the farthest carbon layer from the unique
attachment. The attachment atom can be carbon, a ring atom or a heteroatom.
Maximal branches supply diagnostic atom indices on the original input graph.
The external attachment atom is layer zero; the directly attached branch carbon
is layer one. The radius is the maximum layer reached inside the branch, not
the total carbon count, graph diameter or distance from a reaction-center atom.
With radius two, methyl (one), ethyl (two), isopropyl (two) and tert-butyl (two)
pass. Propyl, isobutyl and neopentyl reach layer three and fail. Ethoxy and
isopropoxy pass; propoxy and N-propyl fail. This applies throughout the molecule,
including tails connected through heteroatoms, without imposing a whole-molecule
radius or a carbon-count cap. Rings, functionalized two-ended chains, and
linkers between reaction sites are not pure terminal alkyl branches. Passing
this rule does not imply acceptance by other rules.

Fluorination does not terminate a carbon branch: the same gate covers partially
fluorinated and perfluorinated alkyl skeletons. H and F do not add carbon layers.
Thus CF3 and C2F5 substituents pass, while an n-C3F7 substituent fails at radius
two. A branch attached through an ester O is measured from that O. F is not a
valid attachment anchor; otherwise a C-F bond could incorrectly turn the whole
molecule into a detachable chain. Other functional groups (including O, N, S,
P and Cl) retain the previous boundary semantics. This extends the chain gate;
it is not a blanket exclusion of fluorinated molecules.

R08 checks explicit-H double bonds using symmetry ranks, exempting endpoints
whose containing rings are all smaller than seven atoms. It then rejects if
lazy stereo enumeration finds a second distinct isomer in either explicit-H
or H-removed form. There is no random capped isomer sampling, unspecified-isomer
expansion or 3D embedding. Both explicitly specified enantiomers can pass. Subsequent selection deduplicates
only identical isomeric graphs: distinct stereoisomers remain independent pool
entries and are encoded with chiral ECFP6 in the project request. Connectivity
normalization is reserved for historical coverage, not admission or pool deduplication.

**R08 applies only to deterministic ZINC admission.** Historical missing stereo
must not exclude a literature molecule or count as failed historical overlap.
`evaluate_historical_connectivity` skips only R08 for a current-policy
compatibility diagnostic. It does not establish inventory overlap. Actual
historical overlap compares connectivity against a measured inventory, removing
stereo on both sides while retaining charges, isotopes, fragments and bond
orders. No automatic desalting, neutralization or tautomer normalization occurs.

## Requests, execution and evidence

Required: `source_dir`. Optional: `input_glob` (default `*/*.smi`), `output_dir`,
`max_records`, `workers`, `reference_notebook` and `[rules]`. The rules table
accepts only `version`, `allowed_elements`, `max_alkyl_radius`, `max_ene_sites`,
`max_diene_sites` and `max_total_sites`. Count bounds must be positive integers; the alkyl bound
can be zero. Old rule versions are rejected rather than silently reinterpreted.
Original run records and archived source retain their original versions.

Relative paths resolve against the invocation work directory. Source files
must have whitespace-separated header `smiles zinc_id` and exactly two fields
per nonempty data line. IDs remain strings, including leading zeros. Source
symlinks must stay within the source directory. Inputs are read-only.

Execution creates a fresh `screening/` directory containing:

- `request.toml`: the exact request.
- `ene.csv`, `diene.csv`: all accepted source records with original and
  canonical isomeric SMILES, canonical-string SHA-256 structure ID, ZINC ID,
  source path/line, `ene_site_count`, and `diene_site_count` (symmetry-inequivalent classes). Duplicate source
  provenance remains. The two role lists are mutually exclusive.
- `inputs.csv`: byte count, SHA-256, record count and complete-read status for
  each source file. A truncated probe hash covers only the consumed prefix.
- `summary.toml`: status, completeness, first-outcome counts for each role,
  software/rule/implementation bindings and successful output hashes.

Outcome counts are first outcomes, not all simultaneously violated rules.
Evaluation checks parsing/elements/charge/radicals, then accepted sites and their
per-role and total class-count limits, terminal alkyl branches, specified stereo, and exclusive role
classification. `classified_as_diene` is an ene-list exclusion, not rejection
from the complete candidate space. Each role's outcome counts partition all
processed records.

Malformed schemas, I/O errors and unexpected exceptions fail the task and
preserve available outputs. Invalid SMILES are counted and skipped. There is
no resume operation: reruns require a fresh directory. Bounded `max_records`
probes are partial and cannot represent a complete collection.

`workers` accepts integers 1–64, default 1. Full scans can use spawned per-file
workers calling the same strict serial evaluator. Each shard retains its
request, source hashes and outcomes; the coordinator merges CSVs by sorted
source path and original line, independently of completion order. A failed
shard fails the parent. `max_records` requires one worker. Download and validate
a local source mirror before screening when a local collection is requested.

Fixed-size ECFP6 representative selection is a separate subsequent operation;
see the [package README](../packages/tricycle-reactionopt/README.md). Historical
molecules cannot enter screening, clustering, weighting, quotas or representative
choice. Freeze selected-list hashes before reading history for comparison.

Substrate admission does not approve every raw site in an accepted molecule.
A downstream enumerator must apply the current site predicates to its chosen
reacting bonds and paths. The native DA enumerator now calls `reactive_sites`
directly and enforces one exclusive ene/diene equivalence class per substrate.
It visits all accepted raw paths and both connection orientations, including
C≡C ene sites, and retains distinct product stereoisomers. Canonical Kekulé
assignment precedes explicit-H addition. The CSV and its audit sidecar distinguish
unique products from site/orientation pathways and flag explicit truncation.
This boundary reuses site predicates, not the entire ZINC population filter.
A Cartesian substrate-pair index is not a product list or proof of reaction
success; primary graph enumeration does not include downstream eliminations or
establish energetic accessibility.
