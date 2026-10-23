# Diels–Alder substrate screening

`reactionopt.screen-substrates` converts mounted ZINC stock files into two
substrate collections. The owning implementation is `tricycle-reactionopt`;
the application handles invocation and task records. The request is
[`configs/zinc-substrate-screening.toml`](../configs/zinc-substrate-screening.toml).
Its `reference_notebook` records the source notebook revision. Planning does not
open the source directory, download data, or read credentials.

## Rulebook: `da-substrates-v3`

The following rules define acceptance. They are graph screening rules,
not evidence of reaction feasibility or a substitute for later calculations.

| ID | Scope | Acceptance condition |
| --- | --- | --- |
| R01 | Both | RDKit can parse and sanitize a nonempty SMILES. Invalid structures are rejected, never repaired. |
| R02 | Both | Every element belongs to `allowed_elements`: C, H, O, N, F, Cl, S, P in the project request. B, Si, Br and I are excluded. |
| R03 | Both | Total formal charge is zero. Oppositely charged atoms are allowed when their sum is zero. |
| R04 | Both | No atom has radical electrons. |
| R05 | Both | Triple bonds are allowed. A nitrile is an allowed functional group, not by itself an ene center. |
| R06 | Ene | At least one neutral C/N double bond matches `[#6+0,#7+0]=[#6+0,#7+0]`, or a neutral C≡C matches `[#6+0]#[#6+0]`, after Kekulé conversion. |
| R06 | Diene | At least one conjugated neutral C/N path matches `[#6+0,#7+0]=[#6+0,#7+0]-[#6+0,#7+0]=[#6+0,#7+0]` after Kekulé conversion. |
| R07 | Both | Every terminal saturated acyclic C/H branch has at most `max_alkyl_carbons` carbons (2 in the project request). |
| R08 | Both | No unspecified stereochemistry under the reference's explicit-H double-bond/ring check and stereo enumeration before and after removal of explicit Hs. |
| R09 | Diene site | Reject a matched four-atom path when its central single bond is a ring bond and exactly one of its two flanking double bonds is a ring bond. This is the retained endocyclic/exocyclic topology gate. |
| R10 | Diene collection | At least one matched diene site passes R09. A blocked site or an unrelated ring cannot veto another accepted site. The old terminal-atom ring-membership veto is removed. |

All applicable rules must pass. A molecule can belong to both collections.
There is **no heavy-atom limit**, no local symmetry or mirror-equivalence
requirement, no scaffold representative selection, no fixed sample size, and
no 3D embedding gate. Both specified enantiomers can pass.

**R08 applies to deterministic ZINC candidate admission only.** Missing historical
stereo annotation must not exclude a literature molecule or count as a failure
of historical overlap. Primary historical overlap uses canonical connectivity
with stereo removed from both sides, retaining isotopes, charge, fragments and
bond orders. Known stereo annotations can support a separate secondary analysis.
Strict rule replay (including R08) is a ZINC-admission diagnostic, not historical
coverage or measured stock overlap.

`SubstrateScreener.evaluate` remains the strict scanner entry point.
`evaluate_historical_connectivity` skips only R08 and evaluates all remaining
rules, including later ring predicates. It is a non-stereo policy-compatibility
diagnostic, not a substitute for matching historical connectivity to an actual
ZINC inventory. Do not count every first-failure R08 record as otherwise passing.

O and S remain allowed molecular elements, but **O/S atoms are intentionally
excluded from reacting centers**. C=O, C=S, N=O and O/S-containing four-atom
paths do not establish eligibility. A furan or thiophene may qualify through a
four-carbon conjugated path; its ring O/S is outside that path. Neutral C=N
centers remain supported. C≡N and N≡N do not independently qualify as ene centers.
Enyne-only paths do not qualify as dienes; the four-atom query still requires
two double bonds.

R07 examines both sides of each non-ring single bond. A qualifying side contains
only neutral, nonradical, non-ring sp3 carbons and their hydrogens. It connects to
the rest of the molecule through that bond only. Count **all** branch carbons,
not the longest path. Keep maximal branches for diagnostic atom indices.
Reactive C/N double-bond or C≡C atoms cannot be members of these saturated branches.
The attachment atom may be carbon, a ring atom, or a heteroatom; for example,
propoxy and N-propyl groups are covered too.

| Example SMILES | R07 result | Meaning |
| --- | --- | --- |
| `C=CCC` | Pass | Ethyl attached to an ene |
| `C=CCCC` | Reject | Propyl |
| `C=CC(C)C` | Reject | Isopropyl has three carbons |
| `C=CC(C)(C)C` | Reject | tert-Butyl has four carbons |
| `C=COCC` / `C=COCCC` | Pass / reject | Ethoxy / propoxy |
| `C=CC1CCCCC1` | Pass | Ring is not an acyclic alkyl branch |
| `C=CCCCO` | Pass | Hydroxy-functionalized chain has two attachments to the retained structure |
| `C=C[C@H](O)CCC` | Reject | The independently detachable propyl tail still qualifies |
| `C=CCCCCC=C` | Pass | A linker connecting two ene sites is not a terminal branch |
| `C=C/C=C/CC` | Pass | Diene atoms are not counted as an alkyl substituent |

Passing R07 alone does not imply acceptance by the other rules.
This definition deliberately does not collapse functionalized chains, rings,
multiple reactive sites, tautomers, protonation states, isotopes or specified
stereoisomers. No additional subjective "meaningless extension" rules are
enabled. Future changes require explicit chemical definitions, examples and
a reviewed request/version; do not infer them from molecular size.

## Site-based ring policy

Substructure matching calls `Chem.Kekulize` without clearing aromatic flags and
uses the default `useChirality=False`. Every matched neutral C/N
`A=B-C=D` path is classified independently by `diene_site_reason`.
The path is blocked only when `B-C` is a ring bond and exactly one of `A=B`
and `C=D` is a ring bond. Reversing the path gives the same result. The molecule
passes the diene ring gate if **any** matched path is accepted.

This replaces the global single-double-single ring exclusion (old R09.1), the
old terminal-atom ring-membership veto and the three-family whitelist. The
retained endocyclic/exocyclic predicate (old R09.2) is applied to the actual
diene path only. There are no scaffold-specific exceptions or ring-size
thresholds. This is an explicit project topology filter, not a proof of
s-cis accessibility, a reaction-rate prediction or a universal assertion about
all possible macrocycles. No conformer or barrier calculation is performed.

| Example | Diene site result, subject to the other gates |
| --- | --- |
| A: 1,3-cyclohexadiene `C1=CC=CCC1` | Accepted; all three path bonds are ring bonds |
| B: phenylbutadiene `C=C/C=C/c1ccccc1` | Accepted; phenyl cannot veto the acyclic path |
| C: MFP pyrazole `CC1(F)C(c2ccccc2)=NN=C1c1ccccc1` | Accepted C=N–N=C path |
| D: `C=C1C=COC1` | Sole path blocked; one flanking double bond is exocyclic |
| E: `Cc1ccc(C)n1Cc1ccco1` | Accepted furan carbon path; remote pyrrole does not veto it |
| F: `n1nc2c(o1)S#S2` | Accepted C/N path; fused-ring terminal membership is no longer a veto |
| Cyclopentadiene / 1,2,4,5-tetrazine / anthracene | Accepted paths without a family whitelist |
| A blocked D-like site plus an independent accepted site | Molecule retained; blocked site still fails R09 |

Aromatic Kekule paths remain within the broad graph candidate definition.
Consequently benzene and naphthalene are no longer globally rejected as dienes.
Admission must not be interpreted as evidence of useful uncatalyzed DA reactivity.
No aromaticity/activation-energy exclusion has been added. Such a restriction
would require a separate explicit chemical definition. The fused sulfur example
is a historical computational model, not a claim of purchasability or stability.

O/S atoms remain excluded from the matched reacting path, not from the whole
molecule. Other gates still apply, including charge, terminal alkyl and specified
stereo for ZINC. Accepted molecule lists are not reaction-site masks: downstream
reaction enumeration must apply the site predicate to its chosen paths. The
separate enumerator is not automatically changed by this screening update.

The previous rule version is rejected by the current request validator rather
than silently reinterpreted. Existing source snapshots and old run outputs retain
their recorded version and hashes; fresh scans use a fresh directory. The
notebook link documents ancestry, not identity with the approved revised policy.

This update changes **substrate screening**. The separate `enumerate-da`
reaction template currently describes double-bond dienophiles; an accepted
C≡C substrate does not imply that this enumerator generates an alkyne DA product.
No reaction template or calculation protocol is changed by screening acceptance.

R08 checks explicit-H double bonds using symmetry ranks, exempting endpoints
whose containing rings are all smaller than seven atoms, then rejects if a
second distinct stereoisomer exists in either explicit-H or H-removed form.
The implementation evaluates this existence test by lazy enumeration, stopping
at the second result. It does not randomly sample up to three isomers as the
reference did. No 3D embedding or unspecified-isomer expansion is performed.
See [RDKit stereo enumeration documentation](https://www.rdkit.org/docs/source/rdkit.Chem.EnumerateStereoisomers.html).

## Request and outputs

Required: `source_dir`. Optional: `input_glob` (default `*/*.smi`), `output_dir`,
`max_records`, `reference_notebook`, and `[rules]`. The rules table accepts
`version`, `allowed_elements`, and `max_alkyl_carbons`; other fields are errors.
The version binds R01–R10 semantics; it is not a source revision. Source paths
are relative to the invocation work directory unless absolute. Inputs must have
the whitespace-separated header `smiles zinc_id` and exactly two fields per
nonempty data line. IDs remain strings, preserving leading zeros.

The task writes a new `screening/` directory within its output/run directory:

- `request.toml`: exact screening configuration.
- `ene.csv`, `diene.csv`: every accepted source record with original SMILES,
  canonical isomeric SMILES, canonical-string SHA-256 `structure_id`, ZINC ID,
  source path and line number. Duplicate records remain traceable. Consumers
  can group identical `structure_id` values rather than sample duplicate rows.
- `inputs.csv`: bytes read, SHA-256, record count and `fully_read` for each
  processed file. For a partial file, the hash covers only the consumed prefix.
- `summary.toml`: status, completeness, first-failure counts for each role,
  rule hash, implementation hashes, RDKit version and successful output hashes.

Records are processed in sorted file order and source row order. Counts are
first-failure counts, not counts of every rule that a molecule would fail.
Evaluation short-circuits: R01–R05 first; no match for either role rejects early;
otherwise R07 and R08 apply to both roles before role-specific R06/R09/R10.
Each role's counts sum to the number of processed records. Invalid SMILES are
counted; malformed file schemas, I/O errors and unexpected chemistry exceptions
fail the task and preserve partial outputs. An existing `screening/` directory
is never overwritten. This first implementation has no resume operation;
reruns use a new task directory. NAS source files are read only.

`max_records` is for validation probes. Truncation sets `complete=false` and
`status="partial"`; such output must not be published as a complete sampling
space. A source read failure is also never reported as completion.
Complete reusable datasets belong under `artifacts/datasets/` or the configured
shared store, with task records referencing their verified hashes. This
capability initially writes task-owned screening outputs; it does not publish
a dataset, enumerate the ene×diene Cartesian product, or submit calculations.
