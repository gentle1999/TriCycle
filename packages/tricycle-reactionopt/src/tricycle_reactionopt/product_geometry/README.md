# Product-derived geometry

This is the maintained in-project implementation of the product-backward 4+2
mode. It has no ReactionOpt package, source checkout, external interpreter,
worker implementation, or network dependency. The public request/profile integration
is in `../product_backward.py`. The implementation uses RDKit, NumPy, ASE,
GFN-FF, and joblib through the package's `product-backward` extra.

The internal dependency direction is:

- `settings`, `molecules`, `embedding_bounds`, `embedding`, and `force_fields`: numerical defaults,
  conformer operations, constrained embedding, and restrained optimization.
- `bindings`: dependency-light source provenance shared by profile/cache callers.
- `contracts`: paired product/TS records, using the existing TriCycle
  `ReactionPathContext`, with map, element, finite-coordinate and topology checks.
- `geometry`: reaction topology and bond/clash checks.
- `stereo`: precursor stereo constraints and endpoint consistency.
- `symmetry`: reaction-coordinate symmetry and substituent correspondence.
- `torsions`: substituent torsion exploration and relaxation.
- `boat`: six-membered boat-core bounds and restrained deformation.
- `sampling`: product candidate generation, repair, filtering and diversity.
- `paths`: product conformer sets, forming-bond stretching and TS pruning.
- `pipeline`: graph-only reactant context, product seeding and TS orchestration.
- `precursors`: independent single-molecule sampling, process-isolated failures,
  canonical cache identity, atomic persistence and per-key interprocess locking.

The geometry pipeline does not depend on precursor coordinates or cache success.
The precursor cache uses the shared source binding contract and launches
only its own packaged worker module with the current interpreter. No module loads
historical source or implementations from tools/apps/analysis.
Geometry, force-field, stereo and pruning criteria remain enforced. AutoNEB,
generic reaction-model infrastructure and external CLI wrappers
are not part of this mode. The existing independent RitS branches are unchanged.

The input already contains every mapped hydrogen, so the pipeline does not add
hydrogens. Its precursor stereo reference follows RDKit's normal H-removal
semantics; full mapped H remain in all generated structures. Product and TS
arrays retain the global atom-map order; independent precursor ensembles retain
their corresponding subsets of those maps. The TS energy annotation is inherited
from the source product; it is not a calculated TS energy.

`embedding.fallback_embed` tries configured distance geometry, ETDGv2 with
random-coordinate initialization, then ETDGv2 and ETDG. These recovery
attempts disable basic-knowledge constraints (`useBasicKnowledge=False`) while
retaining experimental torsion preferences. Random-coordinate recovery retains
the configured seed, chirality enforcement, sampling controls and attempt budget.
The configured first attempt is unchanged. Each
attempt starts with a fresh conformer pool and retains only conformers passing
the existing stereoisomer check. The caller's parameters and input coordinates
are not mutated. The existing minimum-pool stopping rule is unchanged.
`EmbeddingAttempts` stores per-attempt method, seed, raw/accepted counts and
embedding exceptions. `sampling` reports an empty initial product pool with
these diagnostics instead of letting it reach downstream geometric filters.
`paths` does not repeat a failed product-generation call with identical settings.

If these attempts still leave an insufficient pool, `embedding_bounds` supplies
one final ETDGv2 random-coordinate proposal for recognized neutral N/O/S bridges
in bicyclo[2.2.1] cores. Recognition requires two five-membered rings sharing
exactly the three-atom bridge. O/S must be divalent and N trivalent; bridge atoms
must be nonaromatic, neutral, with only single bonds. The third N bond is outside
the matched three-atom bridge. Carbon bridgeheads must be SP3; nitrogen must be
nonaromatic with three single bonds and SP2/SP3 hybridization. Disconnected
molecules, ordinary monocyclic ethers/amines/thioethers, aromatic heterocycles,
oxidized sulfur and charged bridge atoms/heads are excluded.

A saturated SP3 carbon bridge in the same two-five-ring topology is also
recognized when at least one endpoint is a neutral, nonaromatic, trivalent
SP2 nitrogen with three single bonds. Only that matched nitrogen geometry
assumption is changed in the bounds-building copy; no carbon bridge angle
is explicitly relaxed. Carbon-only cores and already-SP3 N heads do not
activate this extension. The audit uses bridge element C and a null
`minimum_bridge_angle_degrees` entry for this N-proxy-only correction.

The distance matrix is rebuilt on a copy with eligible matched N represented
as pyramidal SP3. Already-SP3 nitrogen is not changed. Original bonded-pair
bounds are restored. The bridge endpoint lower bound may decrease to the
law-of-cosines distance using its bonded lower lengths and a 90-degree N/O or
80-degree S proposal angle; the original upper bound is retained. These are
narrowly scoped proposal envelopes, not universal bond-angle acceptance thresholds.
Triangle smoothing follows the local edits. Propagated nonbonded bounds can
change; inconsistent or nonfinite matrices fail explicitly. The audit records
`bridge_elements` and per-bridge `minimum_bridge_angle_degrees` alongside each
original/revised atom-pair interval. A failed embedding outside these recognized
cores does not authorize loosening unrelated distance bounds.

The original molecule, maps, charges and stereo remain unchanged. The final
attempt keeps ET enabled, K disabled and `enforceChirality=True`, using the
existing random-recovery seed, pruning, count and attempt budget. Its matrix
ledger identifies the motif, atom indices/maps, N assumptions and every original
and revised distance interval. Existing stereo, geometry, clash, optimization
and path filters remain authoritative. Constrained/boat embedding is unchanged.
The profile boundary scopes recovery recording to each call and saves
`product-backward/embedding.json` on success or failure, so evidence survives
conformer-pool rebuilding. Source hashes include the bounds implementation.

## Temporary nitrogen geometry stereo

Product enumeration leaves labile trivalent nitrogen unlabelled. Boat-core
construction handles neutral, nonaromatic, three-single-bond N atoms in the
reaction ring or attached to at least two ring atoms as temporary geometry
centers. Explicitly specified N stereo is never overwritten. Proposal copies
partition the existing per-matrix conformer budget across CW/CCW N assignments;
if there are more assignments than samples, the fixed budget limits sampling.
Copies use pyramidal N, ET without K, and enforced chirality. Recognized bridge
bounds corrections also seed the boat matrix before template distances are
applied. Returned molecular graphs retain the original N labels and identity.
Conformer property `TemporaryNitrogenStereo` records maps, temporary tags and
allocated versus total budget. These branches are not additional reaction paths.

During boat cleanup, signed improper dihedral restraints preserve each sampled
N branch and specified reacting-core centers. Targets are measured from that
seed; existing dihedral force constants and tolerances are reused, narrowing
the tolerance where necessary to avoid crossing a planar configuration. A
planar seed provides no handedness target. Existing product stereo checks still
reject incorrect carbon configurations. For this N scope, a stereo-inconsistent
projected boat seed is no longer used after both candidate filters fail.
Remote amines, charged/aromatic N and already specified N do not activate this
handling. No acceptance threshold or final product stereo identity is relaxed.

`generate_paths` returns accepted product/TS geometries and fully resolved product
and TS settings. It does not embed/optimize reactants or construct R endpoints. The profile entry point saves requests, local source hashes,
installed numerical-library versions, result coordinates, and failure logs.
No calculation is submitted remotely. Run the chemistry tests with:

```bash
uv run --all-packages --extra product-backward pytest \
  packages/tricycle-reactionopt/tests/test_product_backward.py \
  packages/tricycle-reactionopt/tests/test_product_embedding.py \
  packages/tricycle-reactionopt/tests/test_product_geometry.py
```
