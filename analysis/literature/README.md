# Offline Diels–Alder literature inventories

These modules prepare retrospective, source-bound inventories. They do not decide
runtime sampling eligibility or alter project screening rules.

### Independent chemical dimensions relative to the screened pool

`substrate_marginals.py` aggregates each chemical dimension independently from
the complete P95 pool's frozen feature records. It also joins the final selection
to those same records and annotates distinct historical role-specific molecules
using the frozen runtime classifier. It does not cross-product dimensions or
change site admission. Unassignable historical molecules remain in every
denominator and receive explicit `Unassigned` bins; detailed reasons are retained.
The full Cartesian candidate pool has the same role marginals as its constituent
molecular pools, so no pair enumeration or random sampling is required.

The six dimensions are core atom/bond types, direct core-external heavy-atom
connections, non-ring external connections, core ring-bond count, core aromaticity,
and site-attached functional groups. The last dimension is nonexclusive.
`substrate_marginals_report.py` exports grouped percentage bars and percentage-point
differences from the screened baseline, with ene and diene separated. All other
dimensions conserve 100%, including unresolved historical assignments.

```bash
PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src uv run --project analysis --locked python -m analysis.literature.substrate_marginals prepare configs/da-substrate-marginals.toml
uv run --project analysis --group chemical-space --locked python -m analysis.literature.substrate_marginals render /path/to/output
```

Preparation requires a fresh output directory and validates frozen source,
classifier and RDKit bindings. Reports, figures, dimension counts, annotation
coverage, captions and manifests go under `reports/`. Validate marginal counting,
explicit unresolved categories and baseline differences with
`tests/analysis/test_substrate_marginals.py`. A supported structural site does
not establish which atoms reacted in a historical observation.

### Combinatorial pair spaces

`pair_space.py` consumes a checksum-bound molecular projection snapshot and its
retained historical pairs. It samples ordered Cartesian pair indices without
materializing the full product. Stock and screened pairs are two-stage samples
conditional on the existing random molecular inventories; selected pairs sample
the full frozen selection product. Historical pairs are included once each and
are never Cartesian-completed. The unrestricted stock product is a structural
background, not an eligible reaction pool.

Configure paths, sample size, clustering and reducer settings in
`configs/da-pair-space.toml`. The pair PCA and UMAP fit only the sampled stock
pairs, using ordered concatenated chiral ECFP6 fingerprints. They are separate
from the single-molecule reducers. Structural heatmaps use one stock-trained
MiniBatchKMeans partition of the existing molecular PCA scores on both axes.
Candidate heatmaps are outer products of role cluster counts; historical
heatmaps preserve actual pair associations. Selected heatmap counts are exact
for the full selected product; stock and screened heatmaps are sample estimates.

```bash
uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space prepare configs/da-pair-space.toml
uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space project /path/to/output
uv run --project analysis --group chemical-space --locked python -m analysis.literature.pair_space render /path/to/output
```

Preparation requires a fresh output directory and completed fits are immutable.
`pair_space_report.py` renders a two-row, five-column PCA/UMAP comparison with
stock backgrounds in columns 2–4 and all spaces in column 5, plus four normalized
cluster heatmaps. Scatter panels show every sampled pair without density
normalization; overlapping groups can obscure earlier points. Outputs in `reports/` include PNG/SVG/PDF figures, pair
identities and coordinates, counts, models, provenance, sampling diagnostics,
captions, quality records and a figure bundle. Validate Cartesian sampling,
role order and preservation of historical associations with
`tests/analysis/test_pair_space.py`; stock-only fitting is covered by
`tests/analysis/test_molecular_projection.py` and actual model checks.

### Molecular spaces in a stock-trained reference

`molecular_projection.py` samples the complete mounted ZINC inventory and the
frozen, P95-truncated screened pools, then includes every final selected and
recoverable historical role-specific molecule. It uses single-molecule chiral
ECFP6 features. Ene and diene are analyzed separately in the same stock-fitted
coordinate system; their fingerprints are never concatenated. The historical
input is an explicit retained release with computational records only.

Configure input snapshots, output, random sample sizes, seeds, fingerprint and
reducer settings in `configs/da-molecular-projection.toml`. Paths resolve against
the working directory. ZINC is sampled uniformly over inventory records before
canonical graph deduplication; screened pools are sampled uniformly over their
unique canonical isomeric graphs. Disjoint audit samples describe descriptor
agreement, and full screened class counts provide a population comparison.
These diagnostics do not prove identical distributions or rare-motif coverage.

```bash
uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection prepare configs/da-molecular-projection.toml
uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection project /path/to/output
uv run --project analysis --group chemical-space --locked python -m analysis.literature.molecular_projection render /path/to/output
```

Preparation verifies source-file and selection bindings. Both PCA and UMAP fit
only the valid unique graphs from the stock training sample; all other graphs
use `transform`. Canonical molecular identity joins groups to one coordinate
row, so overlapping memberships cannot produce different positions. UMAP uses
Euclidean distances in stock-fitted, unwhitened PCA space. Preserved source stereo
does not imply that unspecified historical stereochemistry has been inferred.
No screening, selection, model-training or reaction-calculation protocol changes
are made. Preparation needs a fresh output directory, and completed reducer fits
cannot be overwritten.

`molecular_projection_report.py` owns the plots and comparison report. It exports
five figures: one for each of the four spaces and a fifth overlaying all spaces.
Each figure uses ene/diene rows and PCA/UMAP columns. The first shows ZINC alone;
the second, third and fourth overlay their named space on a gray ZINC background;
the fifth overlays all four spaces. The common unrestricted stock reference is
repeated in both role rows of the stock figure. PNG/SVG/PDF exports go under
`figures/five-space-comparison/`, with shared axis bounds, a coordinate
table, captions and alt text, sample audits, reference-distance diagnostics,
model objects and checksum manifests. Read joblib models only from trusted local
artifacts in the recorded environment. Plot density is descriptive because
groups differ in sample size. Validate stock-only fitting, sample disjointness,
role isolation and graph identity with `tests/analysis/test_molecular_projection.py`.
The combined figure `combined-five-spaces` places the five views in columns,
with ene PCA, ene UMAP, diene PCA and diene UMAP as four rows. It is rendered
directly from saved coordinates, preserving native vector labels and common axes.

The current historical DA reference includes computational observations only.
Experimental literature observations are excluded from the reference space and
its coverage denominators because their literature coverage is incomplete.
Use the computational retained release for new connectivity, structure and joint
ZINC comparisons. Mixed-source papers and pairs retain only computational records;
experimental kinetics compilations are excluded even if an export calls them
`Computed`. This scope does not imply exhaustive computational-literature coverage.
Existing mixed-source reports remain historical evidence, not the current reference.
Shared observation records now contribute only to their earliest publication.
After attribution, exclude publications with at most 20 recoverable ordered
substrate pairs. This threshold counts source stereochemical pairs, not
stereo-stripped connectivity pairs. Independent calculations of the same pair
remain distinct records. Excluding an early paper does not transfer its records
to a later paper. Nonpublication repository locators remain provenance only.

`connectivity_coverage.py` builds the primary historical reference with stereo
removed on both sides while retaining isotopes, formal charge, fragments and
bond orders. Ordered roles remain separate. It exports source stereo variants
and provenance, connectivity pairs and a nonchiral ECFP6 reference. The runtime
`evaluate_historical_connectivity` diagnostic evaluates the remaining policy
without R08; it cannot establish inventory overlap. Stock overlap stays null
when no inventory was measured. Strict ZINC admission still requires R08.

Use the package import paths shown below and invoke this module with `--release`,
`--request` and an empty `--out`. Validate with
`tests/analysis/test_da_connectivity_coverage.py`. Existing chiral embeddings
and original source annotations remain unchanged.

`structure_preferences.py` describes the retained historical ene/diene space,
deduplicating molecules separately by source role. It exports molecular motif
prevalence by experimental/computational source, per-publication balanced
prevalence, descriptor distributions, scaffolds, motif pair co-occurrences, and
first-failure compatibility under the currently configured runtime substrate screener. Motifs
are nonexclusive molecular presence tests, not assigned reacting centers or
evidence of favorable reactivity. Input-only and catalyst-unconfirmed records
cannot enter this analysis. Its reference ECFP6 archive contains one radius-three,
2048-bit chiral fingerprint per role/molecule. Empty Murcko scaffolds do not
identify a shared acyclic reaction core.
Its strict rule replay includes R08 and must not be called historical overlap;
use the separate connectivity comparison for that purpose.

Run from the checkout, making the owning runtime package interfaces available
to the isolated analysis environment:

```bash
PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src \
uv run --project analysis --locked python -m analysis.literature.structure_preferences \
  --release /path/to/retained-report --request configs/zinc-substrate-screening.toml \
  --out /path/to/new-structure-audit
```

This command does not inspect the NAS or modify the request. Report authoring
and proposed screening changes remain separate from runtime policy. Validate
motif semantics, aromatic matching, molecule deduplication and paper weighting
with `tests/analysis/test_da_structure_preferences.py` using the same package
import paths.

`paper_report.py` prepares a Markdown report with per-publication observation
counts, evidence tiers, resolved endpoint sets, projected pairs, reported scope
and source reuse notes. It includes the annotated bibliography, linked papers,
repository identifiers and unresolved literal source identifiers. Empty counts
mean no extracted rows, not zero reactions in the paper. Shared citations and
reused datasets make per-paper contributions nonadditive. Supplementary DOI
suffixes are linked to their parent paper, while truncated DOI strings are never
completed by guessing. Cached bibliographic metadata is used without starting a
new literature search.

Explicit method descriptions classify experimental kinetics compilations as
experimental even when their historical export container says `Computed`.
Classification corrections are recorded by source record ID. The report writes
an optional pair-category override for the existing projection renderer; its
pair IDs, ordered molecules and observation IDs must match the frozen projection
input exactly. Figures can be written to the report without refitting embeddings:

```bash
uv run --project analysis --locked python -m analysis.literature.paper_report \
  --out /path/to/new-paper-report
uv run --project analysis --locked python -m analysis.literature.projections render \
  --out /path/to/existing-projections --figure-dir /path/to/new-paper-report/figures \
  --pairs-override /path/to/new-paper-report/projection-source-categories.json
```

Validate citation normalization, evidence-tier accounting and projection source
categories with `tests/analysis/test_da_paper_report.py` and
`tests/analysis/test_da_projections.py`.

`catalyst_review.py` applies an explicitly reviewed, checksum-bound evidence
specification when the user selects a catalyst-only inclusion rule. It preserves
historical structure and mechanism flags, separates substrate-only reconstructed
inputs from completed data, retains previously screened observations without
claiming a fresh audit, and leaves incomplete catalyst evidence unresolved.
Computational absence of a catalyst is scoped to the modeled system. A review
cannot turn a substrate-only model into evidence of catalyst-free experimental
conditions. Unknown pending source groups and changed evidence hashes fail closed.
Retained Lording TS models require an exact native atom-composition match to their
two substrate molecules, preventing blanket inclusion of catalytic comparisons.

```bash
uv run --project analysis --locked python -m analysis.literature.catalyst_review \
  --specification /path/to/review-specification.json \
  --report-dir /path/to/existing-paper-report --out /path/to/new-catalyst-review
```

Outputs include all reaction rows with separate catalyst decisions, evidence
records, per-source counts, an English Markdown report and an audit. Validate
the decision boundary with `tests/analysis/test_da_catalyst_review.py`.

`retained_release.py` publishes only computational `include_data` observations from an existing
catalyst review when uncertain records are to be removed. It writes one current
reaction CSV, fresh per-publication counts, and a Markdown report. Excluded
observations and reconstructed input candidates go to a separate audit directory.
It consumes the cached bibliography without acquiring new literature. Both output
directories must be empty. Preserve the preceding release before replacing it.

```bash
uv run --project analysis --locked python -m analysis.literature.retained_release \
  --source-review /path/to/reaction-catalyst-review.csv \
  --bibliography /path/to/paper-contributions.json \
  --projections /path/to/existing-projections \
  --publication-policy configs/da-historical-publication-policy.json \
  --out /path/to/new-retained-report --exclusions /path/to/excluded-record-audit
```

The publication policy sets `minimum_pairs` (inclusive) and verified
`publication_dates` entries containing ISO `date` and evidence `source` URL.
Bibliography years resolve cross-year order; shared same-year citations require
full dates, and missing dates or tied earliest dates stop processing for review.
The report records the policy and source hash. Exclusion outputs preserve the
original records, per-record attribution and per-publication scope decisions.
Omitting the policy reproduces the computational-only inventory before this
publication filter; current reference builds must supply the configured policy.

The renderer's `--retained-records /path/to/reactions.csv` option removes absent
observation IDs and recomputes all pair provenance and source memberships. It
preserves the saved ordered molecules and coordinate indices. The displayed
subset is not refitted: captions and audits distinguish the original embedding
fit from the current displayed records. Retained observations without typed
independent molecular roles stay in the table and omission ledger. Validate
provenance trimming and eligibility boundaries in `test_da_projections.py`.

`projections.py` prepares descriptive ECFP6 projections of recoverable,
intermolecular ene/diene pairs from a consolidated summary and its provenance
ledger. It reads typed molecular fields from the bound original records, never
interprets source compound codes as SMILES, removes atom-map labels while
retaining supplied stereo/charge/fragments, and collapses repeated observations
at the ordered canonical reactant-pair level. Source issues, missing molecular
graphs and whole-reactant intramolecular cases are exported as omissions.
Accepted and pending observations remain included. Rendering uses only two
source colors: experimental and computational. Reconstructed enumerated inputs
share the computational color. Pairs with both source types use two-color
markers, and legend counts report nonexclusive memberships. Original inventory
categories and evidence status remain preserved independently of display colors.
For computational-only references, legends and captions describe computational
data only, with no empty experimental category or dual-source explanation.
Joint ZINC plots likewise omit historical source categories absent from the data.

The role-specific radius-three, 2048-bit Morgan fingerprints include chirality
and are concatenated to 4096 bits. Centered, unwhitened PCA is fitted without
variance scaling. Its first 50 scores feed both Euclidean t-SNE and UMAP; these
nonlinear views do not use Tanimoto distance. Fixed seeds, actual dependencies,
parameters, retained variance, pair-to-source links, omission reasons and output
hashes accompany PNG/SVG/PDF figures and coordinates. A projection is a
descriptive view, not evidence of reaction feasibility or complete literature
coverage. Preparation rejects nonempty output directories and completed
embedding results cannot be silently overwritten.

Run preparation, projection and rendering in sequence from the repository root:

```bash
uv run --project analysis --locked python -m analysis.literature.projections prepare \
  --summary /path/to/workbook-data.json --provenance /path/to/summary-provenance.json \
  --root /path/to/TriCycle --out /path/to/new-projections
uv run --project analysis --locked --with scikit-learn==1.9.1 --with umap-learn==0.5.12 \
  python -m analysis.literature.projections project --out /path/to/new-projections
uv run --project analysis --locked python -m analysis.literature.projections render \
  --out /path/to/new-projections
```

The projection-only dependencies use a task-local uv overlay; the shared analysis
environment and lockfile are preserved. Validate pair identity, role ordering,
compound-code exclusion and mixed provenance with
`tests/analysis/test_da_projections.py`.

- `da_space.py` reads downloaded mapped reaction tables, substituent-code tables,
  TCO/tetrazine records and CIMtools RDF. It preserves source provenance, separates
  mechanism evidence tiers, and exports source identities plus a connectivity
  projection. Graph topology establishes a reaction class, never concertedness.
- `pdf_evidence.py` extracts Ravasco SI table cells using character positions to
  preserve decimal points and minus signs. Run with PyMuPDF in an isolated
  environment; it is not a runtime dependency.
- `ravasco_inventory.py` retains source-coded kinetics and provisional
  coordinate-derived molecular graphs. Unknown charges, ambiguous labels and
  Eyring inconsistencies remain unresolved rather than being imputed.
- `report.py` builds an English searchable HTML report and RIS bibliography from
  explicit metadata, curator annotations and extracted inventories.
- `expansion.py` inventories additional Gaussian ground states, reconstructed
  AMADAR input cuts and named polymer-building-block energy rows. It preserves
  unresolved pathway and source-ID joins separately from the accepted space.
  An archive member or a retro-DA graph is not proof of a successful concerted
  calculation. Run with `--source /path/to/sources --out /path/to/new-expansion`.
- `reaction_table.py` joins original products to the extracted inventory and
  exports reaction-level CSV tables plus a full observation JSONL ledger. It
  merges source citations at the same chemical/evidence resolution, preserves
  method-specific measurements, and keeps missing products and unverified
  mechanisms outside the main reaction table.
  Intermolecular source-complex pathways retain literal, complex-referenced
  Gibbs quantities independently of absolute coordinate energies. Native
  reactant components and supplied product graphs must match exactly;
  absent method-specific product geometries remain pending. Source mechanism
  reviews and full mode/IRC audits are separate evidence, and a product from
  another method or a later cascade stage must not complete the record.
  Native TSs with independently transcribed two-dimensional scheme products
  may be retained as pending associations. This does not create an optimized
  product geometry, count an unprovided mode list, or turn composite 0 K/H/G
  quantities into electronic energies or activation barriers. Source catalytic
  exclusions and endpoint element/isotope/charge checks remain explicit.
  Run with `--data /path/to/data-root --out /path/to/new-table-report`.
  `reaction_workbook.mjs` formats its `workbook-data.json` with the separately
  installed Artifact Tool runtime; no project runtime package depends on it.
  An optional third argument chooses the output workbook filename.
  A sheet specification can supply `numberFormats` keyed by numeric column
  name when source-specific energy precision differs from the default format.
- `experimental_table.py` exports manually source-bound experimental scope
  observations and checksum-verified kinetic measurements. Yield type,
  failed tests, work-up product stage and unresolved source identities remain
  explicit; unreviewed mechanism records stay in a separate worksheet.
  Curated rates retain units, reported uncertainties and direct versus
  competition-derived measurement methods. Conversion and bounded reaction
  times are separate from product yields.
  Run with `--data /path/to/data-root --curated /path/to/curated-scope.json
  --out /path/to/new-experimental-report`.
  Optional paired `--kinetic-fits` and `--arrhenius-fits` JSON inputs add
  source-fit worksheets. Kinetic fits join an existing `experiment_record_id`
  and `arrhenius_fit_id`; Arrhenius groups retain their reported temperature
  subset. Alternative orders fitted to one conversion series do not increase
  the experiment count. Apparent coefficients retain source units and are
  not automatically promoted to molecular second-order constants. Native
  forward/reverse material rates may be retained alongside normalized k2.
  Digitized intramolecular substrates stay in `tethered_reactant_smiles`,
  with `topology=intramolecular` and no independent ene/diene SMILES. The
  exporter checks endpoint atom/isotope/charge balance; source scheme
  connectivity and stereochemical resolution must remain explicitly distinct.
- `reaction_qm.py` scans a checksum-verified mixed reaction CSV in both directions
  for isolated intermolecular or tethered 4+2 graph changes. It preserves source
  atom maps, direction and thermochemical fields. Graph matches and the source's
  reported IRC verification remain separate evidence.
  The shared `da_space.resonance_forms` helper preserves explicit alternative
  Kekule bond orders; re-kekulizing supplied forms can erase alternatives.
  The scanner retains its aromatic-only search and 32-form limit. Saturation
  is reported as unresolved. Historical extraction records are not overwritten
  when auditing representation changes. All distinct mapped six-atom paths
  participate in the uniqueness check, including alternatives with the same
  unmapped substrate identity. Historical ambiguous records may be supplied
  to `reaction_table.py` with `classification_status` set to
  `pending_ambiguous_resonance_centers` and an explicit `classification_audit`
  locator. These remain in Pending with their earlier role/map fields marked
  provisional. Unknown classification values are rejected.
- `acquire_ranges.py` retrieves an explicitly supplied public asset using bounded
  HTTP byte ranges, preserves interrupted transfers, and verifies publisher size
  and MD5 before making the final file available for extraction.
- `ts_inventory.py` transcribes single-column TS coordinates and absolute
  electronic energies from extracted SI text. A checksum-bound, externally
  reviewed scheme specification supplies selected blocks, atom order and bond
  edits. Reactant connectivity must agree across supplied cutoffs. Products
  retain the scheme evidence tier; no endpoint optimization, unreported stereo,
  activation barrier or additional substrate combination is inferred.
  Run with `--source /path/to/si.txt --pdf /path/to/si.pdf
  --spec /path/to/reviewed-scheme.json --out /path/to/new-inventory`.
- `positioned_ts.py` recovers multi-column TS evidence from positioned PDF
  characters using an externally supplied layout and checksum binding. It
  checks literal block and atom counts, follows same-column page continuations,
  and assigns source cases by table-row position. Reviewed numeric token joins
  must preserve the original digits. Absolute electronic energies and ZPVE remain
  separate; failed neutral graph recovery, missing products, frequency counts,
  and discrepancies with reported inventory sizes stay explicit. Recovered
  connectivity projections do not resolve source E/Z or product stereochemistry.
  Run with `--positioned /path/to/positioned-characters.json --pdf /path/to/si.pdf
  --spec /path/to/reviewed-layout.json --out /path/to/new-inventory`.
- `coordinate_benchmarks.py` audits a publisher-checksum-bound BH9 coordinate
  archive and classifies existing endpoint pairs. It supports heteroatom and
  alkyne DA centers, preserves alternative Kekule assignments, and requires
  exact observed-reactant agreement without generating product records.
  Native DB stoichiometry, coordinates and all three reference energies are
  checked together. Shared transition structures for alternative non-DA channels
  stay mechanism-pending, and source class labels alone do not establish DA.
  Run with `--archive /path/to/source.zip --metadata /path/to/publisher.json
  --review /path/to/reviewed-source.json --out /path/to/new-inventory`.
- `amadar_inventory.py` joins native TS numbering to independently published
  ene/diene/product SMILES, compares the two related paper snapshots, and checks
  coordinate composition and endpoint graphs. A checksum-bound external review
  supplies case-specific mechanism evidence; TS presence or a synchronicity
  threshold alone cannot promote a case. Source coordinates, reported mode,
  unmatched input rows, ambiguous geometry mappings and conflicting paper counts
  remain explicit. No product is generated or optimized. Original trajectories
  are not independently re-audited. Run with `--source /path/to/source-directory
  --review /path/to/reviewed-source.json --out /path/to/new-inventory`.

Use Python 3.11 or later and RDKit from the existing analysis environment.
The PDF-only preprocessing command can use an isolated tool environment:

```bash
uv run --no-project --with pymupdf python -m analysis.literature.pdf_evidence \
  --pdf /path/to/ravasco-si.pdf --out /path/to/ravasco-tables-positioned.json
python -m analysis.literature.da_space --source /path/to/sources --out /path/to/new-space
python -m analysis.literature.ravasco_inventory \
  --source /path/to/sources --out /path/to/new-ravasco-audit
python -m analysis.literature.report --data /path/to/data-root --out /path/to/new-report
```

The report data root contains `sources/`, `study-annotations.json`, `space/` and
`ravasco-audit/`. Store source assets under `artifacts/` and reports under
`reports/`, following repository record scope. Never add unreviewed search hits,
predicted-only candidates or Cartesian-completed pairs to an observed-data count.

Validate changes with `tests/analysis/test_da_literature.py`, the extraction
exception ledger, source hashes, row accounting and visual checks of relevant PDF
tables. Test unsupported reaction classes as well as ring paths whose reactive
four-atom path is not the shortest graph path.

### Current site-based screening diagnostics

The current request binds a site-based diene ring policy. Motif analysis reports
`constrained_endocyclic_exocyclic_diene_site_present` separately from
`accepted_diene_site_present`; the presence of a blocked site does not imply
molecule rejection. Historical diagnostics skip R08 only and preserve the
connectivity reference and provenance. A rule replay is not measured NAS stock
overlap. See the [screening rulebook](../../docs/substrate-screening.md) for the
exact site predicate and broad aromatic candidate semantics.

`diene_site_atlas.py` draws a retrospective review atlas from the CSV of
remaining local-gate failures. It verifies each original source stereo variant
against the current runtime predicate without assigning stereo, depicts one
representative per connectivity group, and highlights every blocked path.
Red marks the diene path; orange marks its ring central single bond. Outputs
include paged PNG/SVG sheets, individual SVGs, a searchable HTML gallery and a
source-bound index with atom paths and stable review IDs. Rendering does not
change screening policy or record user review decisions.

```bash
PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src \
uv run --project analysis --locked python -m analysis.literature.diene_site_atlas \
  --source /path/to/remaining-constrained-dienes.csv --out /path/to/new-atlas
```

### Frozen ZINC selection versus historical structure space

`zinc_projection.py` consumes a successful, independently frozen substrate
selection and then reads the historical connectivity reference. It verifies
selected-list hashes, stores the complete ordered Cartesian product as numeric
role indices, samples ZINC combinations without replacement using the recorded
seed, and combines them with every historical ordered source pair retaining
available stereo. Only identical isomeric pairs merge, retaining both source
memberships. ECFP6 uses the frozen selection chirality setting (enabled in the
project request) and is concatenated by role. The existing PCA/t-SNE/UMAP fitting interface is reused
on this new joint input; prior literature-only fits remain immutable.

Run with `uv run --project analysis --group chemical-space --locked`, providing
runtime package imports through the same `PYTHONPATH` convention above. The
`chemical-space` dependency group requires Python >=3.12 and pins the projection
libraries. The three stages are `prepare` (requires `--selection`, `--history` and
`--history-pairs`),
`project` and `render`, each with `--out`. Preparation measures historical overlap
and Tanimoto proximity only after the selection freeze; these cannot influence
selection. Tests protect the freeze boundary. Two-dimensional proximity is a
visual description, not a proof of reaction feasibility or historical coverage.

Screening-policy revisions affect fresh compatibility diagnostics only. They
do not reassign the source roles of historical reaction records, drop historical
projection points, or rewrite frozen reports. Graph motif presence is separate
from current benzene-site exclusion, site-count limits and exclusive stock roles.

`screening_stage_audit.py` replays a complete stock scan for cumulative stage
counts. It calls the authoritative runtime screener without changing its rules,
splits the combined site gate into explanatory raw-site, benzene and D-type
checks, treats the per-role and total site caps as full-molecule symmetry-class counts, and verifies every original first-outcome total and input hash. Counts
include source records, distinct stereoisomers and distinct connectivities. Each
identity survives
a stage if any actual stock entry passes that prefix; deduplication never admits
an unspecified stereoisomer. D-type path exclusion does not by itself remove a
molecule from the combined pool because its remaining ene bonds can qualify.

Run `python -m analysis.literature.screening_stage_audit --screening /path/to/screening
--selection /path/to/frozen-selection --out /path/to/empty-audit --workers 16`
with the runtime package imports available. `--selection` optionally verifies
the final unique role counts against the frozen pools. The report preserves
the diagnostic order and its distinction from a different proposed filter order.
This analysis does not rerun clustering, refit projections or inspect historical
molecules. Validate record/identity counting and serial/parallel agreement with
`tests/analysis/test_screening_stage_audit.py`.

The current ZINC selection uses canonical isomeric identities and chiral ECFP6.
`zinc_projection prepare` requires `--history-pairs` pointing to the retained
source-pair JSON, in addition to the frozen connectivity reference in `--history`.
It verifies that the source pairs collapse to the same historical connectivity
scope. Available source stereo is retained for projection and missing stereo
is not invented. Stereo-independent coverage and nonchiral retrospective
similarity remain separate diagnostics, never selection inputs. The stage
audit reports distinct stereoisomers as well as distinct connectivities.

### Structural class proportion figures

`class_distributions.py` reads a completed structural-classification report,
verifies its count-table hash, and plots proportions of distinct admitted
stereoisomers separately within each role. Source-row duplicates are not weights.
Run with the existing analysis plotting environment:

```bash
uv run --project analysis --locked python -m analysis.literature.class_distributions \
  --classification /path/to/completed-classification-report \
  --out /path/to/new-distribution-report
```

Outputs include the complete theoretical-cell proportion table (including zero
counts), a top-class overview with an explicit pooled remainder, structural
feature marginals, full paginated class bars, and a logarithmic rank-abundance
plot with a rank-to-class lookup. Percentages are descriptive counts of the fixed
snapshot; no uncertainty model or sampling weights are introduced. Plotting does
not change screening, classification, stereoisomer identity, or frozen selection.
Validate denominators, tail conservation and duplicate-ID rejection with
`tests/analysis/test_class_distributions.py`.

### Illustrated end-to-end substrate workflow report

`process_report.py` consumes the completed native screening summary, full and
actual-P95-truncated classifications, the frozen class-stratified MaxMin sample,
its independent validation, and matching joint projections and molecular atlases.
Source-row prefixes come from authoritative first outcomes; the combined site
gate is reported jointly instead of inventing separate sub-gate counts. Full
heavy-atom histograms and derived cutoffs come from the current truncation record. Configure the explicit source directories and
a fresh report output in `configs/da-substrate-process-report.toml`, then run:

```bash
uv run --project analysis --locked python -m analysis.literature.process_report \
  configs/da-substrate-process-report.toml
```

The report includes source-bound cumulative counts, site/role logic, illustrative
RDKit molecular drawings, full-pool heavy-atom histograms and CDF cutoffs,
post-truncation structural distributions, quotas and MaxMin logic, and frozen
historical-overlap evidence. Flowcharts are exported with Matplotlib and supplied
as editable Mermaid sources. Quantitative plots use the existing analysis
environment and snapshot denominators; no scientific runtime, admission rule,
candidate identity or selected membership is changed. Keep source rows,
stereoisomers, connectivity identities, raw sites, inequivalent site classes and
primary categories distinct when reviewing the output. Review generated images,
captions, links and text-layout evidence before packaging the report.

### Selected class examples with accepted-site highlights

`selected_class_atlas.py` draws the first two frozen within-class pick ranks for
every occupied primary class, separately for ene and diene. Singleton classes
remain singleton panels. It validates the source freeze, runtime predicates,
strict admission and primary class, then highlights all accepted raw sites in
the molecule's one symmetry-inequivalent class. Canonical drawing graphs match
the runtime atom-index convention; stereo is retained. Ene sites are blue,
diene cores teal, and diene central single bonds orange.

```bash
PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src \
uv run --project analysis --locked python -m analysis.literature.selected_class_atlas \
  --selection /path/to/frozen-stratified-selection --out /path/to/new-atlas
```

Outputs include separate paged PDF/PNG/SVG and searchable role galleries,
individual native molecular SVG/PNG drawings, a ZINC-ID/SMILES/class index, and
canonical atom/path highlighting diagnostics. Paged exports embed raster
depictions with vector page text; individual SVGs preserve vector chemistry.
This is visual inspection of existing samples, not a new selection or evidence
of DA reactivity. Original selected tables and freeze hashes remain unchanged.

Joint ZINC projection preparation accepts both frozen stereoisomer centroid
selections and the explicit stratified MaxMin selection schema. The latter
measures stock connectivity availability against its hash-bound classified
inventory, filtered by role, using a read-only SQLite connection. It does not
expect or create centroid-style role pool databases in a stratified selection.
This adapter changes input access only; chiral ECFP6 encoding, pair sampling,
projection settings, and retrospective history scope are unchanged.


### Native product-enumeration audit

`da_enumeration_audit.py` consumes the frozen selected-substrate CSVs and calls
the native `tricycle_reactionopt` enumerator. It checks two simple partner probes
per selected molecule, plus one representative of every occupied ene/diene
class pair. Full product and pathway records go to the configured independent
audit directory. The class matrix also uses an independent RDKit reaction-SMARTS
connectivity oracle; all products pass explicit-H atom-map conservation and the
strict native reaction parser. No historical priors or selection changes occur.

```bash
PYTHONPATH=packages/tricycle-core/src:packages/tricycle-rits/src:packages/tricycle-reactionopt/src \
  .venv/bin/python analysis/literature/da_enumeration_audit.py \
  configs/da-product-enumeration-audit.toml
```

Use a fresh output directory for every audit; input, code and result hashes are
recorded. This is representative combination validation, not enumeration of
every pair in the selected Cartesian space.

`da_enumeration_report.py AUDIT_DIR REPORT_DIR` verifies the completed audit's
source/output hashes, creates an English Markdown validation report, and draws
all primary products of expanded-scope molecular examples with RDKit. Report
outputs belong under `reports/`; a fresh report directory is required.
