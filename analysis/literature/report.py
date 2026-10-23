"""Build a local, searchable literature report from source-bound inventories."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub("<[^>]+>", "", value))).strip()


def build(data: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    source = data / "sources"
    metadata = {}
    raw_hits = []
    for path in source.glob("crossref-*.json"):
        value = json.loads(path.read_text())
        if isinstance(value, dict) and "message" in value:
            raw_hits.extend(value["message"].get("items", []))
    for item in raw_hits:
        metadata[item["DOI"].lower()] = item
    for path in sorted(source.glob("curated-crossref*.json")):
        for item in json.loads(path.read_text()):
            if "error" not in item:
                metadata[item["DOI"].lower()] = item
    for query in json.loads((source / "title-search.json").read_text()):
        for item in query.get("items", []):
            metadata[item["DOI"].lower()] = item
    studies = []
    for annotation in json.loads((data / "study-annotations.json").read_text()):
        item = metadata.get(annotation["doi"])
        if item is None:
            raise ValueError(f"Missing verified metadata: {annotation['doi']}")
        row = dict(annotation)
        row.update(
            title=clean(item["title"][0]),
            authors=[
                clean(" ".join((a.get("given", ""), a.get("family", ""))))
                for a in item.get("author", [])
            ],
            year=item.get("published", item.get("issued", {})).get("date-parts", [[""]])[0][0],
            journal=clean(item.get("container-title", [""])[0]),
            primary_url="https://doi.org/" + annotation["doi"],
        )
        studies.append(row)
    (out / "bibliography.json").write_text(json.dumps(studies, indent=2, ensure_ascii=False))
    with (out / "bibliography.ris").open("w") as handle:
        for row in studies:
            handle.write(f"TY  - JOUR\nTI  - {row['title']}\n")
            for author in row["authors"]:
                handle.write(f"AU  - {author}\n")
            handle.write(
                f"PY  - {row['year']}\nJO  - {row['journal']}\n"
                f"DO  - {row['doi']}\nUR  - {row['primary_url']}\n"
                f"N1  - {row['screening_status']}; {row['curator_notes']}\nER  - \n\n"
            )
    annotated = {r["doi"] for r in studies}
    leads = {}
    for item in raw_hits:
        title = clean(item.get("title", [""])[0])
        normalized = re.sub(r"[^a-z]", "", title.lower())
        if "dielsalder" in normalized and item["DOI"].lower() not in annotated:
            leads[item["DOI"].lower()] = {
                "doi": item["DOI"].lower(),
                "title": title,
                "record_type": item.get("type", ""),
                "status": "unreviewed_search_lead_not_an_eligible_study",
            }
    (out / "unreviewed-leads.json").write_text(json.dumps(list(leads.values()), indent=2))
    for lead in leads.values():
        title = lead["title"].lower()
        if lead["record_type"] not in ("journal-article", "posted-content") or any(
            word in title
            for word in (
                "cheminform abstract",
                "cover picture",
                "front cover",
                "cover feature",
                "faculty opinions",
                'review for "',
            )
        ):
            lead["title_triage"] = "non_primary_article_or_abstract_index"
        elif re.search(
            r"cataly|diels.?alderase|enzyme|enzymatic|lewis acid|photoredox|"
            r"radical cation|zwitterionic|stepwise|sequential pathway",
            title,
        ):
            lead["title_triage"] = "catalysis_or_stepwise_flag_needs_subset_review"
        elif re.search(
            r"comput|theoret|dft|density.functional|reactivit|substituent|kinetic|"
            r"machine.learn|dynamic|transition.stat|mechanis|distortion",
            title,
        ):
            lead["title_triage"] = "priority_for_full_text_review"
        else:
            lead["title_triage"] = "other_DA_title_candidate"
    (out / "lead-title-triage.json").write_text(json.dumps(list(leads.values()), indent=2))
    summary = json.loads((data / "space/summary.json").read_text())
    ravasco = json.loads((data / "ravasco-audit/summary.json").read_text())
    coverage = {
        "search_cutoff": "2026-10-20",
        "raw_crossref_hits_including_duplicates": len(raw_hits),
        "distinct_crossref_dois": len({r["DOI"].lower() for r in raw_hits}),
        "annotated_citation_records": len(studies),
        "annotated_status_counts": dict(Counter(r["screening_status"] for r in studies)),
        "unreviewed_title_matched_leads": len(leads),
        "lead_title_triage_counts": dict(Counter(r["title_triage"] for r in leads.values())),
        "exhaustive_review_completed": False,
        "limitations": [
            "Crossref searches are capped at the first 100 ranked results per query.",
            "Publisher/author repositories and citation chaining supplement metadata searches.",
            "No licensed Scopus, Web of Science or Reaxys exhaustive export was available.",
            "Some publisher full texts returned HTTP 403; SI was obtained where available.",
            "Unextracted studies are not counted in the molecular union.",
            "Concertedness is source-reported in the main inventory, not independently IRC-verified.",
        ],
    }
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    union = summary["reported_connectivity_union"]
    esc = html.escape
    study_rows = "".join(
        f'<tr><td>{r["year"]}</td><td><a href="{esc(r["primary_url"])}">{esc(r["title"])}</a>'
        f"<small>{esc('; '.join(r['authors']))}<br>{esc(r['journal'])}</small></td>"
        f"<td>{esc(r['family'])}</td><td>{esc(r['screening_status'])}</td>"
        f"<td>{esc(r['reported_space'])}<small>{esc(r['curator_notes'])}</small>"
        + (f'<a href="{esc(r["data_url"])}">Source data / SI</a>' if r["data_url"] else "")
        + "</td></tr>"
        for r in studies
    )
    dataset_rows = "".join(
        f"<tr><td>{esc(name)}</td><td>{row['source_records']:,}</td>"
        f"<td>{row['extracted_records']:,}</td><td>{row['ene_source_identities']:,}</td>"
        f"<td>{row['diene_source_identities']:,}</td><td>{row['observed_pairs']:,}</td>"
        f"<td>{esc(', '.join(row['evidence']))}</td></tr>"
        for name, row in summary.items()
        if "source_records" in row
    )
    # Report links point to original evidence, without copying full source archives.
    import os

    relative_data = os.path.relpath(data, out)
    expansion_section = ""
    expansion_path = data / "expansion/summary.json"
    expansion = json.loads(expansion_path.read_text()) if expansion_path.exists() else None
    if expansion:
        bath = expansion["bath_2023"]
        amadar = expansion["amadar_2022"]
        polymer = expansion["macromol_2025"]
        expansion_section = f"""
<h2 id="expansion">Additional high-throughput archives recovered</h2>
<p>The previous molecular union represented two extracted computational source families, not the
historical extent of DA structure–reactivity research. This follow-up recovered additional archives
and preserves their unresolved mechanism/identity status. No pending count is added to the cards above.</p>
<div class="scroll"><table><thead><tr><th>Study / archive</th><th>Recovered evidence</th>
<th>What the count means</th></tr></thead><tbody>
<tr><td><a href="https://doi.org/10.1186/s13321-022-00618-3">AMADAR, 2022</a><br>
<a href="https://doi.org/10.3390/molecules27051546">Companion synchronicity study</a></td>
<td>{amadar["source_adduct_rows"]:,} source adduct rows; {amadar["reconstructed_cuts"]:,}
retro-DA cuts; {amadar["ene_connectivities"]:,} ene and {amadar["diene_connectivities"]:,}
diene input connectivities</td><td>Input reconstruction only. The papers report 2,000 inputs and
approximately 1,910 / 1,912 TSs; these two papers are related, not independent pools.
The deposited input file has 2,001 rows and multiple possible cuts, so its reconstruction is not
the published successful TS subset. Possible stepwise paths are explicitly discussed by the authors.
No geometric asynchronicity cutoff is used as an automatic mechanism classifier.</td></tr>
<tr><td><a href="https://doi.org/10.1039/d3dd00085k">Espley / Grayson, 2023</a></td>
<td>{bath["dictionary_rows"]:,} dictionary rows; {bath["ground_state_files_parsed"]:,} parsed
DFT ground-state files; {bath["intermolecular_connectivity_pairs"]:,} paired connectivities
with both minimum structures recovered</td><td>The article reports 1,065 endo and 1,109 exo
concerted records, with overlapping substrates. The 792 intermolecular and 273 intramolecular
endo records are a partition, and the 103 tetrazine records are a transfer-learning subset.
Archive enumeration IDs are not the final filtered training list. The 408 [3+2] target reactions
are outside scope. The 2024 distortion/interaction paper reuses this DA family.</td></tr>
<tr><td><a href="https://doi.org/10.1021/acs.macromol.4c01748">Vermeersch et al., 2025</a></td>
<td>{polymer["printed_energy_rows"]} printed energy rows;
{polymer["source_named_pairs"]} source-named pairs; {polymer["ene_source_labels"]} ene and
{polymer["diene_source_labels"]} diene labels</td><td>The abstract reports 130 reactions.
SI table rows include {polymer["excluded_multistep_rows"]} explicitly split part-1 / part-2 entries,
which are excluded from the concerted pool. Names, conformers, reactive sites and stereoisomers
are not yet structure-deduplicated. The 131-row extraction is preserved rather than forced to 130.</td></tr>
</tbody></table></div>
<p>Earlier SAR papers often varied one scaffold, substituent series or reaction partner at a time.
Their scientific coverage can be broad without a large reusable structure file. Conversely, large
neural-potential datasets can contain many geometries of very few substrate pairs. These counting
units must remain separate.</p>
<ul><li><a href="{relative_data}/expansion/summary.json">Expansion counts and overlap with the accepted space</a>
· <a href="{relative_data}/expansion/provenance.json">Expansion source hashes</a></li>
<li><a href="{relative_data}/expansion/bath-observations-pending.jsonl">Bath source-ID and structure joins</a>
· <a href="{relative_data}/expansion/bath_2023-pending-ene.smi">Bath ene SMILES</a>
· <a href="{relative_data}/expansion/bath_2023-pending-diene.smi">Bath diene SMILES</a></li>
<li><a href="{relative_data}/expansion/amadar-reconstructed-inputs.jsonl">AMADAR reconstructed inputs</a>
· <a href="{relative_data}/expansion/amadar_2022-pending-ene.smi">AMADAR ene SMILES</a>
· <a href="{relative_data}/expansion/amadar_2022-pending-diene.smi">AMADAR diene SMILES</a></li>
<li><a href="{relative_data}/expansion/macromol-source-observations.jsonl">Polymer-building-block energy rows and exclusions</a></li></ul>
"""
    report = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Uncatalyzed concerted Diels–Alder literature space</title>
<style>
:root{{font-family:system-ui,sans-serif;color:#1b293b;background:#f5f7fb}}
body{{max-width:1400px;margin:auto;padding:36px}}h1{{font-size:32px;max-width:1000px}}
h2{{margin-top:38px}}p,li{{line-height:1.6;max-width:1080px}}a{{color:#185ea6}}
small{{display:block;color:#526078;line-height:1.5;margin:8px 0}}
.cards{{display:flex;gap:16px;flex-wrap:wrap}}.card{{background:white;padding:20px 28px;border-radius:10px}}
.card b{{font-size:32px;display:block}}.notice{{border-left:4px solid #b87d18;padding:12px 18px;background:#fff5de}}
table{{border-collapse:collapse;width:100%;background:white;font-size:13px}}
th,td{{padding:12px;text-align:left;border-bottom:1px solid #dce3ed;vertical-align:top}}
th{{background:#e8eef7;position:sticky;top:0}}.scroll{{overflow:auto}}
input{{padding:12px;width:min(650px,90%);margin:16px 0;font-size:16px}}
code{{overflow-wrap:anywhere}}nav a{{margin-right:20px}}footer{{margin-top:40px;color:#526078}}
@media print{{body{{padding:0}}input,nav{{display:none}}th{{position:static}}}}
</style>
<h1>Uncatalyzed, concerted Diels–Alder reactions: literature and explored substrate space</h1>
<p>Evidence snapshot: 20 October 2026. Intended use: define a project sampling space and identify
which ene/diene combinations have already been explored.</p>
<nav><a href="#scope">Scope</a><a href="#data">Recovered data</a><a href="#chemistry">Chemical coverage</a>
<a href="#audit">Evidence audit</a><a href="#literature">Literature index</a><a href="#files">Files</a></nav>
<div class="cards">
<div class="card"><b>{union["ene_connectivities"]:,}</b>ene connectivities</div>
<div class="card"><b>{union["diene_connectivities"]:,}</b>diene connectivities</div>
<div class="card"><b>{union["role_specific_observed_pairs"]:,}</b>computed role-specific pairs</div>
<div class="card"><b>{len(studies)}</b>annotated citation records</div></div>
<p class="notice">These molecule counts cover the recovered, source-reported concerted computational
snapshots only. They are not the entire literature, independently verified mechanisms, stereoisomer-complete
counts, or the remaining NAS/ZINC stock space. The index includes pending, excluded, correction and review
records; its total is not a count of eligible primary studies.</p>
{expansion_section}
<h2 id="scope">Scope and admission rules</h2>
<ul><li>Include uncatalyzed normal-demand, inverse-demand and hetero-Diels–Alder elementary
[4+2] steps, including intramolecular cases when explicitly identified.</li>
<li>Exclude Lewis-acid, organocatalytic, enzymatic, photoredox and other catalytic DA cases.
Mixed papers require a separately identified uncatalyzed subset.</li>
<li>Exclude stepwise radical, zwitterionic and other intermediate-containing formal DA pathways.
Asynchronous concerted bond formation remains in scope. A two-stage tandem sequence can contain an
eligible concerted DA elementary step; the whole sequence is not labeled a single concerted event.</li>
<li>Unclear catalyst or mechanism evidence remains pending. Reaction topology alone is insufficient.
Computed profiles, measured kinetics, prediction-only candidates and generated proposals are distinct.</li>
<li>Preserve literature-native chemistry. The project element list, ethyl branch cap, no-triple-bond
rule, charge/stereo rules and inherited diene ring exclusions are a separate projection.</li></ul>
<h2 id="data">Recovered datasets and counting units</h2>
<div class="scroll"><table><thead><tr><th>Source snapshot</th><th>Source rows</th><th>Extracted rows</th>
<th>ene identities</th><th>diene identities</th><th>Role-specific pairs</th><th>Evidence tier</th>
</tr></thead><tbody>{dataset_rows}</tbody></table></div>
<p>The main connectivity union contains {union["source_observations"]:,} source observations and
{union["unordered_substrate_pairs"]:,} unordered substrate pairs. Molecular roles can reverse when
both substrates contain diene and ene sites. Thus role-specific pairs and unordered pairs differ.
Repeated pathways, levels of theory and conditions never create new molecular identities.</p>
<p><a href="https://doi.org/10.1039/d5dd00340g">Ferrer et al.</a>: the publication states 23,327 xTB
profiles. The fully downloaded, checksum-verified no-log snapshot
<a href="https://doi.org/10.6084/m9.figshare.29118509.v5">29118509.v5</a> contains 23,328 rows.
The extracted DFT source is <a href="https://doi.org/10.6084/m9.figshare.28768301.v1">28768301.v1</a>.
The publication instead binds logged archives 28930874.v1 and 28936460.v1. Their metadata and archive
prefixes were checked; complete CSV equality was not established. These versions are not silently merged.</p>
<p><a href="https://doi.org/10.1021/acs.joc.5c02349">Mahdian et al.</a>: 1,000 original code pairs are
preserved. Substituent decoding yields 45 ene and 541 diene connectivities, with 993 connectivity pairs.
No E/Z assignments are fabricated from the code strings. The 91,044 enumerated candidate combinations
are not counted as computed observations.</p>
<p><a href="https://doi.org/10.1021/jacs.9b11948">Ravasco and Coelho</a>: SI geometry inventory has
151 ene and 108 diene entries. Tables S20–S31 yield {ravasco["table_rows_across_figures"]} printed rows
across repeated model figures, {ravasco["deduplicated_source_coded_observations"]} distinct source-coded
observations and {ravasco["source_coded_pairs"]} code pairs after deduplication.
These are supplied separately pending mechanism, identity and numerical audit; they do not inflate
the main union.</p>
<h2 id="chemistry">What chemical space has been explored?</h2>
<div class="scroll"><table><thead><tr><th>Study axis</th><th>ene space</th><th>diene space</th>
<th>Implication for sampling</th></tr></thead><tbody>
<tr><td>Electronic and steric substitution</td><td>Substituted ethylenes, acrylates, cyanoalkenes,
maleimides, maleic anhydride</td><td>Substituted acyclic butadienes</td>
<td>Represent donor/acceptor class and substitution position separately. A functional-group list
alone does not describe the explored space.</td></tr>
<tr><td>Ring preorganization and distortion</td><td>Cyclopropenes, cycloalkenes, norbornenes,
trans-cyclooctenes and strained alkynes</td><td>Cyclopentadienes, cyclic dienes, aromatic dienes</td>
<td>Ring size, fusion, strain and reactive-site geometry are major independent axes.</td></tr>
<tr><td>Reversibility and polymer building blocks</td><td>N-substituted maleimides</td>
<td>2/3-substituted furans, halogenated furans and other ring systems</td>
<td>Forward barriers, reaction free energies and reverse barriers must remain separate targets.</td></tr>
<tr><td>Inverse electron demand</td><td>TCO variants, norbornenes, cyclopropenes, styrenes and alkynes</td>
<td>Tetrazines, triazines, diazines and related heterocycles</td>
<td>Charge/protonation, solvent and the initial [4+2] step require explicit records.</td></tr>
<tr><td>Hetero-DA and intramolecular geometry</td><td>Nitroso, carbonyl and thiocarbonyl partners;
tethered ene sites</td><td>Carbon/heteroatom dienes and tethered diene sites</td>
<td>Use reactive atoms and tether identity; do not split one intramolecular molecule into two
independent inventory entries.</td></tr></tbody></table></div>
<p>The ethyl-only terminal carbon branch restriction remains a project simplification.
It is not a literature-supported statement that larger alkyl groups are chemically meaningless:
the Mahdian study explicitly investigates tert-butyl substitution and position-dependent steric effects.
The present inventory does not change any project screening rules.</p>
<h2 id="audit">Evidence audit and unresolved work</h2>
<ul><li>Ravasco SI contains duplicate Tri-25 coordinate labels, a missing Tri-15 label, and
TCH-01/02 versus TCH-1/2 naming differences. Six neutral-charge coordinate-to-graph conversions fail.
No charge or identity is guessed to resolve them.</li>
<li>All extracted Ravasco kinetic cells parse numerically. However, 24 distinct observations differ
by more than 0.03 kcal/mol from an Eyring recalculation using the printed temperature and rate.
The largest differences were visually checked on SI page S24 and occur in the source PDF itself.
Printed values are preserved and flagged, not automatically corrected.</li>
<li>CIMtools has 340 records outside the supported unambiguous 4+2 extraction pattern; these are
quarantined. The 1,526 extracted 4+2 records still require catalyst and mechanism review.
“Unsupported topology” is not synonymous with “nonconcerted.”</li>
<li>The 2026 TCO/tetrazine repository has 105 pairs and repeated solvent/temperature columns.
All condition columns were retained. Its associated primary publication was described as unpublished
in repository metadata; it remains a dataset lead, not a verified published study.</li>
<li>The Espley/Grayson archive, the 72-case kinetics supplements, historical mechanistic SI and
mixed Reaxys-derived datasets still require complete structure-level extraction and eligibility review.
Corrected and reused datasets must not be counted as independent discoveries.</li>
<li>No NAS membership or global ZINC stock overlap was calculated in this literature task.
No Cartesian completion, docking, conformer generation or new quantum calculation was performed.</li></ul>
<h2>Search coverage</h2>
<p>{coverage["raw_crossref_hits_including_duplicates"]} raw Crossref hits from capped searches,
{coverage["distinct_crossref_dois"]} distinct DOI records, {len(studies)} annotated citation records
and {len(leads)} additional title-matched unreviewed leads are retained. Searches cover computation,
substituent effects, machine learning, hetero-DA, intramolecular DA, tetrazines and furan/maleimide
systems; publisher sources, author repositories and citation chains supply additional evidence.
Failed requests and subsequent retries are recorded. This is a reproducible scoping collection,
not a completed exhaustive systematic review. The remaining full-text and structure gaps are explicit.</p>
<h2 id="literature">Searchable literature index</h2>
<p>Status describes the evidence actually checked. “Primary abstract verified” or “metadata verified”
does not imply full-text mechanism validation or inclusion in the molecular union.</p>
<input id="search" placeholder="Search title, author, DOI family, status, or chemical space"
aria-label="Filter literature"><span id="visible"></span>
<div class="scroll"><table id="papers"><thead><tr><th>Year</th><th>Primary source</th><th>Family</th>
<th>Status</th><th>Explored space and extraction notes</th></tr></thead><tbody>{study_rows}</tbody></table></div>
<h2 id="files">Data and provenance</h2><ul>
<li><a href="bibliography.ris">RIS reference library</a> · <a href="bibliography.json">Annotated bibliography</a>
· <a href="coverage.json">Coverage and limitations</a> · <a href="unreviewed-leads.json">Unreviewed leads</a></li>
<li><a href="lead-title-triage.json">Title-based triage of remaining leads</a>
(a prioritization aid, not an eligibility decision)</li>
<li><a href="{relative_data}/space/reported-connectivity-ene.smi">Main ene connectivity SMILES</a> ·
<a href="{relative_data}/space/reported-connectivity-diene.smi">Main diene connectivity SMILES</a> ·
<a href="{relative_data}/space/reported-connectivity-pairs.jsonl">Observed connectivity pairs</a></li>
<li><a href="{relative_data}/space/observations.jsonl">Source-bound observations</a> ·
<a href="{relative_data}/space/molecules.jsonl">Molecules with identity resolution and evidence tier</a> ·
<a href="{relative_data}/space/provenance.json">Source hashes and extraction binding</a></li>
<li><a href="{relative_data}/ravasco-audit/source-coded-observations.json">Ravasco source-coded kinetics</a> ·
<a href="{relative_data}/ravasco-audit/geometries-provisional.json">Provisional geometry inventory</a></li></ul>
<footer>English project artifact. Source data remain unchanged. Counts are derived from the files
linked above; all inclusion tiers remain explicit.</footer>
<script>
const input=document.getElementById('search'), rows=[...document.querySelectorAll('#papers tbody tr')];
function filter(){{let n=0;for(const r of rows){{const match=r.textContent.toLowerCase().includes(input.value.toLowerCase());
r.hidden=!match;if(match)n++;}}document.getElementById('visible').textContent=n+' records';}}
input.addEventListener('input',filter);filter();
</script></html>"""
    (out / "report.html").write_text(report)
    manifest = {
        "data_directory": str(data.resolve()),
        "report_sha256": hashlib.sha256(report.encode()).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "coverage": coverage,
        "dataset_summary": summary,
        "ravasco_summary": ravasco,
        "expansion_summary": expansion,
    }
    (out / "report-manifest.json").write_text(json.dumps(manifest, indent=2))
    return coverage


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.data, args.out), indent=2))
