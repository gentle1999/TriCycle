"""Draw a source-bound atlas of diene sites rejected by the current ring gate."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
from collections import Counter
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem.Draw import rdMolDraw2D

from .connectivity_coverage import connectivity_key
from .projections import dump, sha256, write_csv

RED = (0.90, 0.25, 0.25)
ORANGE = (1.0, 0.65, 0.12)
BLOCKED = 'constrained_endocyclic_exocyclic_diene'


def source_sites(smiles: str, screener) -> tuple:
    """Use source graph atom indices and the runtime gate without assigning stereo."""
    from tricycle_reactionopt.screening_rules import diene_site_reason

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError('Invalid source SMILES')
    matching = Chem.Mol(molecule)
    Chem.Kekulize(matching)
    paths = matching.GetSubstructMatches(screener.diene)
    if not paths or any(diene_site_reason(matching, path) != BLOCKED for path in paths):
        raise ValueError('Source variant is not exclusively blocked by the local site gate')
    if screener.evaluate_historical_connectivity(smiles).diene_reason != BLOCKED:
        raise ValueError('Source variant no longer has the recorded first failure')
    # Keep the exact query bond orders when preparing the 2D depiction.
    prepared = rdMolDraw2D.PrepareMolForDrawing(matching, kekulize=False)
    return prepared, paths


def draw(molecules: list, sites: list, labels: list[str], path: Path,
         *, columns: int = 4) -> None:
    """Highlight all blocked paths; central single bonds have a separate accent."""
    width, height = 400, 310
    rows = math.ceil(len(molecules) / columns)
    cls = rdMolDraw2D.MolDraw2DSVG if path.suffix == '.svg' else rdMolDraw2D.MolDraw2DCairo
    drawer = cls(width * columns, height * rows, width, height)
    options = drawer.drawOptions()
    options.prepareMolsBeforeDrawing = False
    options.legendFontSize = 21
    options.bondLineWidth = 2
    options.padding = 0.16
    atom_lists, bond_lists, atom_colors, bond_colors = [], [], [], []
    for molecule, paths in zip(molecules, sites, strict=True):
        atoms, bonds, central = set(), set(), set()
        for p in paths:
            atoms.update(p)
            bonds.update(molecule.GetBondBetweenAtoms(a, b).GetIdx()
                         for a, b in zip(p[:-1], p[1:], strict=True))
            central.add(molecule.GetBondBetweenAtoms(p[1], p[2]).GetIdx())
        atom_lists.append(sorted(atoms))
        bond_lists.append(sorted(bonds))
        atom_colors.append({i: RED for i in atoms})
        bond_colors.append({i: ORANGE if i in central else RED for i in bonds})
    drawer.DrawMolecules(molecules, legends=labels, highlightAtoms=atom_lists,
                        highlightBonds=bond_lists, highlightAtomColors=atom_colors,
                        highlightBondColors=bond_colors)
    drawer.FinishDrawing()
    result = drawer.GetDrawingText()
    if isinstance(result, str):
        path.write_text(result)
    else:
        path.write_bytes(result)


def build(source: Path, output: Path) -> None:
    from tricycle_reactionopt import screening_rules

    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Output must be empty')
    with source.open(newline='') as stream:
        inputs = list(csv.DictReader(stream))
    if not inputs:
        raise ValueError('No source molecules')
    keys = [r['connectivity_smiles'] for r in inputs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate connectivity groups')
    screener = screening_rules.SubstrateScreener(screening_rules.ScreeningRules())
    output.mkdir(parents=True, exist_ok=True)
    (output / 'structures').mkdir()
    molecules, paths, labels, records = [], [], [], []
    variant_total = 0
    for number, row in enumerate(inputs, 1):
        identity = f'D{number:03}'
        variants = json.loads(row['source_stereo_smiles'])
        if row['nonstereo_policy_reason'] != BLOCKED or not variants:
            raise ValueError('Unexpected recorded source outcome')
        diagnostics = []
        for smiles in variants:
            if connectivity_key(smiles) != row['connectivity_smiles']:
                raise ValueError('Source graph is not in its recorded connectivity group')
            mol, matches = source_sites(smiles, screener)
            diagnostics.append({'source_smiles': smiles, 'site_atom_indices': matches})
        variant_total += len(variants)
        mol, matches = source_sites(variants[0], screener)
        label = f'{identity} | {len(matches)} blocked site' + ('s' if len(matches) != 1 else '')
        molecules.append(mol)
        paths.append(matches)
        labels.append(label)
        draw([mol], [matches], [label], output / 'structures' / f'{identity}.svg', columns=1)
        records.append({'review_id': identity, 'page': (number - 1) // 12 + 1,
                        'representative_smiles': variants[0],
                        'highlighted_site_count': len(matches),
                        'highlighted_site_atom_indices': json.dumps(matches),
                        'all_source_variant_site_diagnostics': json.dumps(diagnostics),
                        'review_status': 'awaiting_user_review', **row})
    page_count = math.ceil(len(records) / 12)
    for page, start in enumerate(range(0, len(records), 12), 1):
        for extension in ('png', 'svg'):
            draw(molecules[start:start + 12], paths[start:start + 12], labels[start:start + 12],
                 output / f'page-{page:02}.{extension}')
    draw(molecules, paths, labels, output / 'all-structures.png', columns=6)
    write_csv(output / 'molecule-index.csv', records, list(records[0]))
    dump(output / 'molecule-index.json', records)
    report = [
        '# Constrained diene-site review atlas', '',
        f'**{len(records)} connectivity groups**, numbered D001–D{len(records):03}, '
        f'from {variant_total} preserved source stereo representations. '
        'Each panel depicts the first recorded source representation; all its blocked sites '
        'are highlighted. Alternate source annotations remain in the index.', '',
        '**Red:** the matched four-atom diene path and its flanking double bonds. '
        '**Orange:** its ring central single bond. Exactly one flanking double bond is a ring bond. '
        'These are 2D graph drawings, not conformer or reaction-feasibility calculations. '
        'Source stereochemistry is preserved where supplied; no missing stereo is assigned.', '',
        '[Searchable structure gallery](gallery.html) · [Full-size overview](all-structures.png) · '
        '[SMILES, source references, atom paths and review IDs](molecule-index.csv)', '',
        'The selection and screening policy are unchanged. Every source variant was checked '
        'against the current runtime predicate before drawing. Atom indices in the index refer '
        'to the corresponding parsed source SMILES, not the connectivity key. '
        'All review decisions remain pending.', '',
    ]
    for page in range(1, page_count + 1):
        first, last = (page - 1) * 12 + 1, min(page * 12, len(records))
        report.extend([f'## Page {page}: D{first:03}–D{last:03}', '',
                       f'![Blocked diene sites D{first:03}–D{last:03}](page-{page:02}.png)', '',
                       f'[Vector SVG](page-{page:02}.svg)', ''])
    (output / 'diene-site-atlas.md').write_text('\n'.join(report))
    cards = []
    for r in records:
        references = json.loads(r['sources'])
        links = ' · '.join(f'<a href="{html.escape(u, quote=True)}">Source {i}</a>'
                           for i, u in enumerate(references, 1))
        identity = r['review_id']
        cards.append(f'<article id="{identity}"><h2>{identity}</h2>'
                     f'<a href="structures/{identity}.svg"><img src="structures/{identity}.svg" '
                     f'alt="{identity}: all constrained diene sites highlighted"></a>'
                     f'<code>{html.escape(r["representative_smiles"])}</code>'
                     f'<p>{r["highlighted_site_count"]} blocked site(s); '
                     f'{r["source_stereo_variant_count"]} source variant(s)</p>'
                     f'<p>{links}</p><details><summary>Site atom indices</summary>'
                     f'<code>{html.escape(r["highlighted_site_atom_indices"])}</code>'
                     '</details></article>')
    (output / 'gallery.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Diene-site review</title>
<style>body{font:16px system-ui;margin:24px;color:#222}header{max-width:1050px}input{padding:10px;width:320px;max-width:90%}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}article{border:1px solid #ddd;padding:14px;min-width:0}
img{width:100%;max-height:310px}code{overflow-wrap:anywhere;font-size:14px}h2{margin:0}a{color:#275f9e}</style>
<header><h1>Constrained diene-site review</h1><p>Red: diene path. Orange: ring central single bond.
All blocked sites are highlighted. Click a structure for its full vector drawing.
These are topology diagnostics; no screening rule or review decision has changed.</p>
<p><a href="diene-site-atlas.md">Paged atlas</a> · <a href="molecule-index.csv">Source index</a></p>
<p><label>Find ID or SMILES <input id="filter" type="search" placeholder="D031 or C=C1"></label></p></header>
<main>''' + '\n'.join(cards) + '''</main><script>
document.getElementById('filter').addEventListener('input',e=>{
 const q=e.target.value.toLowerCase();document.querySelectorAll('article').forEach(a=>{
 a.style.display=a.textContent.toLowerCase().includes(q)?'':'none';});});
</script></html>''')
    dump(output / 'audit.json', {
        'molecules': len(records), 'source_variants_validated': variant_total,
        'pages': page_count, 'representative_site_counts': dict(Counter(len(p) for p in paths)),
        'all_source_variants_blocked_by_current_local_gate': True,
        'all_source_connectivity_keys_verified': True,
        'rules': screener.rules.to_dict(), 'rules_changed': False,
        'review_decisions_changed': False, 'rdkit_version': rdBase.rdkitVersion,
        'source_bindings': [{'path': str(p.resolve()), 'sha256': sha256(p)}
                            for p in (source, Path(screening_rules.__file__), Path(__file__))],
    })
    dump(output / 'manifest.json', {'files': [
        {'path': str(p.relative_to(output)), 'sha256': sha256(p)}
        for p in sorted(output.rglob('*')) if p.is_file()]})
    print(f'Drew {len(records)} molecules across {page_count} pages; validated {variant_total} source variants.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.out)


if __name__ == '__main__':
    main()
