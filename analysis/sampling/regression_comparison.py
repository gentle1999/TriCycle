"""Compare regression baselines with published DPA-space intelligent sampling."""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from tricycle_core.record_ledger import RecordLedger
from tricycle_sampling.protocols import REGRESSION_COMBINATIONS
from tricycle_sampling.replay.published import verify

from .regression_figure import LABELS, aggregate, draw
from .replay_sampling_panels import read, sha, write_csv


def build(baselines: Path, sampling: Path, output: Path) -> dict:
    # Validate the frozen baseline figure inputs and the portable sampling package.
    inventory = read(baselines / 'manifest.json')
    for name, digest in inventory.items():
        if Path(name).name != name or sha(baselines / name) != digest:
            raise ValueError(f'Baseline report checksum differs: {name}')
    verification = verify(sampling)
    sources = read(baselines / 'sources.json')
    if len({s['evaluation_sha256'] for s in sources}) != 1:
        raise ValueError('Baseline evaluation inputs differ')
    for source in sources:
        result = Path(source['results'])
        if sha(result / 'run.json') != source['run_sha256']:
            raise ValueError('Baseline result manifest differs')
        for name, digest in source['output_sha256'].items():
            if sha(result / name) != digest:
                raise ValueError('Baseline result evidence differs')
    ledger = RecordLedger(Path(sources[0]['results']) / 'records.sqlite')
    truth = list(csv.DictReader(io.StringIO(ledger.read('inputs/evaluation.csv').decode())))
    with (sampling / 'data/evaluation.csv').open() as handle:
        published_truth = list(csv.DictReader(handle))
    for a, b in zip(truth, published_truth, strict=True):
        if any(a[k] != b[k] for k in ('path_id', 'ene_id', 'diene_id', 'rxn_smiles')):
            raise ValueError('GT reaction identities differ')
        if float(a['G_T_activate']) != float(b['G_T_activate']):
            raise ValueError('Original GT targets differ')
    # Verify that the zero-shot baselines use the same revised cost table.
    costs = list(csv.DictReader(io.StringIO(ledger.read('inputs/costs.csv').decode())))
    with (sampling / 'data/accounting-pools/rits-zero-shot-da.csv').open() as handle:
        pool = {(r['ene_id'], r['diene_id']): float(r['materialized_sampling_cost_core_hours'])
                for r in csv.DictReader(handle)}
    if {(r['ene_id'], r['diene_id']) for r in costs} != set(pool):
        raise ValueError('Zero-shot cost pair coverage differs')
    if any(abs(float(r['core_hours']) - pool[r['ene_id'], r['diene_id']]) > 1e-8 for r in costs):
        raise ValueError('Zero-shot cost values differ')
    with (baselines / 'checkpoints.csv').open() as handle:
        points = [{**r, 'space': 'rits-zero-shot-da', 'cohort': 'regression-baseline'}
                  for r in csv.DictReader(handle)]
    with (sampling / 'data/checkpoints.csv').open() as handle:
        intelligent = [r for r in csv.DictReader(handle) if r['cohort'] == 'english'
                       and r['space'] == 'dpa-fined-rits-da' and r['variant'] == 'intelligent']
    points.extend(intelligent)
    variants = [v for v in LABELS if any(p['variant'] == v for p in points)] + ['intelligent']
    if len(variants) != 5:
        raise ValueError('Expected four regression baselines and intelligent sampling')
    curves, endpoints = [], []
    for variant in variants:
        local = [p for p in points if p['variant'] == variant]
        if {int(p['seed']) for p in local} != set(range(5)):
            raise ValueError('Expected seeds 0 through 4')
        series = [sorted([p for p in local if int(p['seed']) == seed],
                         key=lambda r: int(r['round_index'])) for seed in range(5)]
        if any([int(p['round_index']) for p in s] != list(range(40)) for s in series):
            raise ValueError('Expected 40 complete checkpoints per seed')
        # Alignment removes only floating-point cost summation noise, as in the publication.
        aligned = [[{**p, 'cost': round(float(p['cost']), 6)} for p in s] for s in series]
        curves.extend({'variant': variant, 'space': local[0]['space'], **r}
                      for r in aggregate(aligned, 'cost', 'mae'))
        end = [s[-1] for s in series]
        endpoints.append({'variant': variant, 'space': local[0]['space'],
                          'mae_mean': float(np.mean([float(p['mae']) for p in end])),
                          'mae_sd': float(np.std([float(p['mae']) for p in end], ddof=1)),
                          'cost_mean': float(np.mean([float(p['cost']) for p in end])),
                          'sampled_pairs_min': min(int(p['sampled_pairs']) for p in end),
                          'sampled_pairs_max': max(int(p['sampled_pairs']) for p in end)})
    with (sampling / 'accounting/cpu/pair-cpu-times.csv').open() as handle:
        cpu = [r for r in csv.DictReader(handle) if r['pool'] == 'dpa-fined-rits-da']
    if not cpu:
        raise ValueError('Missing DPA CPU coverage evidence')
    output.mkdir(parents=True, exist_ok=False)
    fields = ['space', 'cohort', 'variant', 'seed', 'round_index', 'sampled_pairs', 'cost', 'mae', 'rmse', 'n_gt']
    write_csv(output / 'checkpoints.csv', [{k: p[k] for k in fields} for p in points])
    write_csv(output / 'curve-data.csv', curves)
    write_csv(output / 'endpoints.csv', endpoints)
    protocols = {p.strategy: p for p in REGRESSION_COMBINATIONS}
    papers = {p.doi: p for p in REGRESSION_COMBINATIONS if p.journal != 'Engineering baseline'}
    abbreviations = {'Nature Computational Science': 'Nat. Comput. Sci.',
                     'Journal of the American Chemical Society': 'J. Am. Chem. Soc.'}
    strategy_sources = {}
    for variant in variants:
        if variant == 'intelligent':
            continue
        paper = papers[protocols[variant].doi]
        strategy_sources[variant] = {'authors': paper.authors, 'title': paper.title,
                                     'journal': paper.journal, 'year': paper.year, 'doi': paper.doi,
                                     'legend': f'{abbreviations[paper.journal]} ({paper.year})'}
    config = {'variants': variants, 'strategy_sources': strategy_sources,
              'labels': {v: LABELS[v][0] for v in variants if v != 'intelligent'}}
    (output / 'figure-config.json').write_text(json.dumps(config, indent=2) + '\n')
    draw(curves, output, config)
    caption = (
        'GT MAE versus cumulative sampling CPU cost, displayed on a logarithmic MAE axis. '
        'The gray dashed horizontal reference marks GT MAE = 1 kcal/mol. '
        'Arithmetic means and sample SD are calculated on the original MAE scale. Four regression model/acquisition combinations '
        'use the RitS zero-shot space; intelligent sampling uses the RxnResid SAR model in the DPA-finetuned RitS space with the latest '
        'English policy. All five curves use the same 3,252 GT reaction identities and original labels. '
        'Published intelligent metrics retain the original worker float32-rounded targets, whereas '
        'regression baselines use original GT precision; the source verifier reports the maximum '
        'effect in report.json. Five seeds and 40 checkpoints per seed. Means and sample SD (ddof=1) '
        'use latest affordable checkpoints on the union of observed costs within each method’s common '
        'five-seed coverage. Cost alignment rounds to 1e-6 core-hours, removing only summation noise; '
        'original checkpoint costs are retained in checkpoints.csv. No interpolation, smoothing, '
        'best-so-far substitution, normalization or extrapolation. Methods retain their own cost '
        'domains; endpoint summaries use each seed’s own last checkpoint. Costs are historical '
        'known CPU times, including initialization, failed calculations and retries, each attempted '
        'pair once, excluding SAR training and agent overhead. Missing CPU contributions, if any, '
        'are counted in report.json. Fixed full-space evaluation includes increasing structural '
        'training overlap. Differences combine proxy space, SAR model and acquisition policy; '
        'this is not an acquisition-only controlled comparison. Legend citations identify strategy '
        'source papers: RBMAL from Neves et al., continuous BALD adapted from Minot et al., '
        'and grouped KB adapted from Souza et al. The two Chemprop CGR combinations are '
        'engineering baselines using those acquisition strategies, not models reported in the '
        'cited papers. Full references are retained in report.json.\n')
    (output / 'caption.txt').write_text(caption)
    (output / 'alt-text.txt').write_text(
        'Five step curves compare logarithmic GT MAE against linear cumulative sampling cost. '
        'The green DPA-finetuned intelligent curve reaches a lower endpoint than the four '
        'zero-shot regression combinations and continues to a larger final cost. Shaded bands '
        'show sampling-seed standard deviations.\n')
    audit = {'DATA_STATUS': 'PROVIDED', 'STYLE_STATUS': 'UNVERIFIED', 'REPRODUCIBILITY_STATUS': 'CODED',
             'EXPORT_STATUS': 'READY', 'INTEGRITY_STATUS': 'PASS_WITH_WARNINGS',
             'published_verification': verification, 'shared_gt_original_values': 'exactly equal',
             'zero_shot_cost_table': 'equal within 1e-8 core-hours',
             'dpa_missing_cpu_contributions': sum(int(r['requested_missing_cpu_time_count']) for r in cpu),
             'cohort': 'english', 'checkpoints': len(points), 'endpoints': endpoints,
             'strategy_sources': strategy_sources,
             'aggregation': 'Latest affordable checkpoint, five-seed common support; sample SD.',
             'visual_inspection': 'pending',
             'figure_specification': {'scale': 'logarithmic MAE, linear cost', 'canvas_inches': [10.5, 4.7],
                                      'font': 'Arial', 'raster_dpi': 600,
                                      'y_ticks': [.5, 1, 2, 4, 8], 'y_limits': [.35, 9]},
             'source_paths': {'baselines': str(baselines.resolve()), 'sampling': str(sampling.resolve())},
             'source_sha256': {str(p.resolve()): sha(p) for p in (
                 baselines / 'manifest.json', sampling / 'SHA256SUMS', Path(__file__),
                 Path(__file__).with_name('regression_trajectories.py'), Path(__file__).parents[1] / 'uv.lock')},
             'claim_limit': 'Descriptive cross-space/model/policy comparison, not an acquisition-only effect.'}
    (output / 'report.json').write_text(json.dumps(audit, indent=2) + '\n')
    (output / 'manifest.json').write_text(json.dumps({p.name: sha(p) for p in output.iterdir()}, indent=2) + '\n')
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-report', type=Path, required=True)
    parser.add_argument('--sampling-package', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.baseline_report, args.sampling_package, args.out_dir), indent=2))


if __name__ == '__main__':
    main()
