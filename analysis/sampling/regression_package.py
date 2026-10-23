"""Assemble a compact, portable configuration/results/figure delivery package."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from tricycle_sampling import regression_results

from . import regression_figure


def finalize(output: Path, figure: Path) -> dict:
    """Attach the canonical standalone renderer to exported scientific observations."""
    inventory = regression_results.read(figure/'manifest.json')
    for name, digest in inventory.items():
        if Path(name).name != name or regression_results.sha(figure/name) != digest:
            raise ValueError('Source figure report differs from its manifest')
    report = regression_results.read(figure/'report.json')
    for name in ('checkpoints.csv', 'curve-data.csv', 'endpoints.csv'):
        shutil.copyfile(figure/name, output/'data'/name)
    variants = [r['variant'] for r in regression_results.rows(figure/'endpoints.csv')]
    config = {'variants': variants, 'strategy_sources': report['strategy_sources'],
              'labels': {v: regression_figure.LABELS[v][0] for v in variants if v != 'intelligent'},
              'figure_contract': report['figure_specification'],
              'appearance_source': 'plot.py:draw',
              'aggregation': 'Cost rounded to 1e-6 core-hours for alignment only; latest affordable '
                             'checkpoint within common five-seed support; arithmetic mean and sample SD.'}
    regression_results.write_json(output/'figure-config.json', config)
    shutil.copyfile(Path(regression_figure.__file__), output/'plot.py')
    shutil.copyfile(Path(regression_results.__file__), output/'verify_results.py')
    (output/'figures').mkdir()
    for ext in ('png', 'svg', 'pdf', 'tiff'):
        shutil.copyfile(figure/f'gt-error-vs-sampling-cost.{ext}', output/'figures'/f'gt-error-vs-sampling-cost.{ext}')
    for name in ('caption.txt', 'alt-text.txt'):
        shutil.copyfile(figure/name, output/name)
    regression_results.write_json(output/'provenance/figure-report.json', report)
    (output/'pyproject.toml').write_text('''[project]
name = "sampling-figure-results"
version = "1.0.0"
requires-python = ">=3.11,<3.15"
dependencies = ["numpy==2.4.6", "matplotlib==3.11.2"]

[tool.uv]
package = false
''')
    (output/'requirements.txt').write_text('numpy==2.4.6\nmatplotlib==3.11.2\n')
    (output/'README.md').write_text('''# GT error versus sampling cost: portable experiment results

This package contains the five plotted method/space combinations, five sampling
seeds each, 40 checkpoints each, and the complete observations needed to recompute
GT errors, sampling costs, seed statistics and the figure. All files needed for
verification and plotting are local. No Bohr access, TriCycle checkout, model
weights or training environment is needed.

## Reproduce

Use Python 3.11–3.14. With uv:

```sh
uv sync --locked
uv run --locked python verify_results.py --result-dir .
uv run --locked python plot.py --package . --out-dir ../redrawn-sampling-figure
```

Alternatively install `requirements.txt` in a separate virtual environment, then
run the same Python commands. Choose a new output directory. The plotter recomputes
the seed means/SDs from checkpoint observations and compares them against the frozen
curve table before rendering PNG, SVG, PDF and TIFF. Raster exports are 600 dpi;
vector text is editable. Arial was used for the reference. If Arial is unavailable,
Matplotlib falls back to Helvetica/DejaVu Sans; geometry may change, numbers do not.
Fonts are not redistributed.

## Contents

- `experiment.json`: scope, counts, target/cost conventions and omissions.
- `config/<method>.json`: recorded scientific settings for four baseline models;
  `config/intelligent.json`: original intelligent experiment configuration;
  `config/rxnresid.yaml`: hash-verified architecture/training defaults.
- `config/round-model-records.jsonl.gz`: actual per-round baseline model records,
  including selected XGBoost hyperparameters, calibration and CV identities.
  Repeated path IDs are losslessly dictionary-encoded as zero-based row indices
  into `inputs/zero-shot-oracle.csv.gz`; decoded records are hash-checked.
- `config/intelligent-decision-records.jsonl.gz`: original recorded decisions,
  filtered to these five DPA trajectories; original text is retained.
- `data/evaluation.csv`: the shared 3,252 GT identities and original labels.
- `data/predictions.npz`: losslessly compressed float64 predictions; rows follow
  `data/observations.csv`, columns follow `data/evaluation.csv`. Original GT and
  intelligent worker target representations are stored separately.
- `data/acquisitions.jsonl.gz`: newly acquired pairs at each evaluated checkpoint,
  including the initialization at round zero. Pair IDs use `ene_id+diene_id`.
- `data/pair-costs.csv`, `data/cpu-accounting.csv`: per-pair known CPU costs and
  missing-timing counts; initialization, failures and retries are included.
- `data/observations.csv`: metrics and counts recomputed by the verifier;
  `data/checkpoints.csv`: plotted checkpoint subset/column contract;
  `data/curve-data.csv`: mean/SD at each displayed cost;
  `data/endpoints.csv`: endpoint summaries, not matched-budget comparisons.
- `inputs/`: compressed candidate, native training-label and prior-structure data.
- `provenance/`: original baseline run manifests, source bindings and verification
  evidence. Historical absolute paths are provenance only and are never followed
  by the verification or plotting commands.
- `figure-config.json`, `plot.py`: figure identities, citations, aggregation and the
  canonical standalone renderer. `figures/` contains the accepted reference figure.
- `manifest.json`: SHA256 inventory. `VALIDATION.json` records delivery checks.

## Scientific protocol and limitations

Baselines use the RitS zero-shot label space; RxnResid/intelligent sampling uses
DPA-finetuned RitS and the recorded English agent policy. Seeds 0–4 vary sampling;
model seed 42 is fixed. The evaluation GT is never a training label source, but the
fixed evaluation space includes increasing structural training overlap. This is
an observed model/space/policy comparison, not an acquisition-only causal estimate.
The Chemprop combinations adapt BALD/KB; cited papers did not report those models.

The plot uses a logarithmic MAE axis and linear known-CPU-cost axis. Arithmetic
means and sample SD (ddof=1) are calculated before log display, using each seed's
latest affordable checkpoint only within common five-seed coverage. No smoothing,
interpolation, best-so-far transformation or extrapolation is applied. The gray
reference is GT MAE = 1 kcal/mol. All method traces are solid.

Intelligent metrics preserve the recorded float32-rounded GT targets; baseline
metrics use original GT values. Their maximum effect on MAE is below 1e-7 kcal/mol.
DPA accounting has 67 unavailable file timings: sums include known contributions
only. SAR training and agent overhead are excluded. Original decisions are retained;
revised cost accounting does not imply identical decisions if the experiment were
rerun with different cost feedback.

This is a complete observation-recomputation and plotting package, not a complete
training-runtime distribution. Model weights, installed environments, raw logs and
full rejected-candidate score arrays are omitted. Configurations and immutable
source/asset hashes document the executed experiments; they do not claim bitwise
GPU retraining or regeneration of stochastic agent decisions.
''')
    validation = regression_results.verify(output, check_inventory=False)
    regression_results.write_json(output/'VALIDATION.json', {'scientific_verification': validation,
                                  'isolated_redraw': 'pending'})
    update_inventory(output)
    return validation


def update_inventory(output: Path) -> None:
    regression_results.write_json(output/'manifest.json', {
        'schema': 'tricycle.portable-figure/v1',
        'files': {p.relative_to(output).as_posix(): regression_results.sha(p)
                  for p in sorted(output.rglob('*')) if p.is_file() and p.name != 'manifest.json'},
    })


def build(baselines: Path, sampling: Path, figure: Path, output: Path, *, substrates_csv: Path) -> dict:
    regression_results.export(regression_results.read(baselines/'sources.json'), sampling, output,
                              substrates_csv=substrates_csv)
    return finalize(output, figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-report', type=Path, required=True)
    parser.add_argument('--sampling-package', type=Path, required=True)
    parser.add_argument('--figure-report', type=Path, required=True)
    parser.add_argument('--substrates-csv', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.baseline_report, args.sampling_package, args.figure_report, args.out_dir,
                           substrates_csv=args.substrates_csv), indent=2))


if __name__ == '__main__':
    main()
