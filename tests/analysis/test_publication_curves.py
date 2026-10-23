import pytest

from analysis.sampling.publication_curves import SPACES, cohort_comparison, full_pool_reference


def endpoints() -> list[dict]:
    return [dict(space=space, variant='latin-hypercube', seed=seed,
                 sampled_pairs=1600, mae=float(seed+1), evaluation_file=f'{space}/{seed}')
            for space in SPACES for seed in range(5)]


def test_reference_uses_only_complete_pool_and_sample_sd() -> None:
    points = endpoints()
    points.append({**points[0], 'sampled_pairs': 1560, 'mae': 100.})
    result = full_pool_reference(points, 'latin-hypercube', 1600)
    assert result[0]['mean'] == 3.
    assert result[0]['sd'] == pytest.approx(2.5**.5)


def test_partial_pool_or_duplicate_seed_cannot_supply_full_pool_reference() -> None:
    points = endpoints()
    points[0]['sampled_pairs'] = 1560
    with pytest.raises(ValueError, match='five complete-pool'):
        full_pool_reference(points, 'latin-hypercube', 1600)
    points = endpoints()
    points[0]['seed'] = 1
    with pytest.raises(ValueError, match='five complete-pool'):
        full_pool_reference(points, 'latin-hypercube', 1600)


@pytest.mark.parametrize('cohort', ['english', 'chinese'])
def test_comparison_preserves_common_baselines_and_selects_one_intelligent_cohort(cohort: str) -> None:
    points = [{'cohort': c, 'variant': v, 'seed': 0, 'round_index': 0, 'mae': 1.0, 'cost': 10.0}
              for c in ['english', 'chinese'] for v in ['latin-hypercube', 'intelligent']]
    selected = cohort_comparison(points, cohort)
    assert {(p['cohort'], p['variant']) for p in selected} == {('chinese', 'latin-hypercube'), (cohort, 'intelligent')}
    assert all(p['mae'] == 1.0 and p['cost'] == 10.0 for p in selected)
