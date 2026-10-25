"""History can be accessed only after an independent selection is frozen."""

import json

import pytest

from analysis.literature.zinc_projection import prepare


def test_projection_rejects_historical_prior_before_reading_history(tmp_path):
    selection = tmp_path / 'selected'
    selection.mkdir()
    (selection / 'selection.json').write_text(json.dumps({
        'status': 'succeeded', 'historical_prior_used': True,
    }))
    with pytest.raises(ValueError, match='history-independent'):
        prepare(selection, tmp_path / 'nonexistent-history', tmp_path / 'out', samples=1)


def test_projection_requires_frozen_selection_before_reading_history(tmp_path):
    selection = tmp_path / 'selected'
    selection.mkdir()
    (selection / 'selection.json').write_text(json.dumps({
        'status': 'succeeded', 'historical_prior_used': False,
        'selection_frozen_before_historical_comparison': False,
    }))
    with pytest.raises(ValueError, match='not frozen'):
        prepare(selection, tmp_path / 'nonexistent-history', tmp_path / 'out', samples=1)
