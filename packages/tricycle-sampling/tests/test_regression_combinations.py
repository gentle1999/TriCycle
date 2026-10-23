"""Behavioral checks for information gain, hierarchy and grouped real-refit KB."""

import math
from typing import Any

import pytest
from tricycle_core import ExecutionContext
from tricycle_core.errors import InvalidRequestError
from tricycle_sampling import Candidate, SamplingPlugin, SamplingRequest
from tricycle_sampling.regression import (
    ChempropRegressionKB,
    MinotRegressionBALD,
    NevesRegressionRBMAL,
    SouzaRegressionKB,
    gaussian_mixture_information,
)


def test_continuous_information_limits_invariance_and_noise() -> None:
    pytest.importorskip("numpy")
    score = gaussian_mixture_information
    assert score([5, 5, 5], 1) == pytest.approx(0, abs=1e-10)
    assert score([-20, 20], 1) == pytest.approx(math.log(2), abs=1e-8)
    assert score([0, 1, 3], 2) == pytest.approx(score([100, 102, 106], 4))
    assert score([-1, 1], .5) > score([-1, 1], 5)
    assert score([-1, 0, 3], 1, quadrature_order=128) == pytest.approx(
        score([-1, 0, 3], 1, quadrature_order=64), abs=1e-7,
    )
    # Equal variance does not imply equal mixture information.
    assert abs(score([-1, -1, 1, 1], .1) - score(
        [-math.sqrt(2), 0, 0, math.sqrt(2)], .1,
    )) > .1


@pytest.mark.parametrize("means,scale", [([1], 1), ([1, float("nan")], 1), ([1, 2], 0)])
def test_information_rejects_invalid_distributions(means: Any, scale: Any) -> None:
    pytest.importorskip("numpy")
    with pytest.raises(InvalidRequestError):
        gaussian_mixture_information(means, scale)


@pytest.mark.parametrize("strategy", ["minot-regression-bald", "chemprop-cgr-bald"])
def test_minot_ranks_information_not_predicted_low_energy(strategy: str) -> None:
    pytest.importorskip("numpy")
    candidates = (
        Candidate("low", {"route_member_predictions": [[1, 1]]}),
        Candidate("uncertain", {"route_member_predictions": [[20, 40]]}),
    )
    request = SamplingRequest(candidates, 1, strategy,
                              metadata={"baseline": {"residual_scale": 1}})
    result = SamplingPlugin().select(request)
    assert result.selected_ids == ("uncertain",)
    assert "Gaussian-mixture" in result.metadata["sampling_details"]["parameters"]["score"]
    reversed_request = SamplingRequest(tuple(reversed(candidates)), 1, request.strategy,
                                       metadata=request.metadata)
    assert SamplingPlugin().select(reversed_request).selected_ids == result.selected_ids


def test_neves_hierarchy_uses_structures_and_keeps_frozen_uncertainty() -> None:
    candidates = tuple(Candidate(key, {
        "ene_id": ene, "diene_id": diene, "ene_bits": bits, "diene_bits": dbits,
        "route_std": [1.0],
    }) for key, ene, diene, bits, dbits in (
        ("a", "known", "d0", 1, 1), ("b", "new", "d0", 2, 1),
        ("c", "new", "d1", 2, 2),
    ))
    strategy = NevesRegressionRBMAL()
    selected, detail = strategy.select_detailed(candidates, 2, 1, {"baseline": {
        "labeled_pair_count": 1, "ene_references": [1], "diene_references": [1],
        "pairs_per_ene": 2,
    }})
    assert [c.candidate_id for c in selected] == ["c", "b"]
    assert detail["parameters"]["alpha"] == .75


class _Factory:
    def __init__(self) -> None:
        self.created = 0
        self.believed: list[str] = []

    def validate(self, candidates: Any) -> Any:
        pass

    def create(self) -> Any:
        self.created += 1
        return self

    def predict(self, candidates: Any) -> Any:
        # Refit changes the second choice; static ranking would choose b.
        scores = {"a": 9, "b": 8, "c": 7} if not self.believed else {"b": 1, "c": 7}
        return {c.candidate_id: {"means": [12], "std": [scores[c.candidate_id]]}
                for c in candidates}

    def believe(self, candidates: Any, predictions: Any) -> Any:
        self.believed.extend(c.candidate_id for c in candidates)


@pytest.mark.parametrize("strategy_class", [SouzaRegressionKB, ChempropRegressionKB])
def test_souza_plan_does_not_create_session_and_selection_refits(strategy_class: Any) -> None:
    factory = _Factory()
    plugin = SamplingPlugin()
    plugin.register_strategy(strategy_class(factory), replace=True)
    candidates = tuple(Candidate(key, {"diene_id": key}) for key in "abc")
    request = SamplingRequest(candidates, 2, strategy_class.name)
    plugin.plan_select(request, ExecutionContext(run_id="test"))
    assert factory.created == 0
    result = plugin.select(request)
    assert result.selected_ids == ("a", "c")
    assert factory.believed == ["a"]


@pytest.mark.parametrize("strategy_class", [SouzaRegressionKB, ChempropRegressionKB])
def test_souza_never_splits_a_block_to_fill_budget(strategy_class: Any) -> None:
    factory = _Factory()
    candidates = (
        Candidate("a", {"diene_id": "block"}),
        Candidate("b", {"diene_id": "block"}),
        Candidate("c", {"diene_id": "other"}),
    )
    selected, details = strategy_class(factory).select_detailed(candidates, 1, 42, {})
    assert selected == ()
    assert details["stopped_before_block"] == "block"
    assert factory.believed == []


def test_missing_rf_adapter_fails_and_minot_does_not_accept_classifier_fields() -> None:
    with pytest.raises(InvalidRequestError, match="factory"):
        SamplingPlugin().select(SamplingRequest(
            (Candidate("a", {"diene_id": "d"}),), 1, "souza-regression-kb",
        ))
    with pytest.raises(InvalidRequestError, match="route_member"):
        MinotRegressionBALD().prepare(
            [Candidate("a", {"posterior_probabilities": [.1, .9]})], 1, 42,
            {"baseline": {"residual_scale": 1}},
        )
