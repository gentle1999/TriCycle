"""Regression acquisitions for the Neves, Minot and Souza model combinations."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from tricycle_core.errors import InvalidRequestError

from .literature import LiteratureSamplingStrategy, _number, _options, _vector
from .models import Candidate


def gaussian_mixture_information(
    means: Sequence[float], residual_scale: float, *, quadrature_order: int = 64,
) -> float:
    """I(y; ensemble member) for an equal-weight, common-variance Gaussian mixture.

    Gauss-Hermite integrates each member's expectation using stable log-sum-exp.
    The ensemble is an empirical approximation, not a Bayesian XGB posterior.
    """
    import numpy as np
    from numpy.polynomial.hermite import hermgauss

    values = np.asarray(_vector(means, "member means"), dtype=float)
    scale = _number(residual_scale, "residual_scale")
    if scale <= 0 or len(values) < 2:
        raise InvalidRequestError("BALD requires positive residual_scale and >= 2 members")
    if type(quadrature_order) is not int or not 16 <= quadrature_order <= 256:
        raise InvalidRequestError("quadrature_order must be an integer in [16, 256]")
    # Translation/scale invariance improves numerical stability for large barriers.
    values = (values - values.mean()) / scale
    if not np.isfinite(values).all():
        raise InvalidRequestError("Invalid standardized ensemble predictions")
    nodes, weights = hermgauss(quadrature_order)
    offsets = np.sqrt(2) * nodes
    contributions = []
    for center in values:
        points = center + offsets
        with np.errstate(over="ignore"):
            log_components = -.5 * (points[:, None] - values[None, :]) ** 2
        log_mixture = np.logaddexp.reduce(log_components, axis=1) - math.log(len(values))
        contributions.append(float(weights @ (-.5 * offsets ** 2 - log_mixture) / np.sqrt(np.pi)))
    value = math.fsum(contributions) / len(contributions)
    if not math.isfinite(value) or value < -1e-8 or value > math.log(len(values)) + 1e-8:
        raise InvalidRequestError("Mixture information outside theoretical bounds")
    return max(0.0, min(math.log(len(values)), value))


class MinotRegressionBALD(LiteratureSamplingStrategy):
    name = "minot-regression-bald"

    def prepare(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        options = _options(metadata, {"residual_scale", "quadrature_order"})
        scale = _number(options.get("residual_scale"), "residual_scale")
        order = options.get("quadrature_order", 64)
        if scale <= 0 or type(order) is not int or not 16 <= order <= 256:
            raise InvalidRequestError("Invalid BALD scale or quadrature order")
        counts = set()
        for candidate in candidates:
            routes = candidate.payload.get("route_member_predictions")
            if not isinstance(routes, (list, tuple)) or not routes:
                raise InvalidRequestError("BALD requires route_member_predictions")
            for route in routes:
                counts.add(len(_vector(route, "route member predictions")))
        if candidates and (len(counts) != 1 or min(counts) < 2):
            raise InvalidRequestError("BALD member count must be consistent and >= 2")
        return {
            "residual_scale": scale, "quadrature_order": order,
            "score": "mean of per-route Gaussian-mixture mutual information (nats)",
            "batch": "fixed top-k; no KB or diversity reranking",
        }

    def select_detailed(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        config = self.prepare(candidates, budget, seed, metadata)
        entries: list[dict[str, Any]] = [{
            "candidate_id": c.candidate_id,
            "score": math.fsum(
                gaussian_mixture_information(
                    route, config["residual_scale"], quadrature_order=config["quadrature_order"],
                ) for route in c.payload["route_member_predictions"]
            ) / len(c.payload["route_member_predictions"]),
        } for c in candidates] if budget else []
        scores = {row["candidate_id"]: row["score"] for row in entries}
        ordered = sorted(candidates, key=lambda c: (-scores[c.candidate_id], c.candidate_id)) if budget else []
        return tuple(ordered[:budget]), {"parameters": config, "candidate_scores": entries}


def _bits(value: Any) -> int:
    if type(value) is not int or value < 0 or value.bit_length() > 4096:
        raise InvalidRequestError("Structural fingerprints must be nonnegative 4096-bit integers")
    return value


def _distance(bits: int, references: Sequence[int]) -> float:
    def similarity(other: Any) -> Any:
        union = (bits | other).bit_count()
        return (bits & other).bit_count() / union if union else 1.0

    return 1 - max((similarity(other) for other in references), default=0.0)


class NevesRegressionRBMAL(LiteratureSamplingStrategy):
    name = "neves-regression-rbmal"

    def prepare(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        options = _options(metadata, {
            "labeled_pair_count", "ene_references", "diene_references", "pairs_per_ene",
        })
        count = options.get("labeled_pair_count")
        width = options.get("pairs_per_ene", 4)
        if type(count) is not int or count < 1 or type(width) is not int or width < 1:
            raise InvalidRequestError("RBMAL requires labeled_pair_count >= 1 and pairs_per_ene >= 1")
        references = {}
        for name in ("ene_references", "diene_references"):
            raw = options.get(name)
            if not isinstance(raw, (list, tuple)) or not raw:
                raise InvalidRequestError(f"RBMAL requires {name}")
            references[name] = [_bits(v) for v in raw]
        identities: dict[tuple[str, str], int] = {}
        for candidate in candidates:
            for role in ("ene", "diene"):
                key = candidate.payload.get(f"{role}_id")
                if not isinstance(key, str) or not key:
                    raise InvalidRequestError(f"Missing {role}_id")
                bits = _bits(candidate.payload.get(f"{role}_bits"))
                if (role, key) in identities and identities[role, key] != bits:
                    raise InvalidRequestError("Inconsistent structural fingerprint for substrate")
                identities[role, key] = bits
            values = _vector(candidate.payload.get("route_std"), "route_std")
            if min(values) < 0:
                raise InvalidRequestError("Negative route uncertainty")
        return {
            **references, "pairs_per_ene": width,
            "alpha": len(candidates) / (len(candidates) + count),
            "uncertainty": "fixed-pool midrank percentile of mean route MC-dropout std",
            "hierarchy": "ene then diene; no reaction-condition level in DA",
            "similarity": "maximum Tanimoto to labeled and batch-selected substrates",
        }

    def select_detailed(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        config = self.prepare(candidates, budget, seed, metadata)
        if not budget:
            return (), {"parameters": config, "steps": []}
        uncertainty = {
            c.candidate_id: math.fsum(c.payload["route_std"]) / len(c.payload["route_std"])
            for c in candidates
        }
        values = sorted(uncertainty.values())
        # Tied values receive the same percentile; all equal => 0.5.
        import bisect

        percentile = {
            key: (bisect.bisect_left(values, value) + bisect.bisect_right(values, value))
            / (2 * len(values)) for key, value in uncertainty.items()
        }
        remaining = {c.candidate_id: c for c in candidates}
        ene_refs, diene_refs = list(config["ene_references"]), list(config["diene_references"])
        selected: list[Candidate] = []
        steps: list[dict[str, Any]] = []
        alpha = config["alpha"]
        while remaining and len(selected) < budget:
            groups: dict[str, list[Candidate]] = defaultdict(list)
            for candidate in remaining.values():
                groups[candidate.payload["ene_id"]].append(candidate)
            group_scores = {
                key: alpha * _distance(items[0].payload["ene_bits"], ene_refs)
                + (1 - alpha) * math.fsum(percentile[c.candidate_id] for c in items) / len(items)
                for key, items in groups.items()
            }
            ene = min(groups, key=lambda key: (-group_scores[key], key))
            local = list(groups[ene])
            for _ in range(min(config["pairs_per_ene"], len(local), budget - len(selected))):
                scores = {
                    c.candidate_id: alpha * _distance(c.payload["diene_bits"], diene_refs)
                    + (1 - alpha) * percentile[c.candidate_id] for c in local
                }
                winner = min(local, key=lambda c: (-scores[c.candidate_id], c.candidate_id))
                local.remove(winner)
                selected.append(remaining.pop(winner.candidate_id))
                diene_refs.append(winner.payload["diene_bits"])
                steps.append({
                    "candidate_id": winner.candidate_id, "ene_id": ene,
                    "ene_scores": group_scores, "pair_scores": scores,
                })
            ene_refs.append(groups[ene][0].payload["ene_bits"])
        return tuple(selected), {"parameters": config, "steps": steps}


class GroupedRegressionSession(Protocol):
    def predict(self, candidates: Sequence[Candidate]) -> Mapping[str, Mapping[str, Sequence[float]]]: ...

    def believe(self, candidates: Sequence[Candidate],
                predictions: Mapping[str, Mapping[str, Sequence[float]]]) -> None: ...


class GroupedRegressionFactory(Protocol):
    def validate(self, candidates: Sequence[Candidate]) -> None: ...

    def create(self) -> GroupedRegressionSession: ...


class SouzaRegressionKB(LiteratureSamplingStrategy):
    name = "souza-regression-kb"
    score_description = "mean of all native-route tree standard deviations in a block"
    refit_description = "500-tree RF, random_state=42; predicted route labels, batch-local only"

    def __init__(self, factory: GroupedRegressionFactory | None = None) -> None:
        self.factory = factory

    def prepare(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        _options(metadata, set())
        if budget and self.factory is None:
            raise InvalidRequestError("Grouped KB requires a SAR regression refit factory")
        for candidate in candidates:
            if not isinstance(candidate.payload.get("diene_id"), str) or not candidate.payload["diene_id"]:
                raise InvalidRequestError("Grouped KB requires diene_id block identities")
        if budget and self.factory is not None:
            self.factory.validate(candidates)
        return {
            "group": "diene_id across the supplied ene panel",
            "score": self.score_description,
            "budget_unit": "pairs", "overflow": "stop before highest-ranked unaffordable whole block",
            "refit": self.refit_description,
        }

    def select_detailed(self, candidates: Sequence[Candidate], budget: int, seed: int | None, metadata: Mapping[str, Any]) -> Any:
        config = self.prepare(candidates, budget, seed, metadata)
        if not budget:
            return (), {"parameters": config, "steps": []}
        assert self.factory is not None
        session = self.factory.create()
        remaining = {c.candidate_id: c for c in candidates}
        selected: list[Candidate] = []
        steps: list[dict[str, Any]] = []
        stopped = None
        while remaining and len(selected) < budget:
            predictions = session.predict(list(remaining.values()))
            if set(predictions) != set(remaining):
                raise InvalidRequestError("Regression prediction coverage differs from remaining pool")
            groups: dict[str, list[Candidate]] = defaultdict(list)
            deviations: dict[str, list[float]] = defaultdict(list)
            for c in remaining.values():
                group = c.payload["diene_id"]
                means = _vector(predictions[c.candidate_id]["means"], "regression means")
                std = _vector(predictions[c.candidate_id]["std"], "regression std")
                if len(means) != len(std) or min(std) < 0:
                    raise InvalidRequestError("Invalid regression route predictions")
                groups[group].append(c)
                deviations[group].extend(std)
            scores = {key: math.fsum(v) / len(v) for key, v in deviations.items()}
            winner = min(groups, key=lambda key: (-scores[key], key))
            block = sorted(groups[winner], key=lambda c: c.candidate_id)
            if len(selected) + len(block) > budget:
                stopped = winner
                break
            for c in block:
                selected.append(remaining.pop(c.candidate_id))
            steps.append({
                "group_id": winner, "group_scores": scores,
                "selected_ids": [c.candidate_id for c in block],
                "pseudo_labels": {c.candidate_id: list(predictions[c.candidate_id]["means"]) for c in block},
            })
            if remaining and len(selected) < budget:
                session.believe(block, predictions)
        return tuple(selected), {
            "parameters": config, "steps": steps, "stopped_before_block": stopped,
            "unused_pair_budget": budget - len(selected),
        }


class ChempropRegressionBALD(MinotRegressionBALD):
    """The same continuous information rule with a native CGR ensemble."""

    name = "chemprop-cgr-bald"


class ChempropRegressionKB(SouzaRegressionKB):
    """The same grouped believer loop with actual CGR ensemble refits."""

    name = "chemprop-cgr-kb"
    score_description = "mean of all native-route ensemble standard deviations in a block"
    refit_description = "Chemprop CGR ensemble from initialization; predicted route labels, batch-local only"
