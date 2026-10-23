"""Pair-level cost mixtures and a calibrated, explicitly approximate MAE lookahead.

The lookahead is a decision surrogate, never a substitute for a SAR model refit.
No oracle costs, unsampled labels, final-test labels enter.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from statistics import NormalDist, mean
from typing import Any

from .contracts import Cost, Observation, Pair, Policy, Quote, Snapshot, record_hash

NORMAL = NormalDist()


def similarity(a: tuple[float, ...], b: tuple[float, ...], scale: float) -> float:
    return math.exp(-sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) / (2 * scale**2))


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


@dataclass(frozen=True)
class CostEstimate:
    quote: Quote
    success_probability: float
    label_fraction: float
    novelty: float
    effective_pairs: float
    success_log: tuple[tuple[float, float], ...]
    failure_log: tuple[tuple[float, float], ...]


def cost_estimate(pair: Pair, history: tuple[Observation, ...], policy: Policy) -> CostEstimate:
    """Local, shrinkage lognormal mixtures with pair-level failure/retry totals.

    Reported numeric costs are trusted regardless of timing-completeness flags.
    No imputation, censoring uplift or exclusion is triggered by such flags.
    """

    def structural_weight(other: Pair) -> float:
        workload_distance = math.log1p(pair.path_count) - math.log1p(other.path_count)
        return similarity(pair.features, other.features, policy.length_scale) * math.exp(
            -(workload_distance**2) / (2 * policy.length_scale**2)
        )

    weights = [
        structural_weight(o.pair) * (1 if pair.region == o.pair.region else 0.25) for o in history
    ]
    complete = list(zip(weights, history, strict=True))
    n = sum(w for w, _ in complete)
    success = sum(w for w, o in complete if o.valid_paths > 0)
    p = (policy.shrinkage_pairs * policy.prior_success_probability + success) / (
        policy.shrinkage_pairs + n
    )
    fraction = (
        policy.shrinkage_pairs
        + sum(
            w * min(1.0, o.valid_paths / o.pair.path_count)
            for w, o in complete
            if o.valid_paths > 0
        )
    ) / (policy.shrinkage_pairs + success)
    nearest = max(
        (structural_weight(o.pair) for o in history if o.pair.region == pair.region),
        default=0,
    )
    novelty = 1 - nearest

    def conditional(valid: bool) -> tuple[tuple[float, float], ...]:
        prior = policy.prior_success_cost if valid else policy.prior_failure_cost
        fitted = []
        for index, prior_mean in enumerate(prior.values()):
            rows = [
                (w, o.cost.values()[index]) for w, o in complete if (o.valid_paths > 0) == valid
            ]
            positive = [(w, c) for w, c in rows if c > 0]
            if prior_mean == 0 and not positive:
                fitted.append((0.0, 0.0))
                continue
            base = max(prior_mean, min((c for _, c in positive), default=1e-12), 1e-12)
            prior_mu = math.log(base) - policy.prior_log_cost_sd**2 / 2
            mass = policy.shrinkage_pairs + sum(w for w, _ in rows)
            mu = (
                policy.shrinkage_pairs * prior_mu
                + sum(w * math.log(max(c, 1e-12)) for w, c in rows)
            ) / mass
            variance = (
                policy.shrinkage_pairs * policy.prior_log_cost_sd**2
                + sum(w * (math.log(max(c, 1e-12)) - mu) ** 2 for w, c in rows)
            ) / mass
            # An unfamiliar structure increases predictive dispersion, not a fixed cost multiplier.
            sd = math.sqrt(variance + novelty * policy.prior_log_cost_sd**2)
            fitted.append((mu, min(sd, 8.0)))
        return tuple(fitted)

    yes, no = conditional(True), conditional(False)

    def moments(params: tuple[tuple[float, float], ...], upper: bool) -> list[float]:
        return [
            0.0
            if sd == 0
            else math.exp(
                min(700, mu + (NORMAL.inv_cdf(policy.cost_quantile) * sd if upper else sd * sd / 2))
            )
            for mu, sd in params
        ]

    means = [
        p * a + (1 - p) * b for a, b in zip(moments(yes, False), moments(no, False), strict=True)
    ]
    # Max conditional quantiles cover the failure tail even at high success probability.
    upper = [
        max(m, a, b) for m, a, b in zip(means, moments(yes, True), moments(no, True), strict=True)
    ]
    return CostEstimate(Quote(Cost(*means), Cost(*upper)), p, fraction, novelty, n, yes, no)


def batch_cost(pairs: list[Pair], estimates: dict[str, CostEstimate], policy: Policy) -> Quote:
    mean_cost = policy.update_cost.mean + policy.decision_cost.mean
    upper_cost = policy.update_cost.upper + policy.decision_cost.upper
    # Union bound on marginal model tails: no independence assumption between pairs/resources.
    q = 1 - (1 - policy.cost_quantile) / max(1, 3 * len(pairs))
    z = NORMAL.inv_cdf(q)
    for pair in pairs:
        e = estimates[pair.pair_id]
        mean_cost += e.quote.mean
        upper = Cost(
            *(
                max(m, *(0 if sd == 0 else math.exp(min(700, mu + z * sd)) for mu, sd in (a, b)))
                for m, a, b in zip(e.quote.mean.values(), e.success_log, e.failure_log, strict=True)
            )
        )
        upper_cost += upper
    return Quote(mean_cost, upper_cost)


@dataclass(frozen=True)
class Gain:
    mean: float
    lower: float
    upper: float


class Lookahead:
    """Correlated pair-outcome simulation and sequential residual correction.

    Monitor path weights are equal. Paths of a selected pair share one outcome
    and residual draw; partial yield scales its influence. Redundant additions
    receive decreasing influence. Epistemic signal transfers; aleatoric signal
    adds simulation risk and never becomes a positive acquisition bonus.
    """

    def __init__(
        self,
        snapshot: Snapshot,
        costs: dict[str, CostEstimate],
        policy: Policy,
        feedback: list[dict[str, Any]],
    ) -> None:
        self.snapshot, self.costs, self.policy = snapshot, costs, policy
        self.recent = feedback[-policy.calibration_window :]
        self.cache: dict[tuple[str, ...], Gain] = {}
        self.influence: dict[str, list[float]] = {}
        self.residual: dict[str, float] = {}
        for pair in snapshot.candidates:
            weights = [
                similarity(pair.features, p.features, policy.length_scale) for p in snapshot.monitor
            ]
            reliability = pair.epistemic_sd**2 / max(
                1e-12, pair.epistemic_sd**2 + pair.aleatoric_sd**2
            )
            self.influence[pair.pair_id] = [policy.learning_rate * w * reliability for w in weights]
            self.residual[pair.pair_id] = sum(
                w * (p.target - p.prediction)
                for w, p in zip(weights, snapshot.monitor, strict=True)
            ) / max(sum(weights), 1e-12)

    def gain(self, pairs: list[Pair], *, review: bool) -> Gain:
        key = tuple(p.pair_id for p in pairs)
        if review and key in self.cache:
            return self.cache[key]
        if not pairs:
            return Gain(0, 0, 0)
        draws = self.policy.simulation_draws if review else 1
        gains = []
        for draw in range(draws):
            corrected = [p.prediction for p in self.snapshot.monitor]
            remaining = [1.0] * len(corrected)
            for pair in pairs:
                estimate = self.costs[pair.pair_id]
                if review:
                    # Common random numbers across batch comparisons, independent of input order.
                    seed = int(
                        record_hash(
                            [self.policy.seed, self.snapshot.model_sha256, pair.pair_id, draw]
                        )[:16],
                        16,
                    )
                    rng = random.Random(seed)
                    if rng.random() > estimate.success_probability:
                        continue
                    residual = self.residual[pair.pair_id] + rng.gauss(
                        0, math.hypot(pair.epistemic_sd, pair.aleatoric_sd)
                    )
                    factor = estimate.label_fraction
                else:
                    residual = self.residual[pair.pair_id]
                    factor = estimate.success_probability * estimate.label_fraction
                for index, strength in enumerate(self.influence[pair.pair_id]):
                    influence = strength * remaining[index] * factor
                    corrected[index] += influence * residual
                    remaining[index] *= 1 - strength * factor
            after = mean(
                abs(p.target - prediction)
                for p, prediction in zip(self.snapshot.monitor, corrected, strict=True)
            )
            gains.append(self.snapshot.mae - after)
        corrections = [
            (r["observed_gain"] - r["predicted_gain"]) / r["batch_size"] for r in self.recent
        ]
        bias = mean(corrections) * len(pairs) if corrections else 0.0
        misspecification = max(
            self.policy.gain_interval_floor,
            mean(abs(c) for c in corrections) * len(pairs)
            if corrections
            else self.policy.gain_interval_floor * len(pairs),
        )
        result = Gain(
            mean(gains) + bias,
            quantile(gains, 1 - self.policy.gain_quantile) + bias - misspecification,
            quantile(gains, self.policy.gain_quantile) + bias + misspecification,
        )
        if review:
            self.cache[key] = result
        return result


def calibration(feedback: list[dict[str, Any]], policy: Policy) -> dict[str, Any]:
    recent = feedback[-policy.calibration_window :]
    if not recent:
        return {"reliable": False, "cold_start": True, "cost_ratio": None, "gain_bias": None}
    actual = sum(r["actual_cost"] for r in recent)
    predicted = sum(r["predicted_cost"] for r in recent)
    ratio = actual / max(predicted, 1e-12)
    bias = mean(abs(r["observed_gain"] - r["predicted_gain"]) for r in recent)
    tail_misses = sum(r["actual_cost"] > r["upper_cost"] for r in recent)
    cold = len(recent) < policy.min_feedback_rounds
    return {
        "reliable": not cold
        and 1 / policy.cost_bias_ratio <= ratio <= policy.cost_bias_ratio
        and bias <= policy.gain_bias_tolerance
        and tail_misses == 0,
        "cold_start": cold,
        "cost_ratio": ratio,
        "gain_bias": bias,
        "tail_misses": tail_misses,
    }


def describe_costs(estimates: dict[str, CostEstimate]) -> dict[str, Any]:
    return {key: asdict(value) for key, value in sorted(estimates.items())}
