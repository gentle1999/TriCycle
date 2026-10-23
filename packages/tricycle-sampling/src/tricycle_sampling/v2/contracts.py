"""Strict, revealed-only contracts for the opt-in cost-efficiency controller."""

from __future__ import annotations

import math
from dataclasses import MISSING, asdict, dataclass, fields
from statistics import NormalDist
from typing import Any, TypeVar

from tricycle_core.errors import InvalidRequestError

from tricycle_sampling.protocols import protocol_hash

STRATEGY = "intelligent-v2"
SCHEMA = "tricycle.intelligent-sampling/v2"
T = TypeVar("T")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise InvalidRequestError(message)


def number(value: Any, name: str, minimum: float | None = None) -> float:
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool), f"{name}: number required"
    )
    result = float(value)
    require(math.isfinite(result), f"{name}: finite value required")
    require(minimum is None or result >= minimum, f"{name}: below minimum {minimum}")
    return result


def mapping_fields(cls: type[T], raw: dict[str, Any]) -> None:
    require(isinstance(raw, dict), f"{cls.__name__}: table required")
    declarations = fields(cls)  # type: ignore[arg-type]
    allowed = {f.name for f in declarations}
    require(not set(raw) - allowed, f"{cls.__name__}: unknown fields {set(raw) - allowed}")
    required = {
        f.name for f in declarations if f.default is MISSING and f.default_factory is MISSING
    }
    require(required <= set(raw), f"{cls.__name__}: missing fields {required - set(raw)}")


def strict(cls: type[T], raw: dict[str, Any], **converted: Any) -> T:
    mapping_fields(cls, raw)
    try:
        return cls(**{**raw, **converted})
    except TypeError as exc:
        raise InvalidRequestError(f"{cls.__name__}: {exc}") from exc


def identity(value: str, name: str) -> None:
    require(isinstance(value, str) and bool(value.strip()), f"{name}: nonempty identity required")


def sha(value: str, name: str) -> None:
    require(
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        f"{name}: lowercase SHA256 required",
    )


@dataclass(frozen=True)
class Cost:
    cpu_core_hours: float
    gpu_hours: float
    money: float

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            number(value, key, 0)

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Cost:
        return strict(cls, raw)

    def __add__(self, other: Cost) -> Cost:
        return Cost(*(a + b for a, b in zip(self.values(), other.values(), strict=True)))

    def scale(self, factor: float) -> Cost:
        return Cost(*(v * factor for v in self.values()))

    def values(self) -> tuple[float, float, float]:
        return self.cpu_core_hours, self.gpu_hours, self.money

    def fits(self, limit: Cost) -> bool:
        return all(a <= b + 1e-12 for a, b in zip(self.values(), limit.values(), strict=True))


ZERO = Cost(0, 0, 0)


@dataclass(frozen=True)
class Quote:
    mean: Cost
    upper: Cost

    def __post_init__(self) -> None:
        require(self.mean.fits(self.upper), "Cost upper bound must cover its mean")

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Quote:
        mapping_fields(cls, raw)
        return strict(cls, raw, mean=Cost.read(raw["mean"]), upper=Cost.read(raw["upper"]))


@dataclass(frozen=True)
class Policy:
    target_mae: float
    cost_milestone: Cost
    min_efficiency: float
    objective: str
    prices: Cost
    price_basis: str
    money_unit: str
    label_quality: str
    target_space_sha256: str
    sar_method_sha256: str
    calculation_protocol_sha256: str
    input_cost_ledger_sha256: str
    input_cost_project_id: str
    feature_schema_sha256: str
    update_cost: Quote
    decision_cost: Quote
    prior_success_cost: Cost
    prior_failure_cost: Cost
    prior_success_probability: float
    prior_log_cost_sd: float
    shrinkage_pairs: float
    length_scale: float
    learning_rate: float
    gain_interval_floor: float
    monitor_effect_size: float
    monitor_group_variance: float
    monitor_alpha: float
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 40)
    cost_quantile: float = 0.95
    gain_quantile: float = 0.95
    proposal_pool_size: int = 128
    max_review_batches: int = 8
    simulation_draws: int = 64
    decision_fraction: float = 0.05
    max_decision_seconds: float = 30
    cost_bias_ratio: float = 2
    gain_bias_tolerance: float = 0.2
    calibration_window: int = 5
    min_feedback_rounds: int = 3
    max_unreliable_batch: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        for key in (
            "target_mae",
            "min_efficiency",
            "prior_log_cost_sd",
            "shrinkage_pairs",
            "length_scale",
            "gain_interval_floor",
            "monitor_effect_size",
            "monitor_group_variance",
            "max_decision_seconds",
            "gain_bias_tolerance",
        ):
            require(number(getattr(self, key), key, 0) > 0, f"{key} must be positive")
        for key in (
            "prior_success_probability",
            "cost_quantile",
            "gain_quantile",
            "monitor_alpha",
            "decision_fraction",
            "learning_rate",
        ):
            require(0 < number(getattr(self, key), key) < 1, f"{key} must be in (0, 1)")
        require(
            0.5 < self.cost_quantile < 1 and 0.5 < self.gain_quantile < 1,
            "Quantiles must exceed .5",
        )
        require(
            number(self.cost_bias_ratio, "cost_bias_ratio") > 1, "Cost bias ratio must exceed one"
        )
        for key in (
            "proposal_pool_size",
            "max_review_batches",
            "simulation_draws",
            "calibration_window",
            "min_feedback_rounds",
            "max_unreliable_batch",
        ):
            value = getattr(self, key)
            require(type(value) is int and value > 0, f"{key}: positive integer required")
        require(self.simulation_draws >= 16, "At least 16 joint simulations required")
        require(type(self.seed) is int, "Integer seed required")
        require(
            bool(self.batch_sizes)
            and tuple(sorted(set(self.batch_sizes))) == self.batch_sizes
            and self.batch_sizes[0] == 1
            and all(type(v) is int and v > 0 for v in self.batch_sizes),
            "Batch sizes must be sorted unique positive integers starting at 1",
        )
        require(self.objective in {"cpu_primary", "priced"}, "Choose cpu_primary or priced")
        if self.objective == "priced":
            require(
                all(x > 0 for x in self.prices.values()), "All price conversions must be positive"
            )
            identity(self.price_basis, "price_basis")
        else:
            require(
                self.prices == ZERO and not self.price_basis,
                "CPU objective reports other resources separately",
            )
        require(
            self.prior_success_cost.cpu_core_hours > 0
            and self.prior_failure_cost.cpu_core_hours > 0,
            "Pair CPU cost priors must be positive, including failed tasks",
        )
        require(self.scalar(self.cost_milestone) > 0, "A positive reporting milestone is required")
        require(self.scalar(self.decision_cost.mean) > 0, "Decision cost cannot be free")
        require(
            self.calibration_window >= self.min_feedback_rounds,
            "Calibration window is shorter than minimum feedback",
        )
        for key in (
            "label_quality",
            "money_unit",
            "input_cost_project_id",
        ):
            identity(getattr(self, key), key)
        for key in (
            "target_space_sha256",
            "sar_method_sha256",
            "calculation_protocol_sha256",
            "feature_schema_sha256",
            "input_cost_ledger_sha256",
        ):
            sha(getattr(self, key), key)

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Policy:
        mapping_fields(cls, raw)
        converted: dict[str, Any] = {
            k: Cost.read(raw[k])
            for k in ("cost_milestone", "prices", "prior_success_cost", "prior_failure_cost")
        }
        converted.update({k: Quote.read(raw[k]) for k in ("update_cost", "decision_cost")})
        if "batch_sizes" in raw:
            converted["batch_sizes"] = tuple(raw["batch_sizes"])
        return strict(cls, raw, **converted)

    def scalar(self, cost: Cost) -> float:
        return (
            cost.cpu_core_hours
            if self.objective == "cpu_primary"
            else sum(v * p for v, p in zip(cost.values(), self.prices.values(), strict=True))
        )

    @property
    def monitor_min_groups(self) -> int:
        z = NormalDist().inv_cdf(1 - self.monitor_alpha / 2)
        return max(2, math.ceil(z * z * self.monitor_group_variance / self.monitor_effect_size**2))


@dataclass(frozen=True)
class Pair:
    pair_id: str
    features: tuple[float, ...]
    region: str
    path_count: int
    prediction: float
    epistemic_sd: float
    aleatoric_sd: float

    def __post_init__(self) -> None:
        identity(self.pair_id, "pair_id")
        identity(self.region, "region")
        require(bool(self.features), "Nonempty structural features required")
        for f in self.features:
            require(
                0 <= number(f, "feature") <= 1, "Use the frozen [0,1] structural representation"
            )
        require(
            type(self.path_count) is int and self.path_count > 0, "Positive path count required"
        )
        number(self.prediction, "prediction")
        number(self.epistemic_sd, "epistemic_sd", 0)
        number(self.aleatoric_sd, "aleatoric_sd", 0)

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Pair:
        mapping_fields(cls, raw)
        return strict(cls, raw, features=tuple(raw["features"]))


@dataclass(frozen=True)
class Observation:
    pair: Pair
    cost: Cost
    valid_paths: int
    timing: str = "reported"

    def __post_init__(self) -> None:
        require(
            type(self.valid_paths) is int and self.valid_paths >= 0,
            "Invalid label yield",
        )
        # Completeness annotations are provenance only: the user selected trusted reported costs.
        identity(self.timing, "timing provenance")

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Observation:
        mapping_fields(cls, raw)
        return strict(cls, raw, pair=Pair.read(raw["pair"]), cost=Cost.read(raw["cost"]))


@dataclass(frozen=True)
class MonitorPath:
    pair_id: str
    path_id: str
    features: tuple[float, ...]
    target: float
    prediction: float

    def __post_init__(self) -> None:
        identity(self.pair_id, "pair_id")
        identity(self.path_id, "path_id")
        require(bool(self.features), "Monitor features required")
        for value in self.features:
            require(0 <= number(value, "feature") <= 1, "Invalid monitor feature")
        number(self.target, "target")
        number(self.prediction, "prediction")

    @classmethod
    def read(cls, raw: dict[str, Any]) -> MonitorPath:
        mapping_fields(cls, raw)
        return strict(cls, raw, features=tuple(raw["features"]))


@dataclass(frozen=True)
class Snapshot:
    model_sha256: str
    target_space_sha256: str
    sar_method_sha256: str
    calculation_protocol_sha256: str
    feature_schema_sha256: str
    label_quality: str
    candidates: tuple[Pair, ...]
    monitor: tuple[MonitorPath, ...]

    @classmethod
    def read(cls, raw: dict[str, Any]) -> Snapshot:
        mapping_fields(cls, raw)
        return strict(
            cls,
            raw,
            candidates=tuple(Pair.read(r) for r in raw["candidates"]),
            monitor=tuple(MonitorPath.read(r) for r in raw["monitor"]),
        )

    def validate(self, policy: Policy) -> None:
        sha(self.model_sha256, "model_sha256")
        for field in (
            "target_space_sha256",
            "sar_method_sha256",
            "calculation_protocol_sha256",
            "feature_schema_sha256",
            "label_quality",
        ):
            require(getattr(self, field) == getattr(policy, field), f"Snapshot {field} changed")
        ids = [p.pair_id for p in self.candidates]
        require(len(ids) == len(set(ids)), "Duplicate candidate pair")
        paths = [p.path_id for p in self.monitor]
        require(len(paths) == len(set(paths)), "Duplicate monitoring path")
        require(
            not set(ids) & {p.pair_id for p in self.monitor},
            "Monitoring pairs cannot be candidates",
        )
        dimensions = {len(p.features) for p in self.candidates} | {
            len(p.features) for p in self.monitor
        }
        require(len(dimensions) <= 1, "Structural feature dimensions differ")

    @property
    def mae(self) -> float:
        require(bool(self.monitor), "Monitoring data unavailable")
        return sum(abs(p.target - p.prediction) for p in self.monitor) / len(self.monitor)


def record_hash(value: Any) -> str:
    return protocol_hash(value)
