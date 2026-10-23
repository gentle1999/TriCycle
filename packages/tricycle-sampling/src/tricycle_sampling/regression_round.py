"""Plan or execute one local, label-isolated literature regression sampling round."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from tricycle_core.toml import load_toml

if importlib.util.find_spec("tricycle_sar") is not None:
    from tricycle_sar import bee_regression as sar_bee
    from tricycle_sar import chemprop_regression as sar_chemprop
    from tricycle_sar import literature_data as sar_data
    from tricycle_sar import literature_models as sar_models
else:
    # The shared SAR worker ships these exact package files in its runtime namespace.
    sar_bee = importlib.import_module("sar_runtime.bee_regression")
    sar_chemprop = importlib.import_module("sar_runtime.chemprop_regression")
    sar_data = importlib.import_module("sar_runtime.literature_data")
    sar_models = importlib.import_module("sar_runtime.literature_models")

from .models import Candidate, SamplingRequest
from .plugin import SamplingPlugin
from .protocols import REGRESSION_COMBINATION_STRATEGIES, get_baseline_protocol, protocol_hash
from .regression import ChempropRegressionKB, SouzaRegressionKB


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class RegressionRoundRequest:
    strategy: str
    revealed_csv: str
    pool_csv: str
    substrates_csv: str
    budget: int
    seed: int = 42
    model: Mapping[str, Any] = field(default_factory=dict)
    acquisition: Mapping[str, Any] = field(default_factory=dict)
    descriptors_csv: str = ""
    descriptor_protocol: str = ""
    enrichment_json: str = ""

    def __post_init__(self) -> None:
        if self.strategy not in REGRESSION_COMBINATION_STRATEGIES:
            raise ValueError(f"Unknown regression combination: {self.strategy}")
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("Pair budget must be a nonnegative integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        for name in ("revealed_csv", "pool_csv", "substrates_csv"):
            if not getattr(self, name):
                raise ValueError(f"Missing {name}")
        if self.strategy == "souza-regression-kb":
            if not self.descriptors_csv or not self.descriptor_protocol.strip():
                raise ValueError("Souza requires descriptors_csv and descriptor_protocol")
            if set(self.model) - {"n_jobs"} or self.acquisition:
                raise ValueError("Unknown Souza model/acquisition options")
            if type(self.model.get("n_jobs", 1)) is not int or self.model.get("n_jobs", 1) < 1:
                raise ValueError("Souza n_jobs must be a positive integer")
        elif self.descriptors_csv or self.descriptor_protocol:
            raise ValueError("Descriptors are only used by Souza")
        if self.strategy == "minot-regression-bald":
            sar_models.MinotConfig(**self.model)
        if self.strategy in {"chemprop-cgr-bald", "chemprop-cgr-kb"}:
            sar_chemprop.ChempropConfig(**self.model)
            if self.strategy == "chemprop-cgr-kb" and self.acquisition:
                raise ValueError("Unknown Chemprop KB acquisition options")
        if self.strategy in {"minot-regression-bald", "chemprop-cgr-bald"}:
            if set(self.acquisition) - {"quadrature_order"}:
                raise ValueError("Unknown continuous BALD acquisition options")
            order = self.acquisition.get("quadrature_order", 64)
            if type(order) is not int or not 16 <= order <= 256:
                raise ValueError("quadrature_order must be in [16, 256]")
        if self.strategy == "neves-regression-rbmal":
            cfg = sar_bee.BeeConfig(**self.model)
            if (cfg.enrichment == "provided") != bool(self.enrichment_json):
                raise ValueError("provided BEE enrichment requires enrichment_json, and vice versa")
            if set(self.acquisition) - {"pairs_per_ene"}:
                raise ValueError("Unknown Neves acquisition options")
            width = self.acquisition.get("pairs_per_ene", 4)
            if type(width) is not int or width < 1:
                raise ValueError("pairs_per_ene must be positive")
        elif self.enrichment_json:
            raise ValueError("Enrichment is only used by BEE")

    @classmethod
    def from_toml(cls, path: Path) -> RegressionRoundRequest:
        data = load_toml(path)
        for name in ("revealed_csv", "pool_csv", "substrates_csv", "descriptors_csv", "enrichment_json"):
            if data.get(name):
                data[name] = str((path.parent / data[name]).resolve())
        if data.get("model", {}).get("assets"):
            data["model"]["assets"] = str((path.parent / data["model"]["assets"]).resolve())
        return cls(**data)


def plan_round(request: RegressionRoundRequest) -> dict[str, Any]:
    """Validate native identities/assets without importing or fitting ML libraries."""
    train = sar_data.read_rows(Path(request.revealed_csv), Path(request.substrates_csv), labeled=True)
    pool = sar_data.read_rows(Path(request.pool_csv), Path(request.substrates_csv), labeled=False, allow_empty=True)
    sar_data.validate_partition(train, pool)
    pair_count = len({r.pair_id for r in pool})
    if request.budget > pair_count:
        raise ValueError("Pair budget exceeds remaining pool")
    if request.strategy == "minot-regression-bald" and len({r.pair_id for r in train}) < sar_models.MinotConfig(**request.model).folds:
        raise ValueError("Insufficient revealed pairs for configured CV folds")
    if request.strategy == "chemprop-cgr-bald" and len({r.pair_id for r in train}) < sar_chemprop.ChempropConfig(**request.model).folds:
        raise ValueError("Insufficient revealed pairs for Chemprop OOF calibration")
    paths = [request.revealed_csv, request.pool_csv, request.substrates_csv]
    if request.descriptors_csv:
        columns, descriptors = sar_data.read_descriptors(Path(request.descriptors_csv))
        for row in (*train, *pool):
            for key in (("ene", row.ene_id), ("diene", row.diene_id)):
                if key not in descriptors:
                    raise ValueError(f"Missing descriptors: {key}")
        paths.append(request.descriptors_csv)
    else:
        columns = ()
    if request.enrichment_json:
        enrichment = json.loads(Path(request.enrichment_json).read_text())
        if set(enrichment) != {r.path_id for r in (*train, *pool)}:
            raise ValueError("Enrichment coverage must exactly match revealed and pool paths")
        paths.append(request.enrichment_json)
    if request.strategy == "neves-regression-rbmal":
        sar_bee.BeeConfig(**request.model).validate_assets()

    from . import plugin, protocols, regression

    modules = [
        sar_bee, sar_chemprop, sar_data, sar_models, regression, protocols, plugin,
    ]
    source_hashes = {m.__name__: _hash(Path(str(m.__file__))) for m in modules}
    source_hashes[__name__] = _hash(Path(__file__))
    provenance_path = Path(str(sar_data.__file__)).parent / "assets/literature-regression.json"
    record = {
        "schema": "tricycle.regression-combination-round/v1",
        "request": asdict(request),
        "protocol": get_baseline_protocol(request.strategy).to_dict(),
        "inputs": {path: _hash(Path(path)) for path in paths},
        "source_hashes": source_hashes,
        "literature_sources": json.loads(provenance_path.read_text()),
        "revealed_paths": len(train), "pool_paths": len(pool), "pool_pairs": pair_count,
        "target": "G_T_activate", "units": "kcal/mol", "descriptor_columns": list(columns),
        "training": "from initialization on all revealed native paths each round",
        "label_policy": "no candidate labels, no pair min/mean target aggregation",
    }
    return {**record, "plan_sha256": protocol_hash(record)}


class _RFFactory:
    def __init__(self, train_features: Any, targets: Any, pool_features: Any, rows: Any, n_jobs: Any) -> None:
        self.train_features = train_features
        self.targets = targets
        self.pool_features = pool_features
        self.rows = rows
        self.n_jobs = n_jobs
        self.indices: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            self.indices[row.pair_id].append(index)

    def validate(self, candidates: Sequence[Candidate]) -> Any:
        if {c.candidate_id for c in candidates} != set(self.indices):
            raise ValueError("RF factory pool differs from candidates")

    def create(self) -> Any:
        return _RFSession(self)


class _RFSession:
    def __init__(self, factory: Any) -> None:
        self.factory = factory
        self.features = factory.train_features.copy()
        self.targets = factory.targets.copy()
        self.model = sar_models.SouzaRegressor(n_jobs=factory.n_jobs)
        self.model.fit(self.features, self.targets)

    def predict(self, candidates: Sequence[Candidate]) -> Any:
        result = {}
        for candidate in candidates:
            indices = self.factory.indices[candidate.candidate_id]
            members = self.model.predict_members(self.factory.pool_features[indices])
            result[candidate.candidate_id] = {
                "means": members.mean(axis=1).tolist(),
                "std": members.std(axis=1, ddof=0).tolist(),
            }
        return result

    def believe(self, candidates: Sequence[Candidate], predictions: Any) -> Any:
        import numpy as np

        indices = [index for c in candidates for index in self.factory.indices[c.candidate_id]]
        labels = [v for c in candidates for v in predictions[c.candidate_id]["means"]]
        self.features = np.concatenate([self.features, self.factory.pool_features[indices]])
        self.targets = np.concatenate([self.targets, labels])
        self.model.fit(self.features, self.targets)


class _CGRFactory:
    def __init__(self, train: Any, pool: Any, model: Any) -> None:
        self.train, self.pool, self.model = train, pool, model
        self.indices: dict[str, list[int]] = defaultdict(list)
        for index, row in enumerate(pool):
            self.indices[row.pair_id].append(index)

    def validate(self, candidates: Sequence[Candidate]) -> None:
        if {c.candidate_id for c in candidates} != set(self.indices):
            raise ValueError("CGR factory pool differs from candidates")

    def create(self) -> Any:
        return _CGRSession(self)


class _CGRSession:
    def __init__(self, factory: _CGRFactory) -> None:
        self.factory = factory
        self.rows = list(factory.train)
        # The initial true-label model is read-only; believe creates a new one.
        self.model = factory.model

    def predict(self, candidates: Sequence[Candidate]) -> Any:
        indices = [i for c in candidates for i in self.factory.indices[c.candidate_id]]
        values = self.model.predict_members([self.factory.pool[i] for i in indices])
        offset, result = 0, {}
        for candidate in candidates:
            size = len(self.factory.indices[candidate.candidate_id])
            block = values[offset:offset + size]
            result[candidate.candidate_id] = {
                "means": block.mean(axis=1).tolist(), "std": block.std(axis=1, ddof=0).tolist(),
            }
            offset += size
        return result

    def believe(self, candidates: Sequence[Candidate], predictions: Any) -> None:
        for candidate in candidates:
            for index, label in zip(self.factory.indices[candidate.candidate_id],
                                    predictions[candidate.candidate_id]["means"], strict=True):
                self.rows.append(replace(self.factory.pool[index], target=float(label)))
        self.model = sar_chemprop.ChempropRegressor(self.factory.model.config, self.factory.model.seed)
        self.model.fit(self.rows)


def execute_round(request: RegressionRoundRequest, out_dir: Path,
                  *, expected_plan_sha256: str | None = None,
                  evaluation_rows: Sequence[Any] = ()) -> dict[str, Any]:
    """Fit, predict and select locally. No oracle, service or hidden labels are read."""
    plan = plan_round(request)
    if any(row.target is not None for row in evaluation_rows):
        raise ValueError("Evaluation prediction inputs must not contain labels")
    if expected_plan_sha256 is not None and plan["plan_sha256"] != expected_plan_sha256:
        raise ValueError("Regression round inputs, source or configuration changed since planning")
    if out_dir.exists():
        raise ValueError("Use a new output directory; existing round evidence is immutable")
    out_dir.mkdir(parents=True)
    _write_json(out_dir / "run.json", {**plan, "status": "running"})
    try:
        result = _execute(request, out_dir, evaluation_rows)
        versions = {}
        for name in ("numpy", "scikit-learn", "rdkit", "xgboost", "hyperopt", "torch", "transformers", "chemprop", "lightning"):
            with suppress(importlib.metadata.PackageNotFoundError):
                versions[name] = importlib.metadata.version(name)
        record = {**plan, **result, "status": "completed", "environment": versions}
        _write_json(out_dir / "run.json", record)
        return record
    except Exception as exc:
        _write_json(out_dir / "run.json", {
            **plan, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
        })
        raise


def _execute(request: RegressionRoundRequest, out_dir: Path,
             evaluation_rows: Sequence[Any] = ()) -> dict[str, Any]:
    import numpy as np
    train = sar_data.read_rows(Path(request.revealed_csv), Path(request.substrates_csv), labeled=True)
    pool = sar_data.read_rows(Path(request.pool_csv), Path(request.substrates_csv), labeled=False, allow_empty=True)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(pool):
        groups[row.pair_id].append(i)
    options = dict(request.acquisition)
    plugin = SamplingPlugin()
    payloads: dict[str, dict[str, Any]] = {
        key: {"ene_id": pool[indices[0]].ene_id, "diene_id": pool[indices[0]].diene_id}
        for key, indices in groups.items()
    }
    model: Any
    if request.strategy in {"chemprop-cgr-bald", "chemprop-cgr-kb"}:
        model = sar_chemprop.ChempropRegressor(sar_chemprop.ChempropConfig(**request.model), request.seed)
        sar_chemprop.validate_reactions((*train, *pool, *evaluation_rows))
        model.fit(train, calibrate=request.strategy == "chemprop-cgr-bald")
        members = model.predict_members(pool)
        model_record = model.record
        model.save(out_dir / "model.pt")
        if request.strategy == "chemprop-cgr-bald":
            options["residual_scale"] = model.residual_scale
            for key, indices in groups.items():
                payloads[key]["route_member_predictions"] = members[indices].tolist()
        else:
            plugin.register_strategy(ChempropRegressionKB(_CGRFactory(train, pool, model)), replace=True)
    elif request.strategy == "minot-regression-bald":
        model = sar_models.MinotRegressor(sar_models.MinotConfig(**request.model), request.seed)
        model.fit(train, sar_data.minot_features(train))
        members = model.predict_members(sar_data.minot_features(pool)) if pool else np.empty((0, 1))
        model_record = model.record
        options["residual_scale"] = model.residual_scale
        for key, indices in groups.items():
            payloads[key]["route_member_predictions"] = members[indices].tolist()
        import joblib

        joblib.dump(model, out_dir / "model.joblib")
    elif request.strategy == "souza-regression-kb":
        columns, descriptors = sar_data.read_descriptors(Path(request.descriptors_csv))
        train_x = sar_data.souza_features(train, descriptors)
        pool_x = sar_data.souza_features(pool, descriptors)
        targets = np.asarray([r.target for r in train], dtype=float)
        factory = _RFFactory(train_x, targets, pool_x, pool, request.model.get("n_jobs", 1))
        model = sar_models.SouzaRegressor(n_jobs=factory.n_jobs)
        model.fit(train_x, targets)
        members = model.predict_members(pool_x) if pool else np.empty((0, 1))
        plugin.register_strategy(SouzaRegressionKB(factory), replace=True)
        model_record = {
            "model": "souza-rf-regression", "n_estimators": 500, "random_state": 42,
            "descriptor_columns": columns, "descriptor_protocol": request.descriptor_protocol,
        }
        import joblib

        # Save the real-label model; never a KB pseudo-label model.
        joblib.dump(model, out_dir / "model.joblib")
    else:
        import torch  # pyright: ignore[reportMissingImports]
        model = sar_bee.BeeRegressor(sar_bee.BeeConfig(**request.model), request.seed)
        enrichment = json.loads(Path(request.enrichment_json).read_text()) if request.enrichment_json else None
        model.fit(train, model.encode(train, enrichment))
        members = model.predict_members(model.encode(pool, enrichment)) if pool else np.empty((0, 1))
        model_record = model.record
        for key, indices in groups.items():
            row = pool[indices[0]]
            payloads[key].update({
                "route_std": members[indices].std(axis=1, ddof=0).tolist(),
                "ene_bits": sar_data.structural_bits(row.ene_smiles, 4),
                "diene_bits": sar_data.structural_bits(row.diene_smiles, 3),
            })
        options.update({
            "labeled_pair_count": len({r.pair_id for r in train}),
            "ene_references": sorted({sar_data.structural_bits(r.ene_smiles, 4) for r in train}),
            "diene_references": sorted({sar_data.structural_bits(r.diene_smiles, 3) for r in train}),
        })
        torch.save({
            "state_dict": model.model.state_dict(), "architecture": model.architecture,
            "target_mean": model.target_mean, "target_scale": model.target_scale,
            "config": asdict(model.config),
        }, out_dir / "model.pt")
    if members.shape[0] != len(pool) or not np.isfinite(members).all():
        raise ValueError("Invalid regression prediction coverage/values")
    if evaluation_rows:
        if request.strategy in {"chemprop-cgr-bald", "chemprop-cgr-kb"}:
            evaluation_members = model.predict_members(evaluation_rows)
        elif request.strategy == "minot-regression-bald":
            evaluation_members = model.predict_members(sar_data.minot_features(evaluation_rows))
        elif request.strategy == "souza-regression-kb":
            evaluation_members = model.predict_members(sar_data.souza_features(evaluation_rows, descriptors))
        else:
            evaluation_members = model.predict_members(model.encode(evaluation_rows, enrichment))
        if evaluation_members.shape[0] != len(evaluation_rows) or not np.isfinite(evaluation_members).all():
            raise ValueError("Invalid evaluation prediction coverage/values")
        with (out_dir / "evaluation-predictions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path_id", "ene_id", "diene_id", "prediction"])
            for row, values in zip(evaluation_rows, evaluation_members, strict=True):
                writer.writerow([row.path_id, row.ene_id, row.diene_id, values.mean()])
    prediction_path = out_dir / "predictions.csv"
    with prediction_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_id", "ene_id", "diene_id", "prediction", "member_std"])
        for row, values in zip(pool, members, strict=True):
            writer.writerow([row.path_id, row.ene_id, row.diene_id, values.mean(), values.std()])
    candidates = tuple(Candidate(key, value) for key, value in sorted(payloads.items()))
    sampling_request = SamplingRequest(
        candidates, request.budget, request.strategy, request.seed, {"baseline": options},
    )
    _write_json(out_dir / "sampling-input.json", {
        "strategy": request.strategy, "budget": request.budget, "seed": request.seed,
        "candidates": [c.to_dict() for c in candidates], "metadata": {"baseline": options},
    })
    result = plugin.select(sampling_request)
    _write_json(out_dir / "selection.json", result.to_dict())
    selected_ids = set(result.selected_ids)
    selected_paths = [r.path_id for r in pool if r.pair_id in selected_ids]
    _write_json(out_dir / "selected-paths.json", selected_paths)
    outputs = {
        p.name: _hash(p) for p in out_dir.iterdir() if p.is_file() and p.name != "run.json"
    }
    return {
        "model_record": model_record, "selected_pair_ids": list(result.selected_ids),
        "selected_path_ids": selected_paths, "output_sha256": outputs,
    }


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--expected-plan-sha256")
    args = parser.parse_args(argv)
    request = RegressionRoundRequest.from_toml(args.request.resolve())
    if args.action == "plan":
        result = plan_round(request)
    else:
        if args.out_dir is None:
            parser.error("run requires an explicit new --out-dir")
        result = execute_round(
            request, args.out_dir, expected_plan_sha256=args.expected_plan_sha256,
        )
        # Full provenance is recorded once in the result manifest.
        result = {
            "status": result["status"], "strategy": request.strategy,
            "pool_paths": result["pool_paths"],
            "selected_pairs": len(result["selected_pair_ids"]),
            "selected_paths": len(result["selected_path_ids"]),
        }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
