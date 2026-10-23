"""Model fitting for the Minot and Souza regression adaptations.

Acquisition is owned by tricycle-sampling. Fits consume revealed labels only.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .literature_data import BarrierRow


@dataclass(frozen=True)
class MinotConfig:
    ensemble_size: int = 10
    trials: int = 100
    folds: int = 5
    residual_floor: float = 1e-6
    n_jobs: int = 1
    member_workers: int = 1

    def __post_init__(self) -> None:
        import math

        for name in ("ensemble_size", "trials", "folds", "member_workers"):
            value = getattr(self, name)
            if type(value) is not int or value < (2 if name in {"folds", "ensemble_size"} else 1):
                raise ValueError(f"Invalid {name}")
        if type(self.n_jobs) is not int or (self.n_jobs != -1 and self.n_jobs < 1):
            raise ValueError("n_jobs must be -1 or a positive integer")
        if not math.isfinite(self.residual_floor) or self.residual_floor <= 0:
            raise ValueError("residual_floor must be positive")


class MinotRegressor:
    def __init__(self, config: MinotConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.models: list[Any] = []
        self.record: dict[str, Any] = {}
        self.residual_scale = config.residual_floor

    def fit(self, rows: Sequence[BarrierRow], features: Any) -> None:
        import numpy as np
        from hyperopt import (  # pyright: ignore[reportMissingImports]
            STATUS_OK,
            Trials,
            fmin,
            hp,
            space_eval,
            tpe,
        )
        from sklearn.model_selection import GroupKFold
        from threadpoolctl import threadpool_info  # type: ignore[import-untyped]
        from xgboost import XGBRegressor  # pyright: ignore[reportMissingImports]

        y = np.asarray([r.target for r in rows], dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("Training requires finite revealed targets")
        groups = [r.pair_id for r in rows]
        if len(set(groups)) < self.config.folds:
            raise ValueError("Insufficient revealed pairs for the configured CV folds")
        folds = list(GroupKFold(
            n_splits=self.config.folds, shuffle=True, random_state=self.seed,
        ).split(features, y, groups))
        seeds = np.random.default_rng(self.seed).integers(0, 1000, self.config.ensemble_size)
        # The shared-hyperparameter prospective search, with classification-only
        # balancing removed. The optimized ensemble is retained after search.
        space = {
            "max_depth": hp.choice("max_depth", [3, 4, 5, 6]),
            "gamma": hp.quniform("gamma", 0, .3, .05),
            "eta": hp.quniform("eta", .2, .5, .1),
            "reg_lambda": hp.quniform("reg_lambda", 0, .2, .05),
            "colsample_bylevel": hp.quniform("colsample_bylevel", .6, 1, .05),
            "subsample": hp.quniform("subsample", .6, 1, .05),
            "n_estimators": hp.quniform("n_estimators", 100, 300, 50),
        }

        def ensemble(params: Any) -> Any:
            params = dict(params)
            params["max_depth"] = int(params["max_depth"])
            params["n_estimators"] = int(params["n_estimators"])
            return [XGBRegressor(
                **params, objective="reg:squarederror", random_state=int(seed),
                n_jobs=self.config.n_jobs,
            ) for seed in seeds]

        def oof(params: Any) -> Any:
            prediction = np.empty(len(y))
            for training, validation in folds:
                members = ensemble(params)
                fit_members(members, features[training], y[training])
                prediction[validation] = np.mean(
                    [m.predict(features[validation]) for m in members], axis=0,
                )
            return prediction

        workers = min(self.config.member_workers, self.config.ensemble_size)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            def fit_members(members: Any, x: Any, targets: Any) -> None:
                # Independent native fits release the GIL. Consume every result
                # before prediction/TPE; retain the original member ordering.
                if workers == 1:
                    for model in members:
                        model.fit(x, targets)
                else:
                    list(executor.map(lambda model: model.fit(x, targets), members))

            trials = Trials()
            best = fmin(
                lambda params: {"loss": float(np.mean((oof(params) - y) ** 2)), "status": STATUS_OK},
                space, algo=tpe.suggest, max_evals=self.config.trials, trials=trials,
                rstate=np.random.default_rng(self.seed), show_progressbar=False,
            )
            params = space_eval(space, best)
            residuals = y - oof(params)
            self.residual_scale = max(
                self.config.residual_floor, float(np.sqrt(np.mean(residuals ** 2))),
            )
            self.models = ensemble(params)
            fit_members(self.models, features, y)
        self.record = {
            "model": "minot-xgb-regression", "parameters": params,
            "member_seeds": [int(s) for s in seeds],
            "residual_scale": self.residual_scale, "trials": self.config.trials,
            "calibration": "pair-grouped OOF RMSE after hyperparameter selection; not physical noise",
            "cv_path_ids": [[rows[i].path_id for i in validation] for _, validation in folds],
            "execution": {"member_workers": workers, "n_jobs": self.config.n_jobs,
                          "trial_order": "sequential", "fold_order": "sequential",
                          "native_threadpools": [
                              {key: pool[key] for key in ("internal_api", "prefix", "num_threads")}
                              for pool in threadpool_info()
                          ]},
        }

    def predict_members(self, features: Any) -> Any:
        import numpy as np

        if not self.models:
            raise ValueError("Minot model has not been fitted")
        return np.column_stack([model.predict(features) for model in self.models])


class SouzaRegressor:
    """Original 500-tree regression/standard-deviation model, including KB refits."""

    def __init__(self, *, n_jobs: int = 1) -> None:
        self.n_jobs = n_jobs
        self.model: Any = None

    def fit(self, features: Any, targets: Any) -> None:
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor

        if not np.isfinite(targets).all():
            raise ValueError("RF targets must be finite")
        self.model = RandomForestRegressor(
            n_estimators=500, random_state=42, n_jobs=self.n_jobs,
        ).fit(features, targets)

    def predict_members(self, features: Any) -> Any:
        import numpy as np

        if self.model is None:
            raise ValueError("Souza model has not been fitted")
        return np.column_stack([tree.predict(features) for tree in self.model.estimators_])
