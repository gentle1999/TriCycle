"""Native Chemprop CGR ensembles for label-isolated active-learning fits.

The existing Chemprop source/environment supplies every neural network operation.
Acquisitions and temporary-label orchestration belong to tricycle-sampling.
"""

from __future__ import annotations

import importlib
import io
import math
import multiprocessing
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from itertools import repeat
from pathlib import Path
from typing import Any

from .literature_data import BarrierRow


@dataclass(frozen=True)
class ChempropConfig:
    ensemble_size: int = 10
    epochs: int = 100
    warmup_epochs: int = 2
    batch_size: int = 64
    num_workers: int = 4
    message_hidden_dim: int = 300
    depth: int = 3
    dropout: float = 0.0
    ffn_hidden_dim: int = 300
    ffn_num_layers: int = 1
    folds: int = 5
    residual_floor: float = 1e-6
    device: str = "cuda"
    member_workers: int = 1

    def __post_init__(self) -> None:
        for name in ("ensemble_size", "epochs", "batch_size", "message_hidden_dim",
                     "depth", "ffn_hidden_dim", "ffn_num_layers", "folds", "member_workers"):
            value = getattr(self, name)
            if type(value) is not int or value < (2 if name in {"ensemble_size", "folds"} else 1):
                raise ValueError(f"Invalid Chemprop {name}")
        for name in ("warmup_epochs", "num_workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"Invalid Chemprop {name}")
        if self.warmup_epochs >= self.epochs:
            raise ValueError("Chemprop warmup_epochs must be less than epochs")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("Invalid Chemprop dropout")
        if not math.isfinite(self.residual_floor) or self.residual_floor <= 0:
            raise ValueError("Chemprop residual_floor must be positive")
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("Chemprop device must be cpu or cuda")


def validate_reactions(rows: Sequence[BarrierRow]) -> None:
    """Reject unmapped CGR inputs; never infer a production atom correspondence."""
    from rdkit import Chem

    for row in rows:
        parts = row.rxn_smiles.split(">")
        if len(parts) != 3 or parts[1]:
            raise ValueError(f"CGR requires mapped reactants>>products: {row.path_id}")
        mappings = []
        for part in (parts[0], parts[2]):
            mol = Chem.MolFromSmiles(part)
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"Invalid CGR reaction: {row.path_id}")
            atoms = list(mol.GetAtoms())
            maps = [atom.GetAtomMapNum() for atom in atoms]
            if 0 in maps or len(set(maps)) != len(maps):
                raise ValueError(f"CGR requires unique positive atom maps: {row.path_id}")
            mappings.append({atom.GetAtomMapNum(): atom.GetAtomicNum() for atom in atoms})
        if mappings[0] != mappings[1]:
            raise ValueError(f"CGR barrier reaction must conserve mapped atoms: {row.path_id}")


class ChempropRegressor:
    def __init__(self, config: ChempropConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.models: list[Any] = []
        self.record: dict[str, Any] = {}
        self.residual_scale = config.residual_floor

    def _dataset(self, rows: Sequence[BarrierRow], *, labeled: bool) -> Any:
        import numpy as np

        cp = importlib.import_module("chemprop")
        validate_reactions(rows)
        points = [cp.data.ReactionDatapoint.from_smi(
            row.rxn_smiles, y=np.array([row.target], dtype=float) if labeled else None,
            name=row.path_id,
        ) for row in rows]
        featurizer = cp.featurizers.CondensedGraphOfReactionFeaturizer(
            atom_featurizer=cp.featurizers.MultiHotAtomFeaturizer.v2(), mode_="REAC_DIFF",
        )
        return cp.data.ReactionDataset(points, featurizer=featurizer)

    def _trainer(self) -> Any:
        pl = importlib.import_module("lightning.pytorch")
        return pl.Trainer(
            accelerator="gpu" if self.config.device == "cuda" else "cpu", devices=1,
            precision="32-true", max_epochs=self.config.epochs,
            deterministic=True,
            logger=False, enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=0, limit_val_batches=0,
        )

    def fit(self, rows: Sequence[BarrierRow], *, calibrate: bool = False) -> None:
        import numpy as np

        cp = importlib.import_module("chemprop")
        torch = importlib.import_module("torch")
        if self.config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Configured Chemprop CUDA device is unavailable")
        if not rows or any(r.target is None or not math.isfinite(r.target) for r in rows):
            raise ValueError("Chemprop training requires finite revealed targets")
        self.models = []
        seeds = [(self.seed + i) % 2**32 for i in range(self.config.ensemble_size)]
        self.record = {
            "model": "chemprop-cgr-ensemble", "config": asdict(self.config),
            "member_seeds": seeds, "reaction_mode": "REAC_DIFF", "atom_featurizer": "V2",
            "aggregation": "norm", "aggregation_norm": 100, "batch_norm": False,
            "activation": "relu", "precision": "32-true",
            "deterministic": True,
            "learning_rates": [1e-4, 1e-3, 1e-4],
            "fit": "independent initialization; all supplied paths; fixed final epoch; no early stopping",
            "training_path_ids": [r.path_id for r in rows],
        }
        folds = []
        if calibrate:
            from sklearn.model_selection import GroupKFold

            groups = [row.pair_id for row in rows]
            if len(set(groups)) < self.config.folds:
                raise ValueError("Insufficient revealed pairs for Chemprop OOF calibration")
            folds = list(GroupKFold(
                n_splits=self.config.folds, shuffle=True, random_state=self.seed,
            ).split(np.arange(len(rows)), groups=groups))
        workers = min(self.config.member_workers, self.config.ensemble_size)
        # Training processes must not share CUDA or global RNG state. Preserve
        # the parent loader start method rather than inheriting spawn inside the
        # training children (which would change the established loader policy).
        loader_context = multiprocessing.get_context().get_start_method()
        started = time.monotonic()
        statistics: list[dict[str, Any]] = []
        pool = (
            ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            if workers > 1 else nullcontext(None)
        )
        with pool as executor:
            def ensemble(training_rows: Sequence[BarrierRow]) -> list[Any]:
                if executor is None:
                    return [self._fit_member(training_rows, seed) for seed in seeds]
                results = executor.map(
                    _fit_process_member, repeat(self.config), repeat(tuple(training_rows)),
                    seeds, repeat(loader_context),
                )
                models = []
                for payload, stats in results:
                    # Native checkpoint loading restores target scaling too.
                    # Bytes avoid CUDA/shared-memory tensor transport over IPC.
                    models.append(cp.models.MPNN.load_from_file(
                        io.BytesIO(payload), map_location="cpu",
                    ).eval())
                    statistics.append(stats)
                return models

            if calibrate:
                prediction = np.empty(len(rows))
                for training, validation in folds:
                    auxiliary = ChempropRegressor(self.config, self.seed)
                    auxiliary.models = ensemble([rows[i] for i in training])
                    prediction[validation] = auxiliary.predict_members(
                        [rows[i] for i in validation],
                    ).mean(axis=1)
                    del auxiliary
                targets = np.array([r.target for r in rows], dtype=float)
                self.residual_scale = max(
                    self.config.residual_floor, float(np.sqrt(np.mean((targets - prediction)**2))),
                )
            self.models = ensemble(rows)
        if calibrate:
            self.record.update(
                residual_scale=self.residual_scale,
                calibration="revealed-only pair-grouped OOF ensemble RMSE; not physical noise",
                cv_path_ids=[[rows[i].path_id for i in validation] for _, validation in folds],
            )
        self.record["execution"] = {
            "member_workers": workers, "training_start_method": "spawn" if workers > 1 else "in-process",
            "loader_start_method": loader_context if self.config.num_workers else "in-process",
            "worker_pids": sorted({item["pid"] for item in statistics}) if statistics else [os.getpid()],
            "member_fit_count": self.config.ensemble_size * (len(folds) + 1),
            "max_member_cuda_allocated_bytes": max(
                (item["cuda_peak_allocated_bytes"] for item in statistics), default=None,
            ),
            "fit_seconds": time.monotonic() - started,
            "fold_order": "sequential", "member_reduction_order": "seed order",
        }

    def _fit_member(
        self, rows: Sequence[BarrierRow], seed: int, loader_context: str | None = None,
    ) -> Any:
        cp = importlib.import_module("chemprop")
        pl = importlib.import_module("lightning.pytorch")
        pl.seed_everything(seed, workers=True)
        dataset = self._dataset(rows, labeled=True)
        scaler = dataset.normalize_targets()
        loader = cp.data.build_dataloader(
            dataset, batch_size=self.config.batch_size, num_workers=self.config.num_workers,
            seed=seed, shuffle=True, drop_last=False,
            **({"multiprocessing_context": loader_context}
               if loader_context and self.config.num_workers else {}),
        )
        atom_dim, bond_dim = dataset.featurizer.shape
        mp = cp.nn.BondMessagePassing(
            d_v=atom_dim, d_e=bond_dim, d_h=self.config.message_hidden_dim,
            depth=self.config.depth, dropout=self.config.dropout, activation="relu",
        )
        ffn = cp.nn.RegressionFFN(
            input_dim=mp.output_dim, hidden_dim=self.config.ffn_hidden_dim,
            n_layers=self.config.ffn_num_layers, dropout=self.config.dropout,
            activation="relu", output_transform=cp.nn.UnscaleTransform.from_standard_scaler(scaler),
        )
        model = cp.models.MPNN(
            mp, cp.nn.NormAggregation(norm=100), ffn, batch_norm=False,
            warmup_epochs=self.config.warmup_epochs, init_lr=1e-4, max_lr=1e-3, final_lr=1e-4,
        )
        self._trainer().fit(model, train_dataloaders=loader)
        return model.cpu().eval()

    def predict_members(self, rows: Sequence[BarrierRow]) -> Any:
        import numpy as np

        if not self.models:
            raise ValueError("Chemprop ensemble has not been fitted")
        if not rows:
            return np.empty((0, len(self.models)))
        cp = importlib.import_module("chemprop")
        compatibility = importlib.import_module("chemprop.conf").LIGHTNING_26_COMPAT_ARGS
        torch = importlib.import_module("torch")
        dataset = self._dataset(rows, labeled=False)
        loader = cp.data.build_dataloader(
            dataset, batch_size=self.config.batch_size, num_workers=self.config.num_workers,
            shuffle=False, drop_last=False,
        )
        predictions = []
        for model in self.models:
            values = self._trainer().predict(model, dataloaders=loader, **compatibility)
            predictions.append(torch.cat(values).detach().cpu().numpy().reshape(-1))
            model.cpu()
        result = np.column_stack(predictions)
        if result.shape != (len(rows), len(self.models)) or not np.isfinite(result).all():
            raise ValueError("Invalid Chemprop prediction coverage/values")
        return result

    def save(self, path: Path) -> None:
        """Store only the real-label ensemble, using native Chemprop state/hparams."""
        torch = importlib.import_module("torch")
        torch.save({
            "config": asdict(self.config), "seed": self.seed, "record": self.record,
            "members": [{"hyper_parameters": dict(m.hparams), "state_dict": m.cpu().state_dict()}
                        for m in self.models],
        }, path)


def _fit_process_member(
    config: ChempropConfig, rows: Sequence[BarrierRow], seed: int, loader_context: str,
) -> tuple[bytes, dict[str, Any]]:
    """Fit one isolated member; return only a native CPU checkpoint and telemetry."""
    import gc

    torch = importlib.import_module("torch")
    if config.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = ChempropRegressor(config, seed)._fit_member(rows, seed, loader_context)
    buffer = io.BytesIO()
    torch.save({
        "hyper_parameters": dict(model.hparams), "state_dict": model.state_dict(),
    }, buffer)
    stats = {
        "pid": os.getpid(),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated() if config.device == "cuda" else 0
        ),
    }
    del model
    gc.collect()
    if config.device == "cuda":
        torch.cuda.empty_cache()
    return buffer.getvalue(), stats
