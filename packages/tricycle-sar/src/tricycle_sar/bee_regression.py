"""BEE enriched BERT regression with explicit local assets and MC dropout.

This ports the author's additive equivalents embedding to modern Transformers.
No model or tokenizer is downloaded implicitly.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .literature_data import BarrierRow, molecule

_SMILES = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>>?|\*|\$|%[0-9]{2}|[0-9])"
)


@dataclass(frozen=True)
class BeeConfig:
    assets: str
    asset_hashes: Mapping[str, str]
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    dropout_passes: int = 30
    device: str = "cpu"
    enrichment: str = "unavailable-zero"

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "dropout_passes"):
            value = getattr(self, name)
            if type(value) is not int or value < (2 if name == "dropout_passes" else 1):
                raise ValueError(f"Invalid BEE {name}")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid BEE learning_rate")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid BEE weight_decay")
        if self.device not in {"cpu", "cuda", "mps"}:
            raise ValueError("BEE device must be cpu, cuda or mps")
        if self.enrichment not in {"unavailable-zero", "provided"}:
            raise ValueError("BEE enrichment must be unavailable-zero or provided")

    def validate_assets(self) -> dict[str, Any]:
        names = {"config.json", "vocab.txt", "pytorch_model.bin"}
        if set(self.asset_hashes) != names:
            raise ValueError("BEE requires hashes for config, vocabulary and pretrained weights")
        root = Path(self.assets)
        for name in names:
            with (root / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != self.asset_hashes[name]:
                raise ValueError(f"BEE asset hash mismatch: {name}")
        config = json.loads((root / "config.json").read_text())
        if not isinstance(config.get("equivalents_vocab_size"), int):
            raise ValueError("BEE config must declare equivalents_vocab_size")
        return config


def build_network(config: Mapping[str, Any]) -> Any:
    """Keep BERT encoder/pooler and a scalar head; add enrichment before LayerNorm."""
    from torch import nn  # pyright: ignore[reportMissingImports]
    from transformers import BertConfig, BertModel  # pyright: ignore[reportMissingImports]

    class BeeNetwork(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = BertConfig.from_dict(dict(config))
            cfg._attn_implementation = "eager"
            self.bert = BertModel(cfg)
            self.equivalents_type_embeddings = nn.Embedding(
                config["equivalents_vocab_size"], cfg.hidden_size,
            )
            nn.init.normal_(self.equivalents_type_embeddings.weight, std=cfg.initializer_range)
            self.dropout = nn.Dropout(cfg.hidden_dropout_prob)
            self.classifier = nn.Linear(cfg.hidden_size, 1)
            nn.init.normal_(self.classifier.weight, std=cfg.initializer_range)
            nn.init.zeros_(self.classifier.bias)

        def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any, equivalents_ids: Any) -> Any:
            enriched = (
                self.bert.embeddings.word_embeddings(input_ids)
                + self.equivalents_type_embeddings(equivalents_ids)
            )
            result = self.bert(
                inputs_embeds=enriched, attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            return self.classifier(self.dropout(result.pooler_output)).squeeze(-1)

    return BeeNetwork()


class BeeRegressor:
    def __init__(self, config: BeeConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.model: Any = None
        self.record: dict[str, Any] = {}
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.architecture = config.validate_assets()
        self.vocab = {
            token: index for index, token in enumerate(
                (Path(config.assets) / "vocab.txt").read_text().splitlines()
            )
        }
        if len(self.vocab) != self.architecture["vocab_size"]:
            raise ValueError("BEE vocabulary size differs from config")
        for token in ("[CLS]", "[SEP]", "[PAD]", "[UNK]"):
            if token not in self.vocab:
                raise ValueError(f"Missing BEE token: {token}")
        if self.vocab["[PAD]"] != self.architecture.get("pad_token_id", 0):
            raise ValueError("BEE padding token differs from config")

    def encode(self, rows: Sequence[BarrierRow],
               enrichment: Mapping[str, Mapping[str, Sequence[int]]] | None = None) -> Any:
        import torch  # pyright: ignore[reportMissingImports]
        from rdkit import Chem

        encoded = []
        for row in rows:
            sides = row.rxn_smiles.split(">")
            if len(sides) != 3:
                raise ValueError("BEE requires reactants>agents>products")
            # Atom mapping is provenance, not a token feature.
            smiles = ">".join(
                Chem.MolToSmiles(molecule(part), canonical=True) if part else ""
                for part in sides
            )
            tokens = _SMILES.findall(smiles)
            if "".join(tokens) != smiles:
                raise ValueError("BEE tokenizer could not cover reaction SMILES")
            tokens = ["[CLS]", *tokens, "[SEP]"]
            if len(tokens) > self.architecture["max_position_embeddings"]:
                raise ValueError("BEE reaction exceeds context; truncation is prohibited")
            ids = [self.vocab.get(token, self.vocab["[UNK]"]) for token in tokens]
            if self.config.enrichment == "provided":
                if enrichment is None or row.path_id not in enrichment:
                    raise ValueError(f"Missing BEE enrichment for {row.path_id}")
                item = enrichment[row.path_id]
                if set(item) != {"token_type_ids", "equivalents_ids"}:
                    raise ValueError("Unexpected BEE enrichment fields")
                roles, equivalents = list(item["token_type_ids"]), list(item["equivalents_ids"])
            else:
                if enrichment:
                    raise ValueError("Enrichment supplied for unavailable-zero mode")
                roles, equivalents = [0] * len(ids), [0] * len(ids)
            for values, bound in (
                (roles, self.architecture["type_vocab_size"]),
                (equivalents, self.architecture["equivalents_vocab_size"]),
            ):
                if len(values) != len(ids) or any(type(v) is not int or not 0 <= v < bound for v in values):
                    raise ValueError("BEE enrichment must align with tokens and vocabulary bounds")
            encoded.append((ids, roles, equivalents))
        length = max(len(item[0]) for item in encoded)
        result: dict[str, list[list[int]]] = {name: [] for name in (
            "input_ids", "attention_mask", "token_type_ids", "equivalents_ids",
        )}
        for ids, roles, equivalents in encoded:
            pad = length - len(ids)
            result["input_ids"].append(ids + [self.vocab["[PAD]"]] * pad)
            result["attention_mask"].append([1] * len(ids) + [0] * pad)
            result["token_type_ids"].append(roles + [0] * pad)
            result["equivalents_ids"].append(equivalents + [0] * pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}

    def _initialize(self) -> None:
        import torch  # pyright: ignore[reportMissingImports]

        torch.manual_seed(self.seed)
        self.model = build_network(self.architecture)
        state = torch.load(
            Path(self.config.assets) / "pytorch_model.bin", map_location="cpu", weights_only=True,
        )
        original = "bert.embeddings.equivalents_type_embeddings.weight"
        if original not in state:
            raise ValueError("Checkpoint does not contain BEE equivalents embeddings")
        renamed = {
            ("equivalents_type_embeddings.weight" if k == original else k): v
            for k, v in state.items() if not k.startswith("cls.")
        }
        # Older Transformers persisted position_ids; modern releases derive them.
        renamed.pop("bert.embeddings.position_ids", None)
        missing, unexpected = self.model.load_state_dict(renamed, strict=False)
        permitted = {"classifier.weight", "classifier.bias",
                     "bert.pooler.dense.weight", "bert.pooler.dense.bias"}
        if set(missing) - permitted or unexpected:
            raise ValueError(f"Incompatible BEE checkpoint: missing={missing}, unexpected={unexpected}")
        self.record["initialized_parameters"] = list(missing)
        self.model.to(self.config.device)

    def fit(self, rows: Sequence[BarrierRow], encoded: Mapping[str, Any]) -> None:
        import numpy as np
        import torch  # pyright: ignore[reportMissingImports]

        y = np.asarray([r.target for r in rows], dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("BEE training requires finite revealed targets")
        self.target_mean = float(y.mean())
        self.target_scale = max(float(y.std()), 1e-6)
        self._initialize()
        target = torch.tensor((y - self.target_mean) / self.target_scale, dtype=torch.float32)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        generator = torch.Generator().manual_seed(self.seed)
        self.model.train()
        losses = []
        for _ in range(self.config.epochs):
            permutation = torch.randperm(len(rows), generator=generator)
            total = 0.0
            for start in range(0, len(rows), self.config.batch_size):
                indices = permutation[start:start + self.config.batch_size]
                batch = {k: v[indices].to(self.config.device) for k, v in encoded.items()}
                optimizer.zero_grad()
                prediction = self.model(**batch)
                loss = torch.nn.functional.mse_loss(
                    prediction, target[indices].to(self.config.device),
                )
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite BEE training loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(indices)
            losses.append(total / len(rows))
        self.record.update({
            "model": "bee-regression", "loss": "MSE on training-only standardized barriers",
            "epochs": self.config.epochs, "training_loss": losses,
            "target_mean": self.target_mean, "target_scale": self.target_scale,
            "enrichment": self.config.enrichment, "asset_hashes": dict(self.config.asset_hashes),
            "uncertainty": "MC dropout; regression adaptation, not original success confidence",
        })

    def predict_members(self, encoded: Mapping[str, Any]) -> Any:
        import numpy as np
        import torch  # pyright: ignore[reportMissingImports]

        if self.model is None:
            raise ValueError("BEE has not been fitted")
        self.model.eval()
        for module in self.model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.train()
        count = len(encoded["input_ids"])
        samples = []
        try:
            with torch.no_grad(), torch.random.fork_rng(
                devices=[torch.cuda.current_device()] if self.config.device == "cuda" else [],
            ):
                torch.manual_seed(self.seed)
                for _ in range(self.config.dropout_passes):
                    predictions = []
                    for start in range(0, count, self.config.batch_size):
                        batch = {k: v[start:start + self.config.batch_size].to(self.config.device)
                                 for k, v in encoded.items()}
                        predictions.extend(self.model(**batch).cpu().tolist())
                    samples.append(predictions)
        finally:
            self.model.eval()
        values = np.asarray(samples).T * self.target_scale + self.target_mean
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite BEE predictions")
        return values
