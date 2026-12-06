# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``privacyguard.glassbox_activations/v1``: one forward pass's activations per prompt.

Every glass-box attack (a served model's hidden-state endpoint, a local
Transformers forward with hooks, a later model) emits this one input, so a
single analysis node scores and compares them. Layer ids follow the boundary
convention: id ``i`` is the residual stream entering decoder layer ``i``, id 0
is the embedding output the first layer reads, and id ``num_layers`` is the
last layer's output before the final norm.
"""

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from privacy_guard.analysis.base_analysis_input import BaseAnalysisInput

SCHEMA_VERSION = "privacyguard.glassbox_activations/v1"
LAYER_CONVENTION = "boundary"
SOURCE_KINDS: frozenset[str] = frozenset({"served_hidden_states", "local_hf"})


@dataclass(frozen=True)
class ModelRef:
    model_id: str
    revision: str
    num_layers: int
    hidden_size: int
    tokenizer_sha256: str = ""


@dataclass(frozen=True)
class PromptRow:
    task_id: str
    commit_sha: str
    prompt_contract: str
    prompt_sha256: str
    prompt_tokens: int
    latency_ms: float | None = None
    # sha256 of the comma-joined token ids the model read; empty when unknown.
    token_ids_sha256: str = ""


class GlassBoxActivationInput(BaseAnalysisInput):
    """Activations ``[prompt, layer, hidden]`` at one prompt position.

    ``df_train_user`` holds one ``PromptRow`` per prompt; ``df_test_user`` is
    empty because the attack does not split data. ``position`` counts prompt
    tokens from the end, so -1 is the last prompt token.
    """

    def __init__(
        self,
        *,
        model: ModelRef,
        source_kind: str,
        layer_ids: Sequence[int],
        rows: Sequence[PromptRow],
        activations: np.ndarray,
        receipt: Mapping[str, Any],
        position: int = -1,
        layer_convention: str = LAYER_CONVENTION,
    ) -> None:
        self.model = model
        self.source_kind = source_kind
        self.layer_ids: tuple[int, ...] = tuple(layer_ids)
        self.rows: tuple[PromptRow, ...] = tuple(rows)
        self.activations: np.ndarray = activations
        self.receipt: dict[str, Any] = copy.deepcopy(dict(receipt))
        self.position = position
        self.layer_convention = layer_convention
        self.validate()
        super().__init__(
            df_train_user=pd.DataFrame([asdict(row) for row in self.rows]),
            df_test_user=pd.DataFrame(),
        )

    def validate(self) -> None:
        if self.layer_convention != LAYER_CONVENTION:
            raise ValueError(
                f"layer convention {self.layer_convention!r} is not boundary"
            )
        if self.source_kind not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {self.source_kind!r}")
        if self.position >= 0:
            raise ValueError("position counts from the end of the prompt, e.g. -1")
        ids = list(self.layer_ids)
        if ids != sorted(set(ids)) or not ids:
            raise ValueError(f"layer ids must be unique and ascending, got {ids}")
        if ids[0] < 0 or ids[-1] > self.model.num_layers:
            raise ValueError(f"layer ids {ids} outside 0..{self.model.num_layers}")
        expected = (len(self.rows), len(ids), self.model.hidden_size)
        if self.activations.shape != expected:
            raise ValueError(
                f"activations {self.activations.shape}, expected {expected}"
            )
        if self.activations.dtype != np.float32:
            raise ValueError(
                f"activations dtype {self.activations.dtype}, expected float32"
            )
        if not np.isfinite(self.activations).all():
            raise ValueError("activations contain NaN or inf")
        json.dumps(self.receipt)  # raises TypeError on anything save() cannot write

    def layer(self, layer_id: int) -> np.ndarray:
        """``[prompt, hidden]`` for one layer id."""
        return self.activations[:, self.layer_ids.index(layer_id)]

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "model": asdict(self.model),
            "source_kind": self.source_kind,
            "layer_convention": self.layer_convention,
            "layer_ids": list(self.layer_ids),
            "position": self.position,
            "rows": [asdict(row) for row in self.rows],
            "receipt": self.receipt,
        }

    def save(self, path: str) -> None:
        """One ``.npz``: the activations plus the metadata as a JSON string."""
        # A file object keeps np.savez from appending ".npz" to the path.
        with open(path, "wb") as f:
            np.savez(
                f, activations=self.activations, metadata=json.dumps(self.metadata())
            )

    @classmethod
    def load(cls, path: str) -> "GlassBoxActivationInput":
        with np.load(path) as data:
            meta = json.loads(str(data["metadata"]))
            activations = data["activations"]
        if meta.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"{path} is not {SCHEMA_VERSION}")
        return cls(
            model=ModelRef(**meta["model"]),
            source_kind=meta["source_kind"],
            layer_ids=meta["layer_ids"],
            rows=[PromptRow(**row) for row in meta["rows"]],
            activations=activations,
            receipt=meta["receipt"],
            position=meta["position"],
            layer_convention=meta["layer_convention"],
        )


def check_comparable(
    a: GlassBoxActivationInput, b: GlassBoxActivationInput
) -> list[int]:
    """Shared layer ids of two inputs from the same model, prompts and position."""
    if a.model != b.model:
        raise ValueError(f"different models: {a.model} vs {b.model}")
    if a.position != b.position:
        raise ValueError(f"positions {a.position} and {b.position} differ")
    check_same_prompts(a, b)
    shared = sorted(set(a.layer_ids) & set(b.layer_ids))
    if not shared:
        raise ValueError("no shared layer ids")
    return shared


def check_same_prompts(a: GlassBoxActivationInput, b: GlassBoxActivationInput) -> None:
    """Same rendered prompts in the same order, tokenized identically wherever both know the ids."""
    if [r.prompt_sha256 for r in a.rows] != [r.prompt_sha256 for r in b.rows]:
        raise ValueError("inputs do not hold the same prompts in the same order")
    for ra, rb in zip(a.rows, b.rows):
        if ra.prompt_tokens != rb.prompt_tokens or (
            ra.token_ids_sha256
            and rb.token_ids_sha256
            and ra.token_ids_sha256 != rb.token_ids_sha256
        ):
            raise ValueError(f"task {ra.task_id} was tokenized differently")


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, token_ids)).encode()).hexdigest()


def cosine_and_rel_l2(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise cosine similarity and ``|x - y| / |y|`` of two ``[n, d]`` arrays; NaN for zero rows."""
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    norm_x, norm_y = np.linalg.norm(x64, axis=1), np.linalg.norm(y64, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.where(
            (norm_x > 0) & (norm_y > 0),
            (x64 * y64).sum(axis=1) / (norm_x * norm_y),
            np.nan,
        )
        rel = np.where(norm_y > 0, np.linalg.norm(x64 - y64, axis=1) / norm_y, np.nan)
    return cosine, rel
