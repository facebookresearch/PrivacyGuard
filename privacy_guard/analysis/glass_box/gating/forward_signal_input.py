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

"""Standardized input for scalar forward-pass white-box sensor readouts.

``privacyguard.forward_signals/v1`` holds one scalar feature vector per item
(e.g., next-token entropy, top-1/top-2 margin, top-k probability mass,
layer-wise logit-lens divergence, linear probe or Jacobian-lens scalar
projections) together with optional latency, memory, rollout cost, and binary
outcome labels. Only scalar sensor values are stored; no raw residual tensors
or full-vocabulary arrays leave the caller.
"""

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from privacy_guard.analysis.base_analysis_input import BaseAnalysisInput

SCHEMA_VERSION = "privacyguard.forward_signals/v1"


@dataclass(frozen=True)
class SignalRow:
    """Per-item metadata and optional outcome/cost annotations."""

    item_id: str
    prompt_tokens: int
    latency_ms: float | None = None
    peak_vram_gib: float | None = None
    outcome: int | None = None
    rollout_cost: float = 1.0
    group: str = ""


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _validate_row(row: SignalRow) -> None:
    if not isinstance(row, SignalRow):
        raise ValueError(f"expected SignalRow, got {type(row).__name__}")
    if not isinstance(row.item_id, str) or not row.item_id:
        raise ValueError("row item_id must be a non-empty string")
    if not _is_int(row.prompt_tokens) or row.prompt_tokens < 0:
        raise ValueError(f"prompt_tokens must be an int >= 0 for {row.item_id}")
    if row.outcome is not None and (
        not _is_int(row.outcome) or row.outcome not in (0, 1)
    ):
        raise ValueError(f"outcome must be None, 0, or 1 for {row.item_id}")
    if (
        not _is_real(row.rollout_cost)
        or not np.isfinite(row.rollout_cost)
        or row.rollout_cost <= 0
    ):
        raise ValueError(f"rollout_cost must be finite > 0 for {row.item_id}")
    if row.latency_ms is not None and (
        not _is_real(row.latency_ms)
        or not np.isfinite(row.latency_ms)
        or row.latency_ms < 0
    ):
        raise ValueError(f"latency_ms must be finite >= 0 for {row.item_id}")
    if row.peak_vram_gib is not None and (
        not _is_real(row.peak_vram_gib)
        or not np.isfinite(row.peak_vram_gib)
        or row.peak_vram_gib < 0
    ):
        raise ValueError(f"peak_vram_gib must be finite >= 0 for {row.item_id}")
    if not isinstance(row.group, str):
        raise ValueError(f"group must be a string for {row.item_id}")


class ForwardSignalInput(BaseAnalysisInput):
    """Scalar forward-pass sensor matrix ``[n_items, n_sensors]`` for gating analysis.

    ``df_train_user`` stores per-item metadata rows and ``df_test_user`` is
    empty; callers comparing train/calibration and evaluation sets pass
    separate ``ForwardSignalInput`` instances or call :meth:`subset`.
    """

    def __init__(
        self,
        *,
        model_id: str,
        model_revision: str,
        sensor_names: Sequence[str],
        rows: Sequence[SignalRow],
        signals: np.ndarray,
        receipt: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_id: str = model_id
        self.model_revision: str = model_revision
        self.sensor_names: tuple[str, ...] = tuple(sensor_names)
        self.rows: tuple[SignalRow, ...] = tuple(rows)
        try:
            self.signals: np.ndarray = np.asarray(signals, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"signals must be convertible to float64: {exc}") from exc
        self.receipt: dict[str, Any] = copy.deepcopy(dict(receipt or {}))
        self.validate()
        super().__init__(
            df_train_user=pd.DataFrame([asdict(row) for row in self.rows]),
            df_test_user=pd.DataFrame(),
        )

    def validate(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.model_revision, str) or not self.model_revision:
            raise ValueError("model_revision must be a non-empty string")
        if not self.sensor_names or any(
            not isinstance(name, str) or not name for name in self.sensor_names
        ):
            raise ValueError("sensor_names must be non-empty strings")
        if len(set(self.sensor_names)) != len(self.sensor_names):
            raise ValueError("sensor_names must be unique")
        if not self.rows:
            raise ValueError("rows must be non-empty")
        for row in self.rows:
            _validate_row(row)
        item_ids = [row.item_id for row in self.rows]
        if len(set(item_ids)) != len(item_ids):
            raise ValueError("row item_id values must be unique")
        expected = (len(self.rows), len(self.sensor_names))
        if self.signals.shape != expected:
            raise ValueError(f"signals shape {self.signals.shape}, expected {expected}")
        if not np.isfinite(self.signals).all():
            raise ValueError("signals contain NaN or inf")
        try:
            json.dumps(self.to_dict())
        except TypeError as exc:
            raise ValueError(f"input must be JSON-serializable: {exc}") from exc

    def column(self, sensor_name: str) -> np.ndarray:
        """Return ``[n_items]`` float64 values for one named sensor."""
        return self.signals[:, self.sensor_names.index(sensor_name)]

    def columns(self, sensor_names: Sequence[str]) -> np.ndarray:
        """Return ``[n_items, k]`` float64 matrix for the requested sensors."""
        indices = [self.sensor_names.index(name) for name in sensor_names]
        return self.signals[:, indices]

    def outcomes(self) -> np.ndarray | None:
        """Return ``[n_items]`` binary int array when all rows carry outcomes."""
        if any(row.outcome is None for row in self.rows):
            return None
        return np.asarray([int(row.outcome or 0) for row in self.rows], dtype=np.int64)

    def subset(self, indices: Sequence[int]) -> "ForwardSignalInput":
        """Create a new input containing only the selected row indices."""
        idx = list(indices)
        if not idx:
            raise ValueError("subset indices must be non-empty")
        return ForwardSignalInput(
            model_id=self.model_id,
            model_revision=self.model_revision,
            sensor_names=self.sensor_names,
            rows=[self.rows[i] for i in idx],
            signals=self.signals[idx].copy(),
            receipt=self.receipt,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "sensor_names": list(self.sensor_names),
            "rows": [asdict(row) for row in self.rows],
            "signals": self.signals.tolist(),
            "receipt": copy.deepcopy(self.receipt),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ForwardSignalInput":
        if payload.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"expected schema {SCHEMA_VERSION!r}")
        model_id = payload.get("model_id")
        model_revision = payload.get("model_revision")
        if not isinstance(model_id, str) or not isinstance(model_revision, str):
            raise ValueError("model_id and model_revision must be strings")
        raw_rows = payload.get("rows")
        if not isinstance(raw_rows, list):
            raise ValueError("rows must be a list of row mappings")
        rows: list[SignalRow] = []
        for row in raw_rows:
            if not isinstance(row, Mapping):
                raise ValueError("each row entry must be a mapping")
            try:
                rows.append(SignalRow(**row))
            except TypeError as exc:
                raise ValueError(f"invalid SignalRow entry: {exc}") from exc
        raw_sensors = payload.get("sensor_names")
        if not isinstance(raw_sensors, list):
            raise ValueError("sensor_names must be a list")
        if "signals" not in payload:
            raise ValueError("signals field is required")
        raw_receipt = payload.get("receipt")
        if raw_receipt is not None and not isinstance(raw_receipt, Mapping):
            raise ValueError("receipt must be a mapping")
        try:
            signals_arr = np.asarray(payload["signals"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"signals must be numeric: {exc}") from exc
        return cls(
            model_id=model_id,
            model_revision=model_revision,
            sensor_names=list(raw_sensors),
            rows=rows,
            signals=signals_arr,
            receipt=dict(raw_receipt or {}),
        )

    def save(self, path: str) -> None:
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "ForwardSignalInput":
        with open(path) as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)
