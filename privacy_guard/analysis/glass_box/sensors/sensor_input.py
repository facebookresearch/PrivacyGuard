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

"""``privacyguard.forward_sensors/v1``: compact forward-pass sensor input.

Captures scalar confidence/uncertainty metrics, multi-layer logit-lens
trajectory summaries, residual-stream geometry, and optional metadata features
per prompt or early-turn prefix (``turn_index >= 0``). Raw activation vectors
and full-vocabulary logit tensors are excluded, and raw prompt text is omitted
from serialized records by default so receipts stay lightweight and export-safe.
"""

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from privacy_guard.analysis.base_analysis_input import BaseAnalysisInput
from privacy_guard.analysis.glass_box.activation_input import ModelRef

SCHEMA_VERSION = "privacyguard.forward_sensors/v1"


@dataclass(frozen=True)
class SensorRow:
    """Compact white-box forward-pass sensor record for one prompt or turn prefix.

    ``readout_position`` counts from the end of the sequence (negative integer,
    e.g. ``-1`` for the final token).
    """

    example_id: str
    turn_index: int
    prompt_tokens: int
    readout_position: int
    sensors: dict[str, float]
    latency_ms: float | None = None
    prompt_sha256: str = ""
    prompt_text: str = ""
    metadata_features: dict[str, float] = field(default_factory=dict)
    top_token_ids: tuple[int, ...] = ()
    top_token_probs: tuple[float, ...] = ()

    def to_record(self, *, include_prompt_text: bool = False) -> dict[str, Any]:
        record: dict[str, Any] = {
            "example_id": self.example_id,
            "turn_index": self.turn_index,
            "prompt_tokens": self.prompt_tokens,
            "readout_position": self.readout_position,
            "sensors": dict(self.sensors),
            "latency_ms": self.latency_ms,
            "prompt_sha256": self.prompt_sha256,
            "metadata_features": dict(self.metadata_features),
            "top_token_ids": list(self.top_token_ids),
            "top_token_probs": list(self.top_token_probs),
        }
        if include_prompt_text:
            record["prompt_text"] = self.prompt_text
        return record

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "SensorRow":
        return cls(
            example_id=str(record["example_id"]),
            turn_index=int(record["turn_index"]),
            prompt_tokens=int(record["prompt_tokens"]),
            readout_position=int(record["readout_position"]),
            sensors={str(k): float(v) for k, v in record["sensors"].items()},
            latency_ms=(
                None
                if record.get("latency_ms") is None
                else float(record["latency_ms"])
            ),
            prompt_sha256=str(record.get("prompt_sha256") or ""),
            prompt_text=str(record.get("prompt_text") or ""),
            metadata_features={
                str(k): float(v)
                for k, v in (record.get("metadata_features") or {}).items()
            },
            top_token_ids=tuple(int(t) for t in (record.get("top_token_ids") or ())),
            top_token_probs=tuple(
                float(p) for p in (record.get("top_token_probs") or ())
            ),
        )


def _rows_to_dataframe(rows: Sequence[SensorRow]) -> pd.DataFrame:
    flat_records = []
    for row in rows:
        item: dict[str, Any] = {
            "example_id": row.example_id,
            "turn_index": row.turn_index,
            "prompt_tokens": row.prompt_tokens,
            "readout_position": row.readout_position,
            "latency_ms": row.latency_ms,
        }
        for name, value in row.sensors.items():
            item[f"sensor.{name}"] = value
        for name, value in row.metadata_features.items():
            item[f"meta.{name}"] = value
        flat_records.append(item)
    return pd.DataFrame(flat_records)


def _validate_row(
    row: SensorRow,
    expected_sensors: set[str],
    seen_keys: set[tuple[str, int]],
) -> None:
    key = (row.example_id, row.turn_index)
    if key in seen_keys:
        raise ValueError(f"duplicate (example_id, turn_index)={key}")
    seen_keys.add(key)
    if row.turn_index < 0:
        raise ValueError(f"turn_index must be >= 0, got {row.turn_index} at {key}")
    if row.prompt_tokens < 1:
        raise ValueError(
            f"prompt_tokens must be >= 1, got {row.prompt_tokens} at {key}"
        )
    if row.readout_position >= 0:
        raise ValueError(
            f"readout_position must be negative (end-relative), got {row.readout_position} at {key}"
        )
    if row.latency_ms is not None and (
        not math.isfinite(row.latency_ms) or row.latency_ms < 0.0
    ):
        raise ValueError(f"invalid latency_ms={row.latency_ms} at {key}")
    if set(row.sensors) != expected_sensors:
        raise ValueError(f"row {key} sensor keys differ from first row")
    if any(not math.isfinite(val) for val in row.sensors.values()):
        raise ValueError(f"non-finite sensor value at {key}")
    if any(not math.isfinite(val) for val in row.metadata_features.values()):
        raise ValueError(f"non-finite metadata value at {key}")
    if len(row.top_token_ids) != len(row.top_token_probs):
        raise ValueError(f"top_token_ids/probs length mismatch at {key}")
    if any(not (math.isfinite(p) and 0.0 <= p <= 1.0) for p in row.top_token_probs):
        raise ValueError(f"invalid top_token_probs at {key}")


class ForwardSensorInput(BaseAnalysisInput):
    """Standardized input holding forward-pass sensors across prompts and turn prefixes."""

    def __init__(
        self,
        *,
        model: ModelRef,
        layer_ids: Sequence[int],
        rows: Sequence[SensorRow],
        receipt: Mapping[str, Any],
    ) -> None:
        self.model = model
        self.layer_ids: tuple[int, ...] = tuple(layer_ids)
        self.rows: tuple[SensorRow, ...] = tuple(rows)
        self.receipt: dict[str, Any] = copy.deepcopy(dict(receipt))
        self.validate()
        super().__init__(
            df_train_user=_rows_to_dataframe(self.rows),
            df_test_user=pd.DataFrame(),
        )

    def validate(self) -> None:
        if not self.rows:
            raise ValueError("ForwardSensorInput requires at least one SensorRow")
        ids = list(self.layer_ids)
        if not ids or ids != sorted(set(ids)):
            raise ValueError(f"layer_ids must be non-empty ascending unique, got {ids}")
        if ids[0] < 0 or ids[-1] > self.model.num_layers:
            raise ValueError(f"layer_ids {ids} outside [0, {self.model.num_layers}]")
        expected_sensors = set(self.rows[0].sensors)
        if not expected_sensors:
            raise ValueError("each SensorRow must contain at least one sensor scalar")
        seen_keys: set[tuple[str, int]] = set()
        for row in self.rows:
            _validate_row(row, expected_sensors, seen_keys)
        json.dumps(self.receipt, allow_nan=False)

    @property
    def sensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.rows[0].sensors))

    def feature_matrix(
        self, sensor_names: Sequence[str] | None = None
    ) -> tuple[np.ndarray, list[str]]:
        """Return ``([n_rows, n_features], feature_names)`` float64 matrix."""
        names = list(self.sensor_names if sensor_names is None else sensor_names)
        if not names:
            raise ValueError("sensor_names must be non-empty")
        matrix = np.asarray(
            [[row.sensors[name] for name in names] for row in self.rows],
            dtype=np.float64,
        )
        return matrix, names

    def metadata_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Return ``([n_rows, n_meta], meta_names)`` for shared metadata keys."""
        shared = sorted(
            set.intersection(*(set(r.metadata_features) for r in self.rows))
        )
        if not shared:
            return np.zeros((len(self.rows), 0), dtype=np.float64), []
        matrix = np.asarray(
            [[row.metadata_features[k] for k in shared] for row in self.rows],
            dtype=np.float64,
        )
        return matrix, shared

    def to_dict(self, *, include_prompt_text: bool = False) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "model": asdict(self.model),
            "layer_ids": list(self.layer_ids),
            "rows": [
                row.to_record(include_prompt_text=include_prompt_text)
                for row in self.rows
            ],
            "receipt": copy.deepcopy(self.receipt),
        }

    def save(self, path: str, *, include_prompt_text: bool = False) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                self.to_dict(include_prompt_text=include_prompt_text),
                handle,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

    @classmethod
    def load(cls, path: str) -> "ForwardSensorInput":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("schema") != SCHEMA_VERSION:
            raise ValueError(f"{path} is not {SCHEMA_VERSION}")
        return cls(
            model=ModelRef(**payload["model"]),
            layer_ids=payload["layer_ids"],
            rows=[SensorRow.from_record(r) for r in payload["rows"]],
            receipt=payload["receipt"],
        )
