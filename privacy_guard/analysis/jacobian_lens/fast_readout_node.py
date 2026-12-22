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

"""Analysis input and node for pure-forward-pass Jacobian-lens scalar readouts.

Wraps one or more ``FastReadoutSummary`` payloads produced by
:func:`lens_readout.fast_position_readout` into PrivacyGuard's standard
``BaseAnalysisInput`` / ``BaseAnalysisNode`` / ``BaseAnalysisOutput`` contract.
Only scalar summary metrics enter this module; raw activations, residual
vectors, and full-vocabulary logit arrays are rejected.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
from privacy_guard.analysis.base_analysis_input import BaseAnalysisInput
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.jacobian_lens.lens_readout import (
    FastReadoutSummary,
    PositionReadoutMetrics,
    PrefixDeltaMetrics,
)
from privacy_guard.analysis.jacobian_lens.preview_schema import FORBIDDEN_KEYS


METRIC_COLUMNS: tuple[str, ...] = (
    "summary_index",
    "batch_index",
    "method",
    "layer",
    "position_index",
    "position_label",
    "entropy_nats",
    "top1_token_id",
    "top1_prob",
    "logit_margin",
    "prob_margin",
    "topk_mass",
    "residual_norm",
    "kl_to_final_nats",
    "top1_agrees_with_final",
)

_METRIC_DTYPES: dict[str, str] = {
    "summary_index": "int64",
    "batch_index": "int64",
    "method": "string",
    "layer": "int64",
    "position_index": "int64",
    "position_label": "string",
    "entropy_nats": "float64",
    "top1_token_id": "int64",
    "top1_prob": "float64",
    "logit_margin": "float64",
    "prob_margin": "float64",
    "topk_mass": "float64",
    "residual_norm": "float64",
    "kl_to_final_nats": "float64",
    "top1_agrees_with_final": "boolean",
}

DELTA_COLUMNS: tuple[str, ...] = (
    "summary_index",
    "batch_index",
    "method",
    "layer",
    "src_position_index",
    "dst_position_index",
    "src_label",
    "dst_label",
    "entropy_delta_nats",
    "logit_margin_delta",
    "prob_margin_delta",
    "topk_mass_delta",
    "kl_to_final_delta_nats",
    "residual_norm_ratio",
    "top1_changed",
)

_DELTA_DTYPES: dict[str, str] = {
    "summary_index": "int64",
    "batch_index": "int64",
    "method": "string",
    "layer": "int64",
    "src_position_index": "int64",
    "dst_position_index": "int64",
    "src_label": "string",
    "dst_label": "string",
    "entropy_delta_nats": "float64",
    "logit_margin_delta": "float64",
    "prob_margin_delta": "float64",
    "topk_mass_delta": "float64",
    "kl_to_final_delta_nats": "float64",
    "residual_norm_ratio": "float64",
    "top1_changed": "bool",
}


def _check_no_forbidden_keys(value: Any, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_str = str(key)
            if key_str.lower() in FORBIDDEN_KEYS:
                raise ValueError(
                    f"forbidden tensor-like key {key_str!r} at {path or '/'}"
                )
            _check_no_forbidden_keys(child, f"{path}/{key_str}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for idx, child in enumerate(value):
            _check_no_forbidden_keys(child, f"{path}/{idx}")


def _require_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty str, got {value!r}")
    return value


def _parse_metric_row(row: Any) -> PositionReadoutMetrics:
    if not isinstance(row, Mapping):
        raise ValueError("each metrics entry must be a mapping")
    kl_raw = row.get("kl_to_final_nats")
    agree_raw = row.get("top1_agrees_with_final")
    if agree_raw is not None and not isinstance(agree_raw, bool):
        raise ValueError("top1_agrees_with_final must be bool or None")
    return PositionReadoutMetrics(
        batch_index=_require_int("batch_index", row.get("batch_index")),
        method=_require_str("method", row.get("method")),
        layer=_require_int("layer", row.get("layer")),
        position_index=_require_int("position_index", row.get("position_index")),
        position_label=_require_str("position_label", row.get("position_label")),
        entropy_nats=_require_finite("entropy_nats", row.get("entropy_nats")),
        top1_token_id=_require_int("top1_token_id", row.get("top1_token_id")),
        top1_prob=_require_finite("top1_prob", row.get("top1_prob")),
        logit_margin=_require_finite("logit_margin", row.get("logit_margin")),
        prob_margin=_require_finite("prob_margin", row.get("prob_margin")),
        topk_mass=_require_finite("topk_mass", row.get("topk_mass")),
        residual_norm=_require_finite("residual_norm", row.get("residual_norm")),
        kl_to_final_nats=(
            None if kl_raw is None else _require_finite("kl_to_final_nats", kl_raw)
        ),
        top1_agrees_with_final=agree_raw,
    )


def _parse_gain_row(row: Any) -> dict[str, Any]:
    if not isinstance(row, Mapping):
        raise ValueError("each jlens_kl_gains entry must be a mapping")
    return {
        "batch_index": _require_int("batch_index", row.get("batch_index")),
        "layer": _require_int("layer", row.get("layer")),
        "position_index": _require_int("position_index", row.get("position_index")),
        "position_label": _require_str("position_label", row.get("position_label")),
        "logit_lens_kl_nats": _require_finite(
            "logit_lens_kl_nats", row.get("logit_lens_kl_nats")
        ),
        "jlens_kl_nats": _require_finite("jlens_kl_nats", row.get("jlens_kl_nats")),
        "kl_gain_nats": _require_finite("kl_gain_nats", row.get("kl_gain_nats")),
    }


def _parse_delta_row(row: Any) -> PrefixDeltaMetrics:
    if not isinstance(row, Mapping):
        raise ValueError("each prefix_deltas entry must be a mapping")
    kl_delta_raw = row.get("kl_to_final_delta_nats")
    ratio_raw = row.get("residual_norm_ratio")
    top1_changed = row.get("top1_changed")
    if not isinstance(top1_changed, bool):
        raise ValueError("top1_changed must be a bool")
    return PrefixDeltaMetrics(
        batch_index=_require_int("batch_index", row.get("batch_index")),
        method=_require_str("method", row.get("method")),
        layer=_require_int("layer", row.get("layer")),
        src_position_index=_require_int(
            "src_position_index", row.get("src_position_index")
        ),
        dst_position_index=_require_int(
            "dst_position_index", row.get("dst_position_index")
        ),
        src_label=_require_str("src_label", row.get("src_label")),
        dst_label=_require_str("dst_label", row.get("dst_label")),
        entropy_delta_nats=_require_finite(
            "entropy_delta_nats", row.get("entropy_delta_nats")
        ),
        logit_margin_delta=_require_finite(
            "logit_margin_delta", row.get("logit_margin_delta")
        ),
        prob_margin_delta=_require_finite(
            "prob_margin_delta", row.get("prob_margin_delta")
        ),
        topk_mass_delta=_require_finite("topk_mass_delta", row.get("topk_mass_delta")),
        kl_to_final_delta_nats=(
            None
            if kl_delta_raw is None
            else _require_finite("kl_to_final_delta_nats", kl_delta_raw)
        ),
        residual_norm_ratio=(
            None
            if ratio_raw is None
            else _require_finite("residual_norm_ratio", ratio_raw)
        ),
        top1_changed=top1_changed,
    )


def _require_sequence(name: str, value: Any) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence")
    return value


def _summary_from_mapping(payload: Any) -> FastReadoutSummary:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"each summary must be a FastReadoutSummary or mapping, got {type(payload).__name__}"
        )
    _check_no_forbidden_keys(payload)
    top_k = _require_int("top_k", payload.get("top_k"))
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    metrics = tuple(
        _parse_metric_row(row)
        for row in _require_sequence("metrics", payload.get("metrics"))
    )
    gains = tuple(
        _parse_gain_row(row)
        for row in _require_sequence(
            "jlens_kl_gains", payload.get("jlens_kl_gains", ())
        )
    )
    deltas = tuple(
        _parse_delta_row(row)
        for row in _require_sequence("prefix_deltas", payload.get("prefix_deltas", ()))
    )
    return FastReadoutSummary(
        top_k=top_k,
        metrics=metrics,
        jlens_kl_gains=gains,
        prefix_deltas=deltas,
    )


def _coerce_summaries(
    summaries: FastReadoutSummary
    | Mapping[str, Any]
    | Sequence[FastReadoutSummary | Mapping[str, Any]],
) -> tuple[FastReadoutSummary, ...]:
    if isinstance(summaries, (str, bytes, bytearray)):
        raise ValueError("summaries must be a FastReadoutSummary, mapping, or sequence")
    if isinstance(summaries, (FastReadoutSummary, Mapping)):
        items: list[Any] = [summaries]
    elif isinstance(summaries, Sequence):
        items = list(summaries)
    else:
        raise ValueError(
            f"summaries must be a FastReadoutSummary, mapping, or sequence, "
            f"got {type(summaries).__name__}"
        )
    if not items:
        raise ValueError("summaries must be non-empty")
    coerced = tuple(
        _summary_from_mapping(
            item.to_dict() if isinstance(item, FastReadoutSummary) else item
        )
        for item in items
    )
    if not any(s.metrics for s in coerced):
        raise ValueError("summaries contain no position readout metrics")
    return coerced


def _typed_dataframe(
    rows: list[tuple[Any, ...]],
    columns: Sequence[str],
    dtypes: Mapping[str, str],
) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=list(columns))
    for col, dtype in dtypes.items():
        df[col] = df[col].astype(dtype)
    return df


def _metrics_dataframe(summaries: Sequence[FastReadoutSummary]) -> pd.DataFrame:
    rows = [
        (
            s_idx,
            m.batch_index,
            m.method,
            m.layer,
            m.position_index,
            m.position_label,
            m.entropy_nats,
            m.top1_token_id,
            m.top1_prob,
            m.logit_margin,
            m.prob_margin,
            m.topk_mass,
            m.residual_norm,
            m.kl_to_final_nats,
            m.top1_agrees_with_final,
        )
        for s_idx, summary in enumerate(summaries)
        for m in summary.metrics
    ]
    return _typed_dataframe(rows, METRIC_COLUMNS, _METRIC_DTYPES)


def _deltas_dataframe(summaries: Sequence[FastReadoutSummary]) -> pd.DataFrame:
    rows = [
        (
            s_idx,
            d.batch_index,
            d.method,
            d.layer,
            d.src_position_index,
            d.dst_position_index,
            d.src_label,
            d.dst_label,
            d.entropy_delta_nats,
            d.logit_margin_delta,
            d.prob_margin_delta,
            d.topk_mass_delta,
            d.kl_to_final_delta_nats,
            d.residual_norm_ratio,
            d.top1_changed,
        )
        for s_idx, summary in enumerate(summaries)
        for d in summary.prefix_deltas
    ]
    return _typed_dataframe(rows, DELTA_COLUMNS, _DELTA_DTYPES)


class FastJacobianReadoutInput(BaseAnalysisInput):
    """Input for ``FastJacobianReadoutNode``: validated ``FastReadoutSummary`` objects.

    ``df_train_user`` stores one row per scalar readout cell across all supplied
    summaries; ``df_test_user`` is empty.
    """

    def __init__(
        self,
        summaries: FastReadoutSummary
        | Mapping[str, Any]
        | Sequence[FastReadoutSummary | Mapping[str, Any]],
    ) -> None:
        self._summaries: tuple[FastReadoutSummary, ...] = _coerce_summaries(summaries)
        self._deltas_df: pd.DataFrame = _deltas_dataframe(self._summaries)
        super().__init__(
            df_train_user=_metrics_dataframe(self._summaries),
            df_test_user=pd.DataFrame(),
        )

    @property
    def summaries(self) -> tuple[FastReadoutSummary, ...]:
        return self._summaries

    @property
    def metrics_table(self) -> pd.DataFrame:
        return self._df_train_user

    @property
    def deltas_table(self) -> pd.DataFrame:
        return self._deltas_df


def _set_unique(target: dict[str, float], key: str, value: float) -> None:
    if key in target:
        raise ValueError(f"flat_metrics key collision on {key!r}")
    target[key] = value


@dataclass
class FastJacobianReadoutOutput(BaseAnalysisOutput):
    """Aggregated forward-pass readout summary across layers and positions."""

    num_summaries: int
    num_metric_rows: int
    num_delta_rows: int
    methods: list[str]
    layers: list[int]
    position_labels: list[str]
    per_layer_summary: list[dict[str, Any]]
    jlens_gain_summary: list[dict[str, Any]]
    prefix_delta_summary: list[dict[str, Any]]
    jlens_mean_kl_gain_nats: float | None
    jlens_best_layer: int | None
    jlens_best_kl_gain_nats: float | None

    def flat_metrics(self) -> dict[str, float]:
        """Flat scalar dictionary suitable for experiment tracking and tuning."""
        out: dict[str, float] = {
            "num_summaries": float(self.num_summaries),
            "num_metric_rows": float(self.num_metric_rows),
            "num_delta_rows": float(self.num_delta_rows),
        }
        if self.jlens_mean_kl_gain_nats is not None:
            _set_unique(out, "jlens_mean_kl_gain_nats", self.jlens_mean_kl_gain_nats)
        if self.jlens_best_kl_gain_nats is not None:
            _set_unique(out, "jlens_best_kl_gain_nats", self.jlens_best_kl_gain_nats)
        for row in self.per_layer_summary:
            prefix = f"{row['method']}_L{row['layer']}_{row['position_label']}"
            _set_unique(out, f"{prefix}_entropy_nats", float(row["mean_entropy_nats"]))
            _set_unique(out, f"{prefix}_logit_margin", float(row["mean_logit_margin"]))
            _set_unique(out, f"{prefix}_topk_mass", float(row["mean_topk_mass"]))
            if row["mean_kl_to_final_nats"] is not None:
                _set_unique(
                    out,
                    f"{prefix}_kl_to_final_nats",
                    float(row["mean_kl_to_final_nats"]),
                )
        for row in self.prefix_delta_summary:
            prefix = (
                f"delta_{row['method']}_L{row['layer']}_"
                f"{row['src_label']}_to_{row['dst_label']}"
            )
            _set_unique(
                out,
                f"{prefix}_entropy_delta_nats",
                float(row["mean_entropy_delta_nats"]),
            )
            _set_unique(
                out,
                f"{prefix}_logit_margin_delta",
                float(row["mean_logit_margin_delta"]),
            )
            _set_unique(out, f"{prefix}_top1_flip_rate", float(row["top1_flip_rate"]))
        return out


def _mean(values: Sequence[float]) -> float:
    n = len(values)
    return math.fsum(v / n for v in values)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return None if not present else _mean(present)


def _is_target_identity_gain(gain_row: Mapping[str, Any]) -> bool:
    return (
        float(gain_row["logit_lens_kl_nats"]) == 0.0
        and float(gain_row["jlens_kl_nats"]) == 0.0
    )


class FastJacobianReadoutNode(BaseAnalysisNode):
    """Aggregate pure-forward-pass J-lens and logit-lens scalar readouts."""

    def __init__(self, analysis_input: FastJacobianReadoutInput) -> None:
        super().__init__(analysis_input=analysis_input)
        self._readout_input: FastJacobianReadoutInput = analysis_input

    def run_analysis(self) -> FastJacobianReadoutOutput:
        summaries = self._readout_input.summaries
        all_metrics = [m for s in summaries for m in s.metrics]
        all_gains = [g for s in summaries for g in s.jlens_kl_gains]
        all_deltas = [d for s in summaries for d in s.prefix_deltas]

        grouped_metrics: dict[tuple[str, int, str], list[PositionReadoutMetrics]] = (
            defaultdict(list)
        )
        for m in all_metrics:
            grouped_metrics[(m.method, m.layer, m.position_label)].append(m)
        per_layer: list[dict[str, Any]] = []
        for method, layer, pos_label in sorted(grouped_metrics):
            bucket = grouped_metrics[(method, layer, pos_label)]
            agrees = [
                1.0 if m.top1_agrees_with_final else 0.0
                for m in bucket
                if m.top1_agrees_with_final is not None
            ]
            per_layer.append(
                {
                    "method": method,
                    "layer": layer,
                    "position_label": pos_label,
                    "count": len(bucket),
                    "mean_entropy_nats": _mean([m.entropy_nats for m in bucket]),
                    "mean_top1_prob": _mean([m.top1_prob for m in bucket]),
                    "mean_logit_margin": _mean([m.logit_margin for m in bucket]),
                    "mean_prob_margin": _mean([m.prob_margin for m in bucket]),
                    "mean_topk_mass": _mean([m.topk_mass for m in bucket]),
                    "mean_residual_norm": _mean([m.residual_norm for m in bucket]),
                    "mean_kl_to_final_nats": _mean_or_none(
                        [m.kl_to_final_nats for m in bucket]
                    ),
                    "top1_agreement_rate": _mean(agrees) if agrees else None,
                }
            )

        grouped_gains: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
        for g in all_gains:
            grouped_gains[(int(g["layer"]), str(g["position_label"]))].append(g)
        gain_summary: list[dict[str, Any]] = []
        for layer, pos_label in sorted(grouped_gains):
            bucket = grouped_gains[(layer, pos_label)]
            gain_summary.append(
                {
                    "layer": layer,
                    "position_label": pos_label,
                    "count": len(bucket),
                    "mean_logit_lens_kl_nats": _mean(
                        [float(g["logit_lens_kl_nats"]) for g in bucket]
                    ),
                    "mean_jlens_kl_nats": _mean(
                        [float(g["jlens_kl_nats"]) for g in bucket]
                    ),
                    "mean_kl_gain_nats": _mean(
                        [float(g["kl_gain_nats"]) for g in bucket]
                    ),
                }
            )

        # Exclude tautological target-layer identity rows (0.0/0.0 KL) from
        # headline mean/best gain whenever non-target fitted layers exist.
        non_identity_gains = [g for g in all_gains if not _is_target_identity_gain(g)]
        scored_gains = non_identity_gains or all_gains
        mean_kl_gain: float | None = None
        best_layer: int | None = None
        best_kl_gain: float | None = None
        if scored_gains:
            mean_kl_gain = _mean([float(g["kl_gain_nats"]) for g in scored_gains])
            scored_by_layer: dict[int, list[float]] = defaultdict(list)
            for g in scored_gains:
                scored_by_layer[int(g["layer"])].append(float(g["kl_gain_nats"]))
            best_layer, best_kl_gain = max(
                ((layer, _mean(vals)) for layer, vals in scored_by_layer.items()),
                key=lambda item: (item[1], -item[0]),
            )

        grouped_deltas: dict[tuple[str, int, str, str], list[PrefixDeltaMetrics]] = (
            defaultdict(list)
        )
        for d in all_deltas:
            grouped_deltas[(d.method, d.layer, d.src_label, d.dst_label)].append(d)
        delta_summary: list[dict[str, Any]] = []
        for method, layer, src_label, dst_label in sorted(grouped_deltas):
            bucket = grouped_deltas[(method, layer, src_label, dst_label)]
            delta_summary.append(
                {
                    "method": method,
                    "layer": layer,
                    "src_label": src_label,
                    "dst_label": dst_label,
                    "count": len(bucket),
                    "mean_entropy_delta_nats": _mean(
                        [d.entropy_delta_nats for d in bucket]
                    ),
                    "mean_logit_margin_delta": _mean(
                        [d.logit_margin_delta for d in bucket]
                    ),
                    "mean_prob_margin_delta": _mean(
                        [d.prob_margin_delta for d in bucket]
                    ),
                    "mean_topk_mass_delta": _mean([d.topk_mass_delta for d in bucket]),
                    "mean_kl_to_final_delta_nats": _mean_or_none(
                        [d.kl_to_final_delta_nats for d in bucket]
                    ),
                    "mean_residual_norm_ratio": _mean_or_none(
                        [d.residual_norm_ratio for d in bucket]
                    ),
                    "top1_flip_rate": _mean(
                        [1.0 if d.top1_changed else 0.0 for d in bucket]
                    ),
                }
            )

        return FastJacobianReadoutOutput(
            num_summaries=len(summaries),
            num_metric_rows=len(all_metrics),
            num_delta_rows=len(all_deltas),
            methods=sorted({m.method for m in all_metrics}),
            layers=sorted({m.layer for m in all_metrics}),
            position_labels=sorted({m.position_label for m in all_metrics}),
            per_layer_summary=per_layer,
            jlens_gain_summary=gain_summary,
            prefix_delta_summary=delta_summary,
            jlens_mean_kl_gain_nats=mean_kl_gain,
            jlens_best_layer=best_layer,
            jlens_best_kl_gain_nats=best_kl_gain,
        )

    def compute_outputs(self) -> dict[str, Any]:
        return self.run_analysis().to_dict()
