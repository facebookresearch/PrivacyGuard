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

"""PrivacyGuard analysis node for fast forward-pass confidence and trajectory sensors.

``ForwardSensorAnalysisNode`` consumes a ``ForwardSensorInput`` and reports:

* Per-sensor cohort distributions (mean, std, p10, p50, p90).
* On-policy prefix-shift summaries when both prefill (``turn_index == 0``) and
  early-turn prefixes (``turn_index > 0``) exist for the same ``example_id``.
* Optional per-sensor univariate predictive ranking (AUROC and Spearman
  correlation) against binary outcome targets (such as ``too_easy``,
  ``unsolvable``, or ``solvable``), paired with a strict group-stratified
  out-of-fold TF-IDF + metadata text-baseline gate keyed by ``example_id``.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.sensors.confidence_sensors import (
    compute_prefix_shift,
)
from privacy_guard.analysis.glass_box.sensors.sensor_input import (
    ForwardSensorInput,
    SensorRow,
)
from privacy_guard.analysis.glass_box.sensors.text_baseline import (
    average_ranks,
    BaselineGateReport,
    run_text_baseline_gate,
)


@dataclass(frozen=True)
class SensorDistribution:
    mean: float
    std: float
    p10: float
    p50: float
    p90: float


@dataclass(frozen=True)
class SensorRankingEntry:
    sensor_name: str
    auroc: float
    abs_auroc_edge: float
    spearman: float


@dataclass
class ForwardSensorAnalysisOutput(BaseAnalysisOutput):
    model_id: str
    model_revision: str
    layer_ids: list[int]
    n_rows: int
    turns_present: list[int]
    sensor_distributions: dict[str, SensorDistribution]
    prefix_shift_distributions: dict[str, SensorDistribution] = field(
        default_factory=dict
    )
    prefix_shift_pairs: int = 0
    sensor_rankings: dict[str, list[SensorRankingEntry]] = field(default_factory=dict)
    baseline_gates: dict[str, BaselineGateReport] = field(default_factory=dict)
    skipped_targets: dict[str, str] = field(default_factory=dict)
    mean_latency_ms: float | None = None


def _distribution(values: Sequence[float]) -> SensorDistribution:
    arr = np.asarray(values, dtype=np.float64)
    return SensorDistribution(
        mean=float(np.mean(arr)),
        std=float(np.std(arr)),
        p10=float(np.percentile(arr, 10)),
        p50=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)),
    )


def _pearson_on_ranks(rx: np.ndarray, ry_centered: np.ndarray, ry_norm: float) -> float:
    if rx.size < 2 or ry_norm <= 0.0:
        return 0.0
    rx_c = rx - rx.mean()
    rx_norm = float(np.linalg.norm(rx_c))
    return float((rx_c @ ry_centered) / (rx_norm * ry_norm)) if rx_norm > 0.0 else 0.0


def _prefix_shifts(
    rows: Sequence[SensorRow],
) -> tuple[int, dict[str, SensorDistribution]]:
    prefill = {r.example_id: r for r in rows if r.turn_index == 0}
    collected: dict[str, list[float]] = {}
    pairs = 0
    for row in rows:
        if row.turn_index > 0 and row.example_id in prefill:
            shifts = compute_prefix_shift(prefill[row.example_id].sensors, row.sensors)
            if shifts:
                pairs += 1
                for k, v in shifts.items():
                    collected.setdefault(k, []).append(v)
    return pairs, {k: _distribution(v) for k, v in sorted(collected.items())}


class ForwardSensorAnalysisNode(BaseAnalysisNode):
    """Analyzes forward-pass sensor cohorts, prefix shifts, and text-baseline lift."""

    def __init__(
        self,
        analysis_input: ForwardSensorInput,
        *,
        binary_targets: Mapping[str, Sequence[int]] | None = None,
        prompt_texts: Sequence[str] | None = None,
        run_baseline_gate: bool = True,
        n_folds: int = 5,
        min_auroc_lift: float = 0.01,
        cv_seed: int = 0,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        self._input = analysis_input
        if prompt_texts is not None and len(prompt_texts) != len(analysis_input.rows):
            raise ValueError(
                f"prompt_texts length {len(prompt_texts)} != {len(analysis_input.rows)}"
            )
        self._prompt_texts: list[str] | None = (
            None if prompt_texts is None else [str(t) for t in prompt_texts]
        )
        self._targets: dict[str, list[int]] = {}
        for name, vals in (binary_targets or {}).items():
            if len(vals) != len(analysis_input.rows):
                raise ValueError(
                    f"target {name!r} has {len(vals)} labels, "
                    f"expected {len(analysis_input.rows)}"
                )
            int_vals = []
            for v in vals:
                if not isinstance(v, (bool, int, np.integer)) or int(v) not in (0, 1):
                    raise ValueError(
                        f"target {name!r} label {v!r} must be integer/bool 0 or 1"
                    )
                int_vals.append(int(v))
            self._targets[name] = int_vals
        self._run_baseline_gate = run_baseline_gate
        self._n_folds = n_folds
        self._min_auroc_lift = min_auroc_lift
        self._cv_seed = cv_seed

    def _rank_target(
        self, y: np.ndarray, matrix: np.ndarray, names: Sequence[str]
    ) -> list[SensorRankingEntry]:
        entries = []
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        pos_mask = y == 1
        ry = average_ranks(y.astype(np.float64))
        ry_c = ry - ry.mean()
        ry_norm = float(np.linalg.norm(ry_c))
        for idx, name in enumerate(names):
            rx = average_ranks(matrix[:, idx])
            auc = (float(rx[pos_mask].sum()) - n_pos * (n_pos + 1) / 2.0) / (
                n_pos * n_neg
            )
            entries.append(
                SensorRankingEntry(
                    sensor_name=name,
                    auroc=auc,
                    abs_auroc_edge=abs(auc - 0.5),
                    spearman=_pearson_on_ranks(rx, ry_c, ry_norm),
                )
            )
        entries.sort(key=lambda e: (-e.abs_auroc_edge, e.sensor_name))
        return entries

    def run_analysis(self) -> ForwardSensorAnalysisOutput:
        matrix, names = self._input.feature_matrix()
        distributions = {
            name: _distribution(matrix[:, idx].tolist())
            for idx, name in enumerate(names)
        }
        latencies = [r.latency_ms for r in self._input.rows if r.latency_ms is not None]
        mean_latency = float(np.mean(latencies)) if latencies else None
        pairs, shift_dists = _prefix_shifts(self._input.rows)

        rankings: dict[str, list[SensorRankingEntry]] = {}
        gates: dict[str, BaselineGateReport] = {}
        skipped: dict[str, str] = {}
        meta_mat, _ = self._input.metadata_matrix()
        texts = (
            self._prompt_texts
            if self._prompt_texts is not None
            else [r.prompt_text for r in self._input.rows]
        )
        has_text = any(bool(t.strip()) for t in texts)
        tokens = [r.prompt_tokens for r in self._input.rows]
        groups = [r.example_id for r in self._input.rows]

        for target_name, raw_labels in self._targets.items():
            y = np.asarray(raw_labels, dtype=np.int64)
            n_pos = int((y == 1).sum())
            n_neg = int((y == 0).sum())
            if n_pos == 0 or n_neg == 0:
                skipped[target_name] = f"single-class target ({n_pos} pos, {n_neg} neg)"
                continue
            rankings[target_name] = self._rank_target(y, matrix, names)
            if self._run_baseline_gate:
                if not has_text:
                    skipped[target_name] = (
                        "text baseline gate skipped: all prompt_text fields are empty "
                        "(pass prompt_texts=... to evaluate text baseline)"
                    )
                    continue
                try:
                    gates[target_name] = run_text_baseline_gate(
                        target_name=target_name,
                        labels=raw_labels,
                        sensor_features=matrix,
                        texts=texts,
                        prompt_tokens=tokens,
                        metadata_features=meta_mat,
                        groups=groups,
                        n_folds=self._n_folds,
                        min_auroc_lift=self._min_auroc_lift,
                        seed=self._cv_seed,
                    )
                except ValueError as exc:
                    skipped[target_name] = f"baseline gate skipped: {exc}"

        return ForwardSensorAnalysisOutput(
            model_id=self._input.model.model_id,
            model_revision=self._input.model.revision,
            layer_ids=list(self._input.layer_ids),
            n_rows=len(self._input.rows),
            turns_present=sorted({r.turn_index for r in self._input.rows}),
            sensor_distributions=distributions,
            prefix_shift_distributions=shift_dists,
            prefix_shift_pairs=pairs,
            sensor_rankings=rankings,
            baseline_gates=gates,
            skipped_targets=skipped,
            mean_latency_ms=mean_latency,
        )

    def to_ax_feature_dict(
        self, output: ForwardSensorAnalysisOutput | None = None
    ) -> dict[str, Any]:
        """Flatten output metrics into scalar keys suitable for adaptive optimization."""
        out = self.run_analysis() if output is None else output
        flat: dict[str, Any] = {
            "n_rows": out.n_rows,
            "prefix_shift_pairs": out.prefix_shift_pairs,
        }
        if out.mean_latency_ms is not None:
            flat["mean_latency_ms"] = out.mean_latency_ms
        for name, dist in out.sensor_distributions.items():
            flat[f"sensor.{name}.mean"] = dist.mean
            flat[f"sensor.{name}.p50"] = dist.p50
        for target, gate in out.baseline_gates.items():
            flat[f"gate.{target}.auroc_text"] = gate.text_metadata_baseline.auroc
            flat[f"gate.{target}.auroc_sensors"] = gate.forward_sensors_only.auroc
            flat[f"gate.{target}.auroc_combined"] = (
                gate.combined_text_plus_sensors.auroc
            )
            flat[f"gate.{target}.delta_vs_text"] = gate.delta_auroc_sensors_vs_text
            flat[f"gate.{target}.delta_combined_vs_text"] = (
                gate.delta_auroc_combined_vs_text
            )
            flat[f"gate.{target}.beats_text"] = float(gate.beats_text_baseline)
        return flat
