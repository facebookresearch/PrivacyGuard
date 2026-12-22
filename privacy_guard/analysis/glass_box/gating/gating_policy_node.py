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

"""Selective-prediction gating and calibration node for forward-pass sensors.

``ForwardGatingPolicyNode`` combines scalar white-box forward-pass signals
(entropy, margin, top-k mass, logit-lens divergence, linear probes, pre-fitted
Jacobian-lens scores) under a parameterized weighting, normalization,
temperature calibration, and two-threshold cascade policy:

* ``prob >= accept_threshold`` -> ``fast_accept``
* ``reject_threshold <= prob < accept_threshold`` -> ``escalate``
* ``prob < reject_threshold`` -> ``early_reject``

Setting ``reject_threshold == accept_threshold`` yields standard binary gating.
Ranking metrics (AUROC, AUPRC, risk-coverage) operate on unsaturated linear
logits so sharp temperatures or large raw scores cannot introduce float64
sigmoid-saturation ties.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.gating.forward_signal_input import (
    ForwardSignalInput,
)

NORMALIZATION_MODES: frozenset[str] = frozenset({"none", "zscore", "rank", "minmax"})
DECISION_FAST_ACCEPT = "fast_accept"
DECISION_ESCALATE = "escalate"
DECISION_EARLY_REJECT = "early_reject"


@dataclass(frozen=True)
class GatingPolicyConfig:
    """Immutable, hashable forward-pass sensor fusion and selective-routing policy."""

    sensor_weights: Mapping[str, float]
    normalization: str = "zscore"
    temperature: float = 1.0
    bias: float = 0.0
    reject_threshold: float = 0.35
    accept_threshold: float = 0.65
    sensor_cost_units: float = 0.01
    ece_bins: int = 10
    coverage_grid: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9, 1.0)

    def __post_init__(self) -> None:
        copied_weights = {str(k): float(v) for k, v in self.sensor_weights.items()}
        object.__setattr__(self, "sensor_weights", copied_weights)
        object.__setattr__(self, "coverage_grid", tuple(self.coverage_grid))

    def __hash__(self) -> int:
        return hash(
            (
                tuple(sorted(self.sensor_weights.items())),
                self.normalization,
                self.temperature,
                self.bias,
                self.reject_threshold,
                self.accept_threshold,
                self.sensor_cost_units,
                self.ece_bins,
                self.coverage_grid,
            )
        )

    def validate(self) -> None:
        if not self.sensor_weights:
            raise ValueError("sensor_weights must be non-empty")
        for name, weight in self.sensor_weights.items():
            if not name or not np.isfinite(weight):
                raise ValueError(f"invalid weight for sensor {name!r}: {weight}")
        if self.normalization not in NORMALIZATION_MODES:
            raise ValueError(
                f"normalization {self.normalization!r} not in {sorted(NORMALIZATION_MODES)}"
            )
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        if not np.isfinite(self.bias):
            raise ValueError("bias must be finite")
        if not (0.0 <= self.reject_threshold <= self.accept_threshold <= 1.0):
            raise ValueError(
                "thresholds must satisfy 0 <= reject_threshold <= accept_threshold <= 1"
            )
        if not np.isfinite(self.sensor_cost_units) or self.sensor_cost_units < 0.0:
            raise ValueError("sensor_cost_units must be finite and >= 0")
        if self.ece_bins < 1:
            raise ValueError("ece_bins must be >= 1")
        if any(not (0.0 < c <= 1.0) for c in self.coverage_grid):
            raise ValueError("coverage_grid entries must be in (0, 1]")


@dataclass(frozen=True)
class CalibrationStats:
    """Feature scaling statistics fitted on a calibration split."""

    normalization: str
    sensor_names: tuple[str, ...]
    center: tuple[float, ...]
    scale: tuple[float, ...]
    reference_values: tuple[tuple[float, ...], ...] = ()


@dataclass(frozen=True)
class CoveragePoint:
    """Selective-prediction operating point at a target kept-coverage fraction.

    Items are ranked by unsaturated linear logit and ties at the cutoff are
    included together so metrics are invariant to input row order; ``threshold``
    records the calibrated probability at that cutoff.
    """

    target_coverage: float
    actual_coverage: float
    threshold: float
    precision: float | None
    recall: float | None
    cost_reduction_ratio: float | None


@dataclass(frozen=True)
class _LabeledMetrics:
    auroc: float | None
    auprc: float | None
    brier_score: float
    ece: float
    nll: float
    base_positive_rate: float
    accepted_precision: float | None
    accepted_recall: float | None
    baseline_cost_per_positive: float | None
    gated_cost_per_positive: float | None
    cost_reduction_ratio: float | None


@dataclass
class ForwardGatingOutput(BaseAnalysisOutput):
    """Structured gating, calibration, and efficiency summary.

    Note: ``cost_reduction_ratio`` measures compute/rollout cost per *retained*
    positive relative to running every item without gating. Because aggressive
    rejection can lower cost per retained positive while dropping positives,
    always pair ``cost_reduction_ratio`` with an ``accepted_recall`` constraint
    in optimization loops.
    """

    item_ids: list[str]
    raw_scores: list[float]
    probabilities: list[float]
    decisions: list[str]
    coverage: float
    fast_accept_rate: float
    escalate_rate: float
    early_reject_rate: float
    auroc: float | None = None
    auprc: float | None = None
    brier_score: float | None = None
    ece: float | None = None
    nll: float | None = None
    base_positive_rate: float | None = None
    accepted_precision: float | None = None
    accepted_recall: float | None = None
    baseline_cost_per_positive: float | None = None
    gated_cost_per_positive: float | None = None
    cost_reduction_ratio: float | None = None
    mean_latency_ms: float | None = None
    throughput_items_per_sec: float | None = None
    max_peak_vram_gib: float | None = None
    risk_coverage_curve: list[CoveragePoint] = field(default_factory=list)


def fit_calibration_stats(
    source: ForwardSignalInput,
    sensor_names: Sequence[str],
    normalization: str,
) -> CalibrationStats:
    """Fit per-sensor normalization statistics on ``source``."""
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(f"unknown normalization {normalization!r}")
    names = tuple(sensor_names)
    matrix = source.columns(names)
    if normalization == "none":
        return CalibrationStats(
            normalization=normalization,
            sensor_names=names,
            center=tuple(0.0 for _ in names),
            scale=tuple(1.0 for _ in names),
        )
    if normalization == "zscore":
        means = matrix.mean(axis=0)
        stds = matrix.std(axis=0)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        return CalibrationStats(
            normalization=normalization,
            sensor_names=names,
            center=tuple(float(v) for v in means),
            scale=tuple(float(v) for v in safe_stds),
        )
    if normalization == "minmax":
        mins = matrix.min(axis=0)
        spans = matrix.max(axis=0) - mins
        safe_spans = np.where(spans > 1e-12, spans, 1.0)
        return CalibrationStats(
            normalization=normalization,
            sensor_names=names,
            center=tuple(float(v) for v in mins),
            scale=tuple(float(v) for v in safe_spans),
        )
    refs = tuple(
        tuple(float(v) for v in np.sort(matrix[:, j])) for j in range(len(names))
    )
    return CalibrationStats(
        normalization=normalization,
        sensor_names=names,
        center=tuple(0.0 for _ in names),
        scale=tuple(1.0 for _ in names),
        reference_values=refs,
    )


def apply_calibration(matrix: np.ndarray, stats: CalibrationStats) -> np.ndarray:
    """Transform ``[n_items, n_sensors]`` features using fitted calibration stats."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(stats.sensor_names):
        raise ValueError(
            f"matrix shape {arr.shape} incompatible with {len(stats.sensor_names)} sensors"
        )
    if stats.normalization not in NORMALIZATION_MODES:
        raise ValueError(f"unknown normalization {stats.normalization!r}")
    if stats.normalization == "none":
        return arr.copy()
    if stats.normalization in ("zscore", "minmax"):
        if len(stats.center) != arr.shape[1] or len(stats.scale) != arr.shape[1]:
            raise ValueError("calibration center/scale width does not match sensors")
        center = np.asarray(stats.center, dtype=np.float64)
        scale = np.asarray(stats.scale, dtype=np.float64)
        if not np.all(np.isfinite(center)) or not np.all(
            np.isfinite(scale) & (scale > 0)
        ):
            raise ValueError("calibration center must be finite and scale positive")
        return (arr - center) / scale
    if len(stats.reference_values) != arr.shape[1] or any(
        len(ref) == 0 for ref in stats.reference_values
    ):
        raise ValueError(
            "rank calibration requires non-empty reference_values per sensor"
        )
    out = np.empty_like(arr, dtype=np.float64)
    for j, ref in enumerate(stats.reference_values):
        ref_arr = np.asarray(ref, dtype=np.float64)
        left = np.searchsorted(ref_arr, arr[:, j], side="left")
        right = np.searchsorted(ref_arr, arr[:, j], side="right")
        cdf = 0.5 * (left + right) / len(ref_arr)
        out[:, j] = 2.0 * cdf - 1.0
    return out


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -500.0, 500.0)
    return np.exp(-np.logaddexp(0.0, -clipped))


def _validate_binary_arrays(
    labels: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y_raw = np.asarray(labels)
    v = np.asarray(values, dtype=np.float64)
    if y_raw.ndim != 1 or v.ndim != 1 or len(y_raw) != len(v) or len(y_raw) == 0:
        raise ValueError(
            "labels and values must be non-empty 1-D arrays of equal length"
        )
    if np.issubdtype(y_raw.dtype, np.floating) and not np.isfinite(y_raw).all():
        raise ValueError("labels must be finite binary values in {0, 1}")
    if not np.all((y_raw == 0) | (y_raw == 1)):
        raise ValueError("labels must contain only binary values 0 and 1")
    if np.isnan(v).any():
        raise ValueError("values cannot contain NaN")
    return y_raw.astype(np.int64), v


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based average ranks with exact mid-rank tie handling."""
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return ranks


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact tie-aware ROC AUC via the Mann-Whitney U statistic."""
    y, s = _validate_binary_arrays(labels, scores)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(s)
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def compute_auprc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Average precision over unique descending score thresholds."""
    y, s = _validate_binary_arrays(labels, scores)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    distinct = np.r_[np.where(s_sorted[1:] != s_sorted[:-1])[0], len(s_sorted) - 1]
    tp_u = tp[distinct]
    fp_u = fp[distinct]
    precision = tp_u / np.maximum(tp_u + fp_u, 1)
    recall = tp_u / n_pos
    prev_recall = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev_recall) * precision))


def compute_calibration_metrics(
    labels: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, float, float]:
    """Return ``(brier_score, expected_calibration_error, negative_log_likelihood)``."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y_int, p_raw = _validate_binary_arrays(labels, probs)
    if not np.isfinite(p_raw).all() or np.any((p_raw < 0.0) | (p_raw > 1.0)):
        raise ValueError("probabilities must be finite values in [0, 1]")
    y = y_int.astype(np.float64)
    p = np.clip(p_raw, 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((p_raw - y) ** 2))
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        in_bin = (p_raw >= lo) & (p_raw <= hi if idx == n_bins - 1 else p_raw < hi)
        count = int(in_bin.sum())
        if count > 0:
            ece += (count / n) * abs(
                float(y[in_bin].mean()) - float(p_raw[in_bin].mean())
            )
    return brier, float(ece), nll


def _cost_metrics(
    labels: np.ndarray,
    kept_mask: np.ndarray,
    rollout_costs: np.ndarray,
    sensor_cost_units: float,
) -> tuple[float | None, float | None, float | None]:
    """Compute ``(baseline_cost_per_pos, gated_cost_per_pos, cost_reduction_ratio)``."""
    total_pos = int(labels.sum())
    if total_pos == 0:
        return None, None, None
    baseline_cost_per_pos = float(rollout_costs.sum()) / total_pos
    kept_pos = int(labels[kept_mask].sum())
    if kept_pos == 0:
        return baseline_cost_per_pos, None, None
    total_gated_cost = float(len(labels) * sensor_cost_units) + float(
        rollout_costs[kept_mask].sum()
    )
    gated_cost_per_pos = total_gated_cost / kept_pos
    reduction = 1.0 - (gated_cost_per_pos / baseline_cost_per_pos)
    return baseline_cost_per_pos, gated_cost_per_pos, float(reduction)


def _compute_labeled_metrics(
    labels: np.ndarray,
    rank_scores: np.ndarray,
    probs: np.ndarray,
    kept: np.ndarray,
    rollout_costs: np.ndarray,
    config: GatingPolicyConfig,
) -> _LabeledMetrics:
    brier, ece, nll = compute_calibration_metrics(labels, probs, n_bins=config.ece_bins)
    total_pos = int(labels.sum())
    kept_count = int(kept.sum())
    kept_pos = int(labels[kept].sum())
    base_cpp, gated_cpp, reduction = _cost_metrics(
        labels, kept, rollout_costs, config.sensor_cost_units
    )
    return _LabeledMetrics(
        auroc=compute_auroc(labels, rank_scores),
        auprc=compute_auprc(labels, rank_scores),
        brier_score=brier,
        ece=ece,
        nll=nll,
        base_positive_rate=float(total_pos / len(labels)),
        accepted_precision=float(kept_pos / kept_count) if kept_count > 0 else None,
        accepted_recall=float(kept_pos / total_pos) if total_pos > 0 else None,
        baseline_cost_per_positive=base_cpp,
        gated_cost_per_positive=gated_cpp,
        cost_reduction_ratio=reduction,
    )


def _risk_coverage_curve(
    rank_scores: np.ndarray,
    probs: np.ndarray,
    labels: np.ndarray | None,
    rollout_costs: np.ndarray,
    sensor_cost_units: float,
    coverage_grid: Sequence[float],
) -> list[CoveragePoint]:
    n = len(rank_scores)
    order = np.argsort(-rank_scores, kind="mergesort")
    points: list[CoveragePoint] = []
    for target in coverage_grid:
        k = max(1, min(n, int(np.ceil(target * n))))
        cutoff_idx = int(order[k - 1])
        cutoff_score = float(rank_scores[cutoff_idx])
        mask = rank_scores >= cutoff_score
        kept_count = int(mask.sum())
        threshold = float(probs[cutoff_idx])
        if labels is None:
            precision, recall, reduction = None, None, None
        else:
            total_pos = int(labels.sum())
            kept_pos = int(labels[mask].sum())
            precision = float(kept_pos / kept_count)
            recall = float(kept_pos / total_pos) if total_pos > 0 else None
            _, _, reduction = _cost_metrics(
                labels, mask, rollout_costs, sensor_cost_units
            )
        points.append(
            CoveragePoint(
                target_coverage=float(target),
                actual_coverage=float(kept_count / n),
                threshold=threshold,
                precision=precision,
                recall=recall,
                cost_reduction_ratio=reduction,
            )
        )
    return points


def pareto_frontier_indices(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    maximize: Sequence[bool],
) -> list[int]:
    """Return sorted indices of non-dominated candidate points."""
    if len(objectives) == 0:
        return []
    signs = np.asarray([1.0 if m else -1.0 for m in maximize], dtype=np.float64)
    mat = np.asarray(objectives, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != len(signs):
        raise ValueError("objectives width must match maximize length")
    if not np.isfinite(mat).all():
        raise ValueError("objectives must contain only finite values")
    oriented = mat * signs
    frontier: list[int] = []
    for i in range(len(oriented)):
        better_or_eq = np.all(oriented >= oriented[i], axis=1)
        strictly_better = np.any(oriented > oriented[i], axis=1)
        if not bool(np.any(better_or_eq & strictly_better)):
            frontier.append(i)
    return frontier


class ForwardGatingPolicyNode(BaseAnalysisNode):
    """Evaluate a parameterized forward-pass gating policy on scalar sensors."""

    def __init__(
        self,
        analysis_input: ForwardSignalInput,
        config: GatingPolicyConfig,
        calibration_input: ForwardSignalInput | None = None,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        config.validate()
        missing = [
            name
            for name in config.sensor_weights
            if name not in analysis_input.sensor_names
        ]
        if missing:
            raise ValueError(f"sensors missing from input: {missing}")
        if calibration_input is not None:
            cal_missing = [
                name
                for name in config.sensor_weights
                if name not in calibration_input.sensor_names
            ]
            if cal_missing:
                raise ValueError(f"sensors missing from calibration: {cal_missing}")
        self._input = analysis_input
        self._config = config
        self._calibration_input = calibration_input

    def _compute_scores(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        names = tuple(self._config.sensor_weights.keys())
        weights = np.asarray(
            [self._config.sensor_weights[n] for n in names], dtype=np.float64
        )
        cal_source = self._calibration_input or self._input
        stats = fit_calibration_stats(cal_source, names, self._config.normalization)
        normed = apply_calibration(self._input.columns(names), stats)
        raw_scores = normed @ weights
        logits = (raw_scores + self._config.bias) / self._config.temperature
        return raw_scores, logits, _sigmoid(logits)

    def _route(self, probs: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Partition items into early_reject vs kept tiers (escalate + fast_accept)."""
        decisions: list[str] = []
        for prob in probs:
            if prob >= self._config.accept_threshold:
                decisions.append(DECISION_FAST_ACCEPT)
            elif prob >= self._config.reject_threshold:
                decisions.append(DECISION_ESCALATE)
            else:
                decisions.append(DECISION_EARLY_REJECT)
        return decisions, probs >= self._config.reject_threshold

    def _timing_and_vram(self) -> tuple[float | None, float | None, float | None]:
        latencies = [r.latency_ms for r in self._input.rows if r.latency_ms is not None]
        vrams = [
            r.peak_vram_gib for r in self._input.rows if r.peak_vram_gib is not None
        ]
        mean_lat = float(np.mean(latencies)) if latencies else None
        throughput = (
            float(1000.0 / mean_lat) if mean_lat is not None and mean_lat > 0 else None
        )
        max_vram = float(np.max(vrams)) if vrams else None
        return mean_lat, throughput, max_vram

    def run_analysis(self) -> ForwardGatingOutput:
        raw_scores, logits, probs = self._compute_scores()
        decisions, kept = self._route(probs)
        n = len(self._input.rows)
        rollout_costs = np.asarray(
            [row.rollout_cost for row in self._input.rows], dtype=np.float64
        )
        labels = self._input.outcomes()
        mean_lat, throughput, max_vram = self._timing_and_vram()
        labeled = (
            _compute_labeled_metrics(
                labels, logits, probs, kept, rollout_costs, self._config
            )
            if labels is not None
            else None
        )
        return ForwardGatingOutput(
            item_ids=[row.item_id for row in self._input.rows],
            raw_scores=[float(v) for v in raw_scores],
            probabilities=[float(v) for v in probs],
            decisions=decisions,
            coverage=float(kept.mean()),
            fast_accept_rate=float(
                sum(d == DECISION_FAST_ACCEPT for d in decisions) / n
            ),
            escalate_rate=float(sum(d == DECISION_ESCALATE for d in decisions) / n),
            early_reject_rate=float(
                sum(d == DECISION_EARLY_REJECT for d in decisions) / n
            ),
            auroc=labeled.auroc if labeled else None,
            auprc=labeled.auprc if labeled else None,
            brier_score=labeled.brier_score if labeled else None,
            ece=labeled.ece if labeled else None,
            nll=labeled.nll if labeled else None,
            base_positive_rate=labeled.base_positive_rate if labeled else None,
            accepted_precision=labeled.accepted_precision if labeled else None,
            accepted_recall=labeled.accepted_recall if labeled else None,
            baseline_cost_per_positive=(
                labeled.baseline_cost_per_positive if labeled else None
            ),
            gated_cost_per_positive=(
                labeled.gated_cost_per_positive if labeled else None
            ),
            cost_reduction_ratio=labeled.cost_reduction_ratio if labeled else None,
            mean_latency_ms=mean_lat,
            throughput_items_per_sec=throughput,
            max_peak_vram_gib=max_vram,
            risk_coverage_curve=_risk_coverage_curve(
                logits,
                probs,
                labels,
                rollout_costs,
                self._config.sensor_cost_units,
                self._config.coverage_grid,
            ),
        )


def _out_of_fold_scores(
    source: ForwardSignalInput,
    config: GatingPolicyConfig,
    n_folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(source.rows)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    oof_logits = np.empty(n, dtype=np.float64)
    oof_probs = np.empty(n, dtype=np.float64)
    for fold_idx in range(n_folds):
        val_idx = folds[fold_idx].tolist()
        train_idx = np.concatenate(
            [folds[j] for j in range(n_folds) if j != fold_idx]
        ).tolist()
        node = ForwardGatingPolicyNode(
            analysis_input=source.subset(val_idx),
            config=config,
            calibration_input=source.subset(train_idx),
        )
        _, logits, probs = node._compute_scores()
        oof_logits[val_idx] = logits
        oof_probs[val_idx] = probs
    return oof_logits, oof_probs


def evaluate_gating_policy_cv(
    source: ForwardSignalInput,
    config: GatingPolicyConfig,
    *,
    n_folds: int = 5,
    seed: int = 0,
) -> dict[str, float | None]:
    """Out-of-fold evaluation so normalization statistics never leak into test metrics."""
    n = len(source.rows)
    if n_folds < 2 or n_folds > n:
        raise ValueError(f"n_folds must be in [2, {n}], got {n_folds}")
    oof_logits, oof_probs = _out_of_fold_scores(source, config, n_folds, seed)
    kept = oof_probs >= config.reject_threshold
    labels = source.outcomes()
    labeled = (
        _compute_labeled_metrics(
            labels,
            oof_logits,
            oof_probs,
            kept,
            np.asarray([row.rollout_cost for row in source.rows], dtype=np.float64),
            config,
        )
        if labels is not None
        else None
    )
    return {
        "oof_coverage": float(kept.mean()),
        "oof_auroc": labeled.auroc if labeled else None,
        "oof_auprc": labeled.auprc if labeled else None,
        "oof_brier_score": labeled.brier_score if labeled else None,
        "oof_ece": labeled.ece if labeled else None,
        "oof_nll": labeled.nll if labeled else None,
        "oof_accepted_precision": labeled.accepted_precision if labeled else None,
        "oof_accepted_recall": labeled.accepted_recall if labeled else None,
        "oof_cost_reduction_ratio": labeled.cost_reduction_ratio if labeled else None,
    }
