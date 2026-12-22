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

"""Two-sided selective cascade routing and paired baseline-lift testing.

Models a multi-stage selective rollout cascade where cheap early signals
(text/metadata, prefill activations, or early-turn prefix activations after a
small fraction of rollout tokens) filter out both predicted-unsolvable items
(0/k) and predicted-trivial items (k/k) before committing full multi-sample
rollout budgets to the informative middle difficulty band.

Also provides ``paired_bootstrap_lift`` to test whether a white-box sensor
stage achieves statistically significant AUROC lift over a cheap baseline on
identical held-out items.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.gating.forward_signal_input import (
    ForwardSignalInput,
)
from privacy_guard.analysis.glass_box.gating.gating_policy_node import (
    compute_auroc,
    ForwardGatingPolicyNode,
    GatingPolicyConfig,
    NORMALIZATION_MODES,
)

ROUTE_EARLY_REJECT = "early_reject_unsolvable"
ROUTE_FULL_ROLLOUT = "run_full_rollout"
ROUTE_SKIP_TRIVIAL = "skip_too_easy"

VERDICT_LIFT_CONFIRMED = "lift_confirmed"
VERDICT_SHIP_BASELINE = "ship_baseline"
VERDICT_INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class PairedLiftReport:
    """Paired bootstrap comparison of candidate vs baseline AUROC on identical items."""

    baseline_auroc: float | None
    candidate_auroc: float | None
    delta_auroc: float | None
    ci_low: float | None
    ci_high: float | None
    prob_candidate_better: float | None
    n_valid_resamples: int
    verdict: str


@dataclass(frozen=True)
class CascadeRoutingConfig:
    """Immutable, hashable, picklable configuration for two-sided band routing."""

    sensor_weights: Mapping[str, float]
    normalization: str = "zscore"
    temperature: float = 1.0
    bias: float = 0.0
    unsolvable_threshold: float = 0.25
    too_easy_threshold: float = 0.85
    prefix_cost_fraction: float = 0.0
    screening_cost_units: float = 0.0

    def __post_init__(self) -> None:
        frozen = MappingProxyType(
            {str(k): float(v) for k, v in self.sensor_weights.items()}
        )
        object.__setattr__(self, "sensor_weights", frozen)

    def __hash__(self) -> int:
        return hash(
            (
                tuple(sorted(self.sensor_weights.items())),
                self.normalization,
                self.temperature,
                self.bias,
                self.unsolvable_threshold,
                self.too_easy_threshold,
                self.prefix_cost_fraction,
                self.screening_cost_units,
            )
        )

    def __reduce__(self) -> tuple[type["CascadeRoutingConfig"], tuple[Any, ...]]:
        return (
            type(self),
            (
                dict(self.sensor_weights),
                self.normalization,
                self.temperature,
                self.bias,
                self.unsolvable_threshold,
                self.too_easy_threshold,
                self.prefix_cost_fraction,
                self.screening_cost_units,
            ),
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
        if not (0.0 <= self.unsolvable_threshold <= self.too_easy_threshold <= 1.0):
            raise ValueError(
                "thresholds must satisfy 0 <= unsolvable_threshold <= too_easy_threshold <= 1"
            )
        if not np.isfinite(self.prefix_cost_fraction) or not (
            0.0 <= self.prefix_cost_fraction <= 1.0
        ):
            raise ValueError("prefix_cost_fraction must be in [0, 1]")
        if (
            not np.isfinite(self.screening_cost_units)
            or self.screening_cost_units < 0.0
        ):
            raise ValueError("screening_cost_units must be finite and >= 0")


@dataclass
class CascadeRoutingOutput(BaseAnalysisOutput):
    """Two-sided band routing decisions and rollout-cost savings summary.

    ``unsolvable_early_reject_rate`` counts unsolvable items routed specifically
    to ``early_reject_unsolvable``, and ``too_easy_skip_rate`` counts trivial
    items routed specifically to ``skip_too_easy``.
    """

    item_ids: list[str]
    logits: list[float]
    probabilities: list[float]
    routes: list[str]
    full_rollout_coverage: float
    early_reject_rate: float
    skip_too_easy_rate: float
    total_rollout_cost_baseline: float
    total_rollout_cost_gated: float
    rollout_cost_savings_ratio: float
    auroc_solvable: float | None = None
    auroc_too_easy: float | None = None
    sweet_spot_recall: float | None = None
    unsolvable_early_reject_rate: float | None = None
    too_easy_skip_rate: float | None = None
    net_cost_per_sweet_spot_savings_ratio: float | None = None


def _fast_tie_aware_auroc(y: np.ndarray, scores: np.ndarray) -> float | None:
    """Vectorized tie-aware Mann-Whitney AUROC for validated binary ``y``."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    mid_ranks = cum - 0.5 * (counts - 1)
    pos_rank_sum = float(mid_ranks[inv][y == 1].sum())
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _bootstrap_auroc_deltas(
    y: np.ndarray,
    cand: np.ndarray,
    base: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        a_base = _fast_tie_aware_auroc(yb, base[idx])
        a_cand = _fast_tie_aware_auroc(yb, cand[idx])
        if a_base is not None and a_cand is not None:
            deltas.append(a_cand - a_base)
    return deltas


def paired_bootstrap_lift(
    labels: np.ndarray,
    candidate_scores: np.ndarray,
    baseline_scores: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    min_valid_resamples: int = 20,
    seed: int = 0,
) -> PairedLiftReport:
    """Compute paired bootstrap confidence interval for AUROC(candidate) - AUROC(baseline)."""
    if n_bootstrap < 1 or min_valid_resamples < 1:
        raise ValueError("n_bootstrap and min_valid_resamples must be >= 1")
    if min_valid_resamples > n_bootstrap:
        raise ValueError("min_valid_resamples cannot exceed n_bootstrap")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be in (0, 1)")
    base_auc = compute_auroc(labels, baseline_scores)
    cand_auc = compute_auroc(labels, candidate_scores)
    if base_auc is None or cand_auc is None:
        return PairedLiftReport(
            base_auc, cand_auc, None, None, None, None, 0, VERDICT_INCONCLUSIVE
        )
    y = np.asarray(labels, dtype=np.int64)
    cand = np.asarray(candidate_scores, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64)
    deltas = _bootstrap_auroc_deltas(y, cand, base, n_bootstrap, seed)
    delta = float(cand_auc - base_auc)
    if len(deltas) < min_valid_resamples:
        return PairedLiftReport(
            base_auc,
            cand_auc,
            delta,
            None,
            None,
            None,
            len(deltas),
            VERDICT_INCONCLUSIVE,
        )
    arr = np.asarray(deltas, dtype=np.float64)
    alpha = 0.5 * (1.0 - confidence)
    lo = float(np.quantile(arr, alpha))
    hi = float(np.quantile(arr, 1.0 - alpha))
    p_better = float(np.mean(arr > 0.0))
    if delta > 0.0 and lo > 0.0:
        verdict = VERDICT_LIFT_CONFIRMED
    elif delta <= 0.0 and hi <= 0.0:
        verdict = VERDICT_SHIP_BASELINE
    else:
        verdict = VERDICT_INCONCLUSIVE
    return PairedLiftReport(
        base_auc, cand_auc, delta, lo, hi, p_better, len(deltas), verdict
    )


def _validate_optional_flags(
    flags: Sequence[int] | np.ndarray | None, n: int, name: str
) -> np.ndarray | None:
    if flags is None:
        return None
    arr = np.asarray(flags)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if len(arr) != n:
        raise ValueError(f"{name} length {len(arr)} != {n}")
    if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return arr.astype(np.int64)


class CascadeRoutingNode(BaseAnalysisNode):
    """Evaluate two-sided band routing (0/k reject, k/k skip, middle full rollout)."""

    def __init__(
        self,
        analysis_input: ForwardSignalInput,
        config: CascadeRoutingConfig,
        *,
        calibration_input: ForwardSignalInput | None = None,
        unsolvable_flags: Sequence[int] | np.ndarray | None = None,
        too_easy_flags: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        config.validate()
        n = len(analysis_input.rows)
        unsolv = _validate_optional_flags(unsolvable_flags, n, "unsolvable_flags")
        easy = _validate_optional_flags(too_easy_flags, n, "too_easy_flags")
        if (
            unsolv is not None
            and easy is not None
            and np.any((unsolv == 1) & (easy == 1))
        ):
            raise ValueError("an item cannot be both unsolvable and too_easy")
        # Delegate scoring & sensor membership checks to ForwardGatingPolicyNode.
        self._scorer = ForwardGatingPolicyNode(
            analysis_input=analysis_input,
            config=GatingPolicyConfig(
                sensor_weights=config.sensor_weights,
                normalization=config.normalization,
                temperature=config.temperature,
                bias=config.bias,
                reject_threshold=config.unsolvable_threshold,
                accept_threshold=config.too_easy_threshold,
                sensor_cost_units=config.screening_cost_units,
            ),
            calibration_input=calibration_input,
        )
        self._input = analysis_input
        self._config = config
        self._unsolvable = unsolv
        self._too_easy = easy

    def _score_and_route(self) -> tuple[np.ndarray, np.ndarray, list[str]]:
        scored = self._scorer.run_analysis()
        raw = np.asarray(scored.raw_scores, dtype=np.float64)
        logits = (raw + self._config.bias) / self._config.temperature
        probs = np.asarray(scored.probabilities, dtype=np.float64)
        routes: list[str] = []
        for prob in probs:
            if prob < self._config.unsolvable_threshold:
                routes.append(ROUTE_EARLY_REJECT)
            elif prob >= self._config.too_easy_threshold:
                routes.append(ROUTE_SKIP_TRIVIAL)
            else:
                routes.append(ROUTE_FULL_ROLLOUT)
        return logits, probs, routes

    def run_analysis(self) -> CascadeRoutingOutput:
        logits, probs, routes = self._score_and_route()
        rollout_costs = np.asarray(
            [row.rollout_cost for row in self._input.rows], dtype=np.float64
        )
        kept_mask = np.asarray([r == ROUTE_FULL_ROLLOUT for r in routes], dtype=bool)
        reject_mask = np.asarray([r == ROUTE_EARLY_REJECT for r in routes], dtype=bool)
        skip_mask = np.asarray([r == ROUTE_SKIP_TRIVIAL for r in routes], dtype=bool)
        base_cost = float(rollout_costs.sum())
        rollout_part = np.where(
            kept_mask, rollout_costs, rollout_costs * self._config.prefix_cost_fraction
        )
        gated_cost = float(rollout_part.sum()) + float(
            len(rollout_costs) * self._config.screening_cost_units
        )
        savings = (1.0 - gated_cost / base_cost) if base_cost > 0.0 else 0.0
        output = CascadeRoutingOutput(
            item_ids=[row.item_id for row in self._input.rows],
            logits=[float(v) for v in logits],
            probabilities=[float(v) for v in probs],
            routes=routes,
            full_rollout_coverage=float(kept_mask.mean()),
            early_reject_rate=float(reject_mask.mean()),
            skip_too_easy_rate=float(skip_mask.mean()),
            total_rollout_cost_baseline=base_cost,
            total_rollout_cost_gated=gated_cost,
            rollout_cost_savings_ratio=float(savings),
        )
        self._populate_band_metrics(output, logits, kept_mask, reject_mask, skip_mask)
        return output

    def _populate_band_metrics(
        self,
        output: CascadeRoutingOutput,
        logits: np.ndarray,
        kept_mask: np.ndarray,
        reject_mask: np.ndarray,
        skip_mask: np.ndarray,
    ) -> None:
        if self._unsolvable is not None:
            output.auroc_solvable = compute_auroc(1 - self._unsolvable, logits)
            n_unsolv = int(self._unsolvable.sum())
            if n_unsolv > 0:
                output.unsolvable_early_reject_rate = float(
                    self._unsolvable[reject_mask].sum() / n_unsolv
                )
        if self._too_easy is not None:
            output.auroc_too_easy = compute_auroc(self._too_easy, logits)
            n_easy = int(self._too_easy.sum())
            if n_easy > 0:
                output.too_easy_skip_rate = float(
                    self._too_easy[skip_mask].sum() / n_easy
                )
        self._populate_sweet_spot_metrics(output, kept_mask)

    def _populate_sweet_spot_metrics(
        self, output: CascadeRoutingOutput, kept_mask: np.ndarray
    ) -> None:
        if self._unsolvable is None or self._too_easy is None:
            return
        sweet = (self._unsolvable == 0) & (self._too_easy == 0)
        n_sweet = int(sweet.sum())
        if n_sweet == 0:
            return
        sweet_kept = int(sweet[kept_mask].sum())
        output.sweet_spot_recall = float(sweet_kept / n_sweet)
        if sweet_kept == 0 or output.total_rollout_cost_baseline <= 0.0:
            return
        base_cps = output.total_rollout_cost_baseline / n_sweet
        gated_cps = output.total_rollout_cost_gated / sweet_kept
        output.net_cost_per_sweet_spot_savings_ratio = float(1.0 - gated_cps / base_cps)
