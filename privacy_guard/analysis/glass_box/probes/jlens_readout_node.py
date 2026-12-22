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

"""Fast forward-pass readout using pre-fitted Jacobian-lens transport matrices.

Given per-prompt residuals from ``GlassBoxActivationInput`` and pre-fitted
``J_l`` matrices (``[d_model, d_model]``), computes J-lens vs logit-lens
next-token distributions through a caller-supplied output head with pure
matrix multiplication (no online VJP or backward pass). Produces compact
per-layer convergence, KL-gain, and early-vs-late divergence features suitable
for downstream solvability probes and adaptive experimentation sweeps.

Layer ids use ``GlassBoxActivationInput``'s boundary convention (``1..L``),
where boundary id ``k + 1`` corresponds to 0-based decoder block ``k`` in
``JacobianLens``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.activation_input import GlassBoxActivationInput

TRAJECTORY_SCHEMA = "privacyguard.jlens_trajectory/v1"
HeadFn = Callable[[np.ndarray], np.ndarray]
_LOG2 = math.log(2.0)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64, copy=False)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_z


def _entropy_margin_top1(
    log_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    probs = np.exp(log_probs)
    terms = np.where(probs > 0.0, probs * log_probs, 0.0)
    entropy = np.maximum(-np.sum(terms, axis=-1), 0.0)
    top1_ids = np.argmax(log_probs, axis=-1)
    top1_probs = probs[np.arange(len(probs)), top1_ids]
    if log_probs.shape[-1] < 2:
        return entropy, np.zeros_like(entropy), top1_probs, top1_ids
    part = np.partition(log_probs, -2, axis=-1)
    margin = part[:, -1] - part[:, -2]
    return entropy, margin, top1_probs, top1_ids


def _kl_divergence(
    target_log_probs: np.ndarray, approx_log_probs: np.ndarray
) -> np.ndarray:
    target_probs = np.exp(target_log_probs)
    diff = np.where(target_probs > 0.0, target_log_probs - approx_log_probs, 0.0)
    kl = np.sum(target_probs * diff, axis=-1)
    return np.maximum(kl, 0.0)


def _js_divergence(log_p: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    log_m = np.logaddexp(log_p, log_q) - _LOG2
    return 0.5 * (_kl_divergence(log_p, log_m) + _kl_divergence(log_q, log_m))


def _layer_mean_trapezoid(ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Layer-averaged trapezoid integral of ``ys`` (``[N, L]``) over ascending ``xs`` (``[L]``).

    Equals ``ys[:, 0]`` when ``L == 1`` so single-layer and multi-layer runs share nats units.
    """
    if ys.shape[1] == 1:
        return ys[:, 0].copy()
    span = float(xs[-1] - xs[0])
    dx = np.diff(xs)
    area = 0.5 * np.sum((ys[:, 1:] + ys[:, :-1]) * dx[None, :], axis=1)
    return area / span


def _linear_slope(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Row-wise OLS slope of ``ys`` (``[N, L]``) against ``xs`` (``[L]``)."""
    if len(xs) < 2:
        return np.zeros(ys.shape[0], dtype=np.float64)
    xc = xs - xs.mean()
    denom = float(np.dot(xc, xc))
    if denom == 0.0:
        return np.zeros(ys.shape[0], dtype=np.float64)
    yc = ys - ys.mean(axis=1, keepdims=True)
    return (yc @ xc) / denom


@dataclass
class LayerTrajectoryMetrics:
    layer_id: int
    jlens_entropy: list[float]
    jlens_margin: list[float]
    jlens_top1_prob: list[float]
    jlens_kl_to_final: list[float]
    logit_lens_entropy: list[float]
    logit_lens_kl_to_final: list[float]
    jlens_kl_gain: list[float]
    jlens_top1_agrees_final: list[bool]


@dataclass
class JacobianLensTrajectoryOutput(BaseAnalysisOutput):
    schema: str
    task_ids: list[str]
    monitored_layers: list[int]
    final_layer_id: int
    kl_threshold: float
    per_layer: list[LayerTrajectoryMetrics]
    prompt_features: list[dict[str, float]] = field(default_factory=list)
    summary: dict[str, float] = field(default_factory=dict)

    def to_feature_matrix(
        self, feature_names: Sequence[str] | None = None
    ) -> tuple[list[str], np.ndarray]:
        """Return ``(feature_names, [N, F] float64 matrix)`` for probe or optimizer consumption."""
        if not self.prompt_features:
            return [], np.empty((0, 0), dtype=np.float64)
        names = (
            list(feature_names)
            if feature_names is not None
            else sorted(self.prompt_features[0].keys())
        )
        matrix = np.asarray(
            [[row[name] for name in names] for row in self.prompt_features],
            dtype=np.float64,
        )
        return names, matrix

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "task_ids": self.task_ids,
            "monitored_layers": self.monitored_layers,
            "final_layer_id": self.final_layer_id,
            "kl_threshold": self.kl_threshold,
            "per_layer": [asdict(m) for m in self.per_layer],
            "prompt_features": self.prompt_features,
            "summary": self.summary,
        }


def _validate_jacobians(
    jacobians: Mapping[int, np.ndarray], d_model: int
) -> dict[int, np.ndarray]:
    validated: dict[int, np.ndarray] = {}
    for lid, mat in jacobians.items():
        arr = np.asarray(mat, dtype=np.float32)
        if arr.shape != (d_model, d_model):
            raise ValueError(f"J_{lid} shape {arr.shape} != ({d_model}, {d_model})")
        if not np.isfinite(arr).all():
            raise ValueError(f"J_{lid} contains NaN or inf")
        validated[int(lid)] = arr
    return validated


def _resolve_monitored_layers(
    monitored_layers: Sequence[int] | None,
    available_layers: Sequence[int],
    jacobians: Mapping[int, np.ndarray],
    target: int,
) -> list[int]:
    avail = set(available_layers)
    if monitored_layers is None:
        layers = sorted(lid for lid in jacobians if lid in avail and lid < target)
    else:
        layers = sorted({int(lid) for lid in monitored_layers})
        for lid in layers:
            if lid not in avail:
                raise ValueError(f"monitored layer {lid} missing from input")
            if lid > target:
                raise ValueError(
                    f"monitored layer {lid} exceeds final_layer_id {target}"
                )
            if lid != target and lid not in jacobians:
                raise ValueError(f"monitored layer {lid} missing from jacobians")
    if not any(lid in jacobians for lid in layers):
        raise ValueError(
            "at least one monitored layer with a fitted Jacobian is required"
        )
    return layers


class JacobianLensTrajectoryNode(BaseAnalysisNode):
    """Evaluate pre-fitted ``J_l`` transports against raw logit-lens across decoder layers.

    Layer ids follow ``GlassBoxActivationInput``'s boundary convention, where
    ``final_layer_id`` (default ``model.num_layers``) holds the pre-final-norm
    output of the last decoder block, and ``jacobians`` is keyed by boundary id
    (``block_index + 1`` relative to ``JacobianLens``).
    """

    def __init__(
        self,
        analysis_input: GlassBoxActivationInput,
        jacobians: Mapping[int, np.ndarray],
        head_fn: HeadFn,
        *,
        monitored_layers: Sequence[int] | None = None,
        final_layer_id: int | None = None,
        kl_threshold: float = 0.25,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        if not analysis_input.rows:
            raise ValueError("analysis_input must contain at least one prompt")
        self._input = analysis_input
        self._head_fn = head_fn
        self._kl_threshold = float(kl_threshold)
        if not np.isfinite(self._kl_threshold) or self._kl_threshold < 0.0:
            raise ValueError(
                f"kl_threshold must be finite and >= 0, got {kl_threshold}"
            )

        target = (
            analysis_input.model.num_layers
            if final_layer_id is None
            else int(final_layer_id)
        )
        if target not in analysis_input.layer_ids:
            raise ValueError(
                f"final_layer_id {target} not present in input layer_ids {analysis_input.layer_ids}"
            )
        self._final_layer_id = target
        self._jacobians = _validate_jacobians(
            jacobians, analysis_input.model.hidden_size
        )
        self._monitored_layers = _resolve_monitored_layers(
            monitored_layers, analysis_input.layer_ids, self._jacobians, target
        )
        self._vocab_size: int | None = None

    def _eval_head(self, hidden: np.ndarray) -> np.ndarray:
        logits = np.asarray(self._head_fn(hidden), dtype=np.float64)
        if (
            logits.ndim != 2
            or logits.shape[0] != hidden.shape[0]
            or logits.shape[1] < 1
        ):
            raise ValueError(
                f"head_fn returned shape {logits.shape}, expected ({hidden.shape[0]}, V>=1)"
            )
        if self._vocab_size is None:
            self._vocab_size = logits.shape[1]
        elif logits.shape[1] != self._vocab_size:
            raise ValueError(
                f"head_fn vocab size changed from {self._vocab_size} to {logits.shape[1]}"
            )
        if not np.isfinite(logits).all():
            raise ValueError("head_fn returned non-finite logits")
        return _log_softmax(logits)

    def run_analysis(self) -> JacobianLensTrajectoryOutput:
        self._vocab_size = None
        n_prompts = len(self._input.rows)
        final_log_probs = self._eval_head(self._input.layer(self._final_layer_id))
        final_ent, final_margin, final_top1_p, final_top1_id = _entropy_margin_top1(
            final_log_probs
        )

        per_layer: list[LayerTrajectoryMetrics] = []
        jlens_kl_mat: list[np.ndarray] = []
        ll_kl_mat: list[np.ndarray] = []
        jlens_ent_mat: list[np.ndarray] = []
        jlens_agree_mat: list[np.ndarray] = []
        first_jl_lp: np.ndarray | None = None
        last_jl_lp: np.ndarray | None = None

        for lid in self._monitored_layers:
            h_l = self._input.layer(lid)
            ll_lp = self._eval_head(h_l)
            ll_ent, _, _, _ = _entropy_margin_top1(ll_lp)
            ll_kl = _kl_divergence(final_log_probs, ll_lp)

            if lid == self._final_layer_id:
                jl_lp = final_log_probs
            else:
                transported = h_l.astype(np.float32) @ self._jacobians[lid].T
                jl_lp = self._eval_head(transported)
            jl_ent, jl_margin, jl_top1_p, jl_top1_id = _entropy_margin_top1(jl_lp)
            jl_kl = _kl_divergence(final_log_probs, jl_lp)
            kl_gain = ll_kl - jl_kl
            agrees = jl_top1_id == final_top1_id

            per_layer.append(
                LayerTrajectoryMetrics(
                    layer_id=lid,
                    jlens_entropy=jl_ent.tolist(),
                    jlens_margin=jl_margin.tolist(),
                    jlens_top1_prob=jl_top1_p.tolist(),
                    jlens_kl_to_final=jl_kl.tolist(),
                    logit_lens_entropy=ll_ent.tolist(),
                    logit_lens_kl_to_final=ll_kl.tolist(),
                    jlens_kl_gain=kl_gain.tolist(),
                    jlens_top1_agrees_final=[bool(x) for x in agrees],
                )
            )
            jlens_kl_mat.append(jl_kl)
            ll_kl_mat.append(ll_kl)
            jlens_ent_mat.append(jl_ent)
            jlens_agree_mat.append(agrees)
            if first_jl_lp is None:
                first_jl_lp = jl_lp
            last_jl_lp = jl_lp

        xs = np.asarray(self._monitored_layers, dtype=np.float64)
        jl_kl_arr = np.stack(jlens_kl_mat, axis=1)
        ll_kl_arr = np.stack(ll_kl_mat, axis=1)
        jl_ent_arr = np.stack(jlens_ent_mat, axis=1)
        jl_agree_arr = np.stack(jlens_agree_mat, axis=1)

        jl_kl_auc = _layer_mean_trapezoid(jl_kl_arr, xs)
        ll_kl_auc = _layer_mean_trapezoid(ll_kl_arr, xs)
        if len(xs) >= 2 and first_jl_lp is not None and last_jl_lp is not None:
            early_late_jsd = _js_divergence(first_jl_lp, last_jl_lp)
        else:
            early_late_jsd = np.zeros(n_prompts, dtype=np.float64)

        ent_slope = _linear_slope(xs, jl_ent_arr)
        sentinel = float(self._final_layer_id + 1)

        prompt_features: list[dict[str, float]] = []
        for i in range(n_prompts):
            conv = sentinel
            for j, lid in enumerate(self._monitored_layers):
                if jl_kl_arr[i, j] <= self._kl_threshold:
                    conv = float(lid)
                    break
            agree_layer = sentinel
            for j, lid in enumerate(self._monitored_layers):
                if jl_agree_arr[i, j]:
                    agree_layer = float(lid)
                    break
            feat: dict[str, float] = {
                "final_entropy": float(final_ent[i]),
                "final_margin": float(final_margin[i]),
                "final_top1_prob": float(final_top1_p[i]),
                "jlens_kl_auc": float(jl_kl_auc[i]),
                "logit_lens_kl_auc": float(ll_kl_auc[i]),
                "jlens_mean_kl_gain": float(np.mean(ll_kl_arr[i] - jl_kl_arr[i])),
                "jlens_convergence_layer": conv,
                "jlens_top1_agree_layer": agree_layer,
                "jlens_entropy_slope": float(ent_slope[i]),
                "jlens_early_late_jsd": float(early_late_jsd[i]),
            }
            for j, lid in enumerate(self._monitored_layers):
                feat[f"jlens_kl_L{lid}"] = float(jl_kl_arr[i, j])
                feat[f"jlens_H_L{lid}"] = float(jl_ent_arr[i, j])
                feat[f"jlens_kl_gain_L{lid}"] = float(ll_kl_arr[i, j] - jl_kl_arr[i, j])
            prompt_features.append(feat)

        summary = {
            "mean_jlens_kl_auc": float(np.mean(jl_kl_auc)),
            "mean_logit_lens_kl_auc": float(np.mean(ll_kl_auc)),
            "mean_jlens_kl_gain": float(np.mean(ll_kl_arr - jl_kl_arr)),
            "mean_convergence_layer": float(
                np.mean([f["jlens_convergence_layer"] for f in prompt_features])
            ),
            "mean_early_late_jsd": float(np.mean(early_late_jsd)),
        }
        return JacobianLensTrajectoryOutput(
            schema=TRAJECTORY_SCHEMA,
            task_ids=[row.task_id for row in self._input.rows],
            monitored_layers=list(self._monitored_layers),
            final_layer_id=self._final_layer_id,
            kl_threshold=self._kl_threshold,
            per_layer=per_layer,
            prompt_features=prompt_features,
            summary=summary,
        )
