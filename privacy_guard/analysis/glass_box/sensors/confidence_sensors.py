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

"""Fast forward-pass white-box sensors from readout logits and decoder residuals.

All functions operate on readout-position slices (``[batch, vocab]`` logits or
``[batch, hidden]`` residuals) rather than full sequence tensors, avoiding
O(batch * seq_len * vocab) memory blow-up during prefill or early-turn prefix
scoring.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

_EPS = 1e-30
_NORM_EPS = 1e-8


@dataclass(frozen=True)
class LogitConfidenceBatch:
    """Per-example confidence and uncertainty scalars from ``[B, V]`` logits."""

    entropy_nats: list[float]
    entropy_bits: list[float]
    normalized_entropy: list[float]
    perplexity: list[float]
    renyi2_entropy: list[float]
    top1_prob: list[float]
    top1_logit: list[float]
    top2_logit: list[float]
    logit_margin: list[float]
    prob_margin: list[float]
    top5_mass: list[float]
    top10_mass: list[float]
    top_token_ids: list[list[int]]
    top_logits: list[list[float]]
    top_probs: list[list[float]]


@dataclass(frozen=True)
class LogitLensTrajectoryBatch:
    """Per-example multi-layer logit-lens convergence trajectory summaries."""

    layer_ids: tuple[int, ...]
    stabilization_layer: list[int | None]
    stabilization_depth_frac: list[float]
    mean_kl_to_final: list[float]
    mean_jsd_to_final: list[float]
    auc_kl_trajectory: list[float]
    entropy_drop_early_to_late: list[float]
    per_layer_entropy: list[list[float]]
    per_layer_kl_to_final: list[list[float]]
    per_layer_top1_matches_final: list[list[bool]]
    per_layer_final_top1_prob: list[list[float]]


@dataclass(frozen=True)
class ResidualGeometryBatch:
    """Per-example residual-stream norm and trajectory geometry summaries."""

    layer_ids: tuple[int, ...]
    per_layer_norm: list[list[float]]
    mean_adjacent_cosine: list[float]
    mean_adjacent_rel_step: list[float]
    total_drift: list[float]
    mid_to_late_cosine: list[float]


def _safe_xlogx_sum(probs: torch.Tensor, log_terms: torch.Tensor) -> torch.Tensor:
    """Compute ``sum(probs * log_terms, dim=-1)`` safely when ``probs == 0`` and ``log_terms == -inf``."""
    prod = torch.where(probs > 0.0, probs * log_terms, torch.zeros_like(probs))
    return prod.sum(dim=-1)


def compute_logit_confidence(
    logits: torch.Tensor, top_k: int = 5
) -> LogitConfidenceBatch:
    """Compute vectorized next-token confidence/uncertainty metrics on ``[B, V]`` logits."""
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError(f"expected [B, V] logits with B>=1, V>=2; got {logits.shape}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    z = logits.detach().float()
    vocab = z.shape[-1]
    if not bool(torch.isfinite(z).all()):
        raise ValueError("logits contain NaN or inf")

    log_p = torch.log_softmax(z, dim=-1)
    p = log_p.exp()
    entropy_nats = (-_safe_xlogx_sum(p, log_p)).clamp(min=0.0)
    entropy_bits = entropy_nats / math.log(2.0)
    normalized_entropy = entropy_nats / math.log(float(vocab))
    perplexity = entropy_nats.exp()
    renyi2 = (-torch.log((p * p).sum(dim=-1).clamp(min=_EPS))).clamp(min=0.0)

    k_fetch = min(vocab, max(top_k, 10))
    topk_vals, topk_ids = torch.topk(z, k=k_fetch, dim=-1)
    topk_probs = torch.gather(p, dim=-1, index=topk_ids)
    k_5 = min(5, k_fetch)
    k_10 = min(10, k_fetch)
    k_ret = min(top_k, k_fetch)

    return LogitConfidenceBatch(
        entropy_nats=entropy_nats.cpu().tolist(),
        entropy_bits=entropy_bits.cpu().tolist(),
        normalized_entropy=normalized_entropy.cpu().tolist(),
        perplexity=perplexity.cpu().tolist(),
        renyi2_entropy=renyi2.cpu().tolist(),
        top1_prob=topk_probs[:, 0].cpu().tolist(),
        top1_logit=topk_vals[:, 0].cpu().tolist(),
        top2_logit=topk_vals[:, 1].cpu().tolist(),
        logit_margin=(topk_vals[:, 0] - topk_vals[:, 1]).cpu().tolist(),
        prob_margin=(topk_probs[:, 0] - topk_probs[:, 1]).cpu().tolist(),
        top5_mass=topk_probs[:, :k_5].sum(dim=-1).cpu().tolist(),
        top10_mass=topk_probs[:, :k_10].sum(dim=-1).cpu().tolist(),
        top_token_ids=topk_ids[:, :k_ret].cpu().tolist(),
        top_logits=topk_vals[:, :k_ret].cpu().tolist(),
        top_probs=topk_probs[:, :k_ret].cpu().tolist(),
    )


def _stabilization_layer(
    layer_ids: Sequence[int], matches: Sequence[bool]
) -> int | None:
    """Earliest layer whose top-1 matches final and stays matched; None if unstabilized."""
    if not matches or not matches[-1]:
        return None
    stab = layer_ids[-1]
    for idx in range(len(layer_ids) - 1, -1, -1):
        if matches[idx]:
            stab = layer_ids[idx]
        else:
            break
    return int(stab)


def _trapezoid_area(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2:
        return 0.0
    area = 0.0
    for i in range(len(xs) - 1):
        area += 0.5 * (ys[i] + ys[i + 1]) * (xs[i + 1] - xs[i])
    return area


def _stack_layer_divergences(
    layer_logits: Mapping[int, torch.Tensor],
    sorted_layers: tuple[int, ...],
    final_z: torch.Tensor,
) -> tuple[
    list[list[float]],
    list[list[float]],
    list[list[float]],
    list[list[bool]],
    list[list[float]],
]:
    """Compute per-layer divergence metrics on-device and transfer once per metric."""
    batch_size, vocab = final_z.shape
    final_log_p = torch.log_softmax(final_z, dim=-1)
    final_p = final_log_p.exp()
    final_top1 = final_z.argmax(dim=-1)

    ents, kls, jsds, matches, fprobs = [], [], [], [], []
    for lyr in sorted_layers:
        z_l = layer_logits[lyr].detach().float().to(final_z.device)
        if z_l.shape != (batch_size, vocab):
            raise ValueError(
                f"layer {lyr} logits shape {z_l.shape} != {(batch_size, vocab)}"
            )
        if not bool(torch.isfinite(z_l).all()):
            raise ValueError(f"layer {lyr} logits contain NaN or inf")
        log_p_l = torch.log_softmax(z_l, dim=-1)
        p_l = log_p_l.exp()
        ent = (-_safe_xlogx_sum(p_l, log_p_l)).clamp(min=0.0)
        kl = _safe_xlogx_sum(final_p, final_log_p - log_p_l).clamp(min=0.0)
        m_p = 0.5 * (final_p + p_l)
        log_m = torch.log(m_p.clamp(min=_EPS))
        jsd = (
            0.5
            * (
                _safe_xlogx_sum(final_p, final_log_p - log_m)
                + _safe_xlogx_sum(p_l, log_p_l - log_m)
            )
        ).clamp(min=0.0)
        ents.append(ent)
        kls.append(kl)
        jsds.append(jsd)
        matches.append(z_l.argmax(dim=-1) == final_top1)
        fprobs.append(
            torch.gather(p_l, dim=-1, index=final_top1.unsqueeze(-1)).squeeze(-1)
        )

    return (
        torch.stack(ents, dim=1).cpu().tolist(),
        torch.stack(kls, dim=1).cpu().tolist(),
        torch.stack(jsds, dim=1).cpu().tolist(),
        torch.stack(matches, dim=1).cpu().tolist(),
        torch.stack(fprobs, dim=1).cpu().tolist(),
    )


def compute_logit_lens_trajectory(
    layer_logits: Mapping[int, torch.Tensor],
    final_logits: torch.Tensor,
    max_layer_id: int | None = None,
) -> LogitLensTrajectoryBatch:
    """Compute multi-layer logit-lens divergence and prediction-depth trajectories.

    ``max_layer_id`` is the highest layer index in the caller's numbering scheme
    (e.g. ``num_layers - 1`` for 0-based decoder blocks or ``num_layers`` for
    boundary indices); defaults to ``max(layer_logits)``. ``mean_kl_to_final``
    and ``mean_jsd_to_final`` average over all supplied layers strictly below
    ``max_layer_id`` (or all layers when only ``max_layer_id`` is supplied).
    """
    if not layer_logits:
        raise ValueError("layer_logits must be non-empty")
    if (
        final_logits.ndim != 2
        or final_logits.shape[0] == 0
        or final_logits.shape[1] < 2
    ):
        raise ValueError(
            f"expected [B, V] final_logits with B>=1, V>=2; got {final_logits.shape}"
        )
    sorted_layers = tuple(sorted(layer_logits))
    if sorted_layers[0] < 0:
        raise ValueError(f"layer ids must be non-negative, got {sorted_layers}")
    if max_layer_id is not None and max_layer_id < sorted_layers[-1]:
        raise ValueError(
            f"layer id {sorted_layers[-1]} exceeds max_layer_id={max_layer_id}"
        )

    final_z = final_logits.detach().float()
    if not bool(torch.isfinite(final_z).all()):
        raise ValueError("final_logits contain NaN or inf")

    max_layer = sorted_layers[-1] if max_layer_id is None else max_layer_id
    denom = float(max(max_layer, 1))
    norm_depths = [lyr / denom for lyr in sorted_layers]

    per_ent, per_kl, per_jsd, per_match, per_fprob = _stack_layer_divergences(
        layer_logits, sorted_layers, final_z
    )
    avg_indices = [i for i, lyr in enumerate(sorted_layers) if lyr < max_layer] or list(
        range(len(sorted_layers))
    )

    stab_layers: list[int | None] = []
    stab_fracs: list[float] = []
    mean_kls: list[float] = []
    mean_jsds: list[float] = []
    auc_kls: list[float] = []
    ent_drops: list[float] = []
    for row_ent, row_kl, row_jsd, row_match in zip(
        per_ent, per_kl, per_jsd, per_match, strict=True
    ):
        stab = _stabilization_layer(sorted_layers, row_match)
        stab_layers.append(stab)
        stab_fracs.append(1.0 if stab is None else stab / denom)
        mean_kls.append(sum(row_kl[i] for i in avg_indices) / len(avg_indices))
        mean_jsds.append(sum(row_jsd[i] for i in avg_indices) / len(avg_indices))
        auc_kls.append(_trapezoid_area(norm_depths, row_kl))
        ent_drops.append(row_ent[0] - row_ent[-1])

    return LogitLensTrajectoryBatch(
        layer_ids=sorted_layers,
        stabilization_layer=stab_layers,
        stabilization_depth_frac=stab_fracs,
        mean_kl_to_final=mean_kls,
        mean_jsd_to_final=mean_jsds,
        auc_kl_trajectory=auc_kls,
        entropy_drop_early_to_late=ent_drops,
        per_layer_entropy=per_ent,
        per_layer_kl_to_final=per_kl,
        per_layer_top1_matches_final=per_match,
        per_layer_final_top1_prob=per_fprob,
    )


def compute_residual_geometry(
    layer_residuals: Mapping[int, torch.Tensor],
) -> ResidualGeometryBatch:
    """Compute residual norm and layer-to-layer representation drift from ``{layer: [B, D]}``."""
    if not layer_residuals:
        raise ValueError("layer_residuals must be non-empty")
    sorted_layers = tuple(sorted(layer_residuals))
    first = layer_residuals[sorted_layers[0]].detach().float()
    if first.ndim != 2 or first.shape[0] == 0 or first.shape[1] == 0:
        raise ValueError(
            f"expected [B, D] residuals with B>=1, D>=1; got {first.shape}"
        )
    device = first.device
    tensors = [
        layer_residuals[lyr].detach().float().to(device) for lyr in sorted_layers
    ]
    for lyr, tensor in zip(sorted_layers, tensors, strict=True):
        if tensor.shape != first.shape:
            raise ValueError(f"layer {lyr} shape {tensor.shape} != {first.shape}")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"layer {lyr} residuals contain NaN or inf")

    batch_size = first.shape[0]
    per_layer_norm = (
        torch.stack([t.norm(dim=-1) for t in tensors], dim=1).cpu().tolist()
    )
    if len(tensors) == 1:
        return ResidualGeometryBatch(
            layer_ids=sorted_layers,
            per_layer_norm=per_layer_norm,
            mean_adjacent_cosine=[1.0] * batch_size,
            mean_adjacent_rel_step=[0.0] * batch_size,
            total_drift=[0.0] * batch_size,
            mid_to_late_cosine=[1.0] * batch_size,
        )

    cos_sum = torch.zeros(batch_size, device=device)
    step_sum = torch.zeros(batch_size, device=device)
    for prev_t, next_t in zip(tensors[:-1], tensors[1:]):
        cos_sum = cos_sum + torch.nn.functional.cosine_similarity(
            prev_t, next_t, dim=-1, eps=_NORM_EPS
        )
        step_sum = step_sum + (
            (next_t - prev_t).norm(dim=-1) / prev_t.norm(dim=-1).clamp(min=_NORM_EPS)
        )
    n_edges = float(len(tensors) - 1)
    mid_idx = (len(tensors) - 1) // 2
    total_drift = 1.0 - torch.nn.functional.cosine_similarity(
        tensors[0], tensors[-1], dim=-1, eps=_NORM_EPS
    )
    mid_late_cos = torch.nn.functional.cosine_similarity(
        tensors[mid_idx], tensors[-1], dim=-1, eps=_NORM_EPS
    )
    return ResidualGeometryBatch(
        layer_ids=sorted_layers,
        per_layer_norm=per_layer_norm,
        mean_adjacent_cosine=(cos_sum / n_edges).cpu().tolist(),
        mean_adjacent_rel_step=(step_sum / n_edges).cpu().tolist(),
        total_drift=total_drift.cpu().tolist(),
        mid_to_late_cosine=mid_late_cos.cpu().tolist(),
    )


def compute_prefix_shift(
    prefill_metrics: Mapping[str, float],
    prefix_metrics: Mapping[str, float],
) -> dict[str, float]:
    """Compute on-policy confusion/confidence shifts from turn-0 prefill to turn-k prefix."""
    shift: dict[str, float] = {}
    for key in (
        "entropy_nats",
        "logit_margin",
        "top1_prob",
        "stabilization_depth_frac",
        "mean_kl_to_final",
        "total_drift",
    ):
        if key in prefill_metrics and key in prefix_metrics:
            shift[f"delta_{key}"] = float(prefix_metrics[key] - prefill_metrics[key])
    if "entropy_nats" in prefill_metrics and "entropy_nats" in prefix_metrics:
        denom = max(float(prefill_metrics["entropy_nats"]), 1e-2)
        shift["entropy_ratio_prefix_over_prefill"] = float(
            prefix_metrics["entropy_nats"] / denom
        )
    return shift
