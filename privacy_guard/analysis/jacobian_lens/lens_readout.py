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
"""Layer x position readout for the experimental Jacobian lens.

Each cell decodes a post-block residual through the model's own native head,
either after the fitted ``J_l`` transport (J-lens) or directly (logit lens),
and ranks the complete vocabulary with :mod:`preview_ranking`, so cells match
the ``privacyguard.jlens_preview/v1`` receipt. Only top-k entries and the
full-vocabulary ranks of tracked token IDs leave this module; residuals and
full logits stay with the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from privacy_guard.analysis.jacobian_lens import preview_ranking
from privacy_guard.analysis.jacobian_lens.lens_fitting import (
    JacobianLens,
    LensModel,
    ResidualEdit,
    ResidualHooks,
)
from privacy_guard.analysis.jacobian_lens.preview_schema import CellReadout

Decode = Callable[[Sequence[int]], str]


@dataclass(frozen=True)
class TrackedToken:
    """One surface form of a tracked concept; multi-token forms track their
    first token and say so."""

    concept: str
    surface: str
    token_id: int
    token_ids: tuple[int, ...]
    single_token: bool


def resolve_tracked(
    encode_no_special: Callable[[str], Sequence[int]],
    concepts: Mapping[str, Sequence[str]],
) -> list[TrackedToken]:
    """Tokenize every surface form (no special tokens) of every concept."""
    tracked: list[TrackedToken] = []
    for concept, surfaces in concepts.items():
        for surface in surfaces:
            ids = tuple(int(i) for i in encode_no_special(surface))
            if not ids:
                raise ValueError(f"surface {surface!r} encodes to no tokens")
            tracked.append(TrackedToken(concept, surface, ids[0], ids, len(ids) == 1))
    return tracked


def full_vocab_ranks(scores: torch.Tensor, token_ids: Sequence[int]) -> list[int]:
    """1-based ranks over the whole vocabulary; equal scores rank by ascending ID."""
    if scores.ndim != 1 or not bool(torch.isfinite(scores).all()):
        raise ValueError("expected finite [V] scores")
    ids = torch.arange(scores.numel(), device=scores.device)
    ranks = []
    for token in token_ids:
        value = scores[token]
        ahead = (scores > value) | ((scores == value) & (ids < token))
        ranks.append(int(ahead.sum()) + 1)
    return ranks


def rank_scores(
    scores: torch.Tensor, tracked_ids: Sequence[int], top_k: int, decode: Decode
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Top-k and tracked ``{token_id, text, score, rank, ties}`` entries ranked by
    :func:`preview_ranking.rank_scores`; ``top_k=0`` returns tracked entries only."""
    unique = list(dict.fromkeys(int(t) for t in tracked_ids))
    top, tracked = preview_ranking.rank_scores(
        scores.float(), unique, max(top_k, 1), lambda t: decode([t])
    )
    return [asdict(t) for t in top[:top_k]], [asdict(t) for t in tracked]


@torch.no_grad()
def capture_residuals(
    model: LensModel,
    input_ids: torch.Tensor,
    layers: Sequence[int],
    *,
    edits: Mapping[int, ResidualEdit] | None = None,
) -> dict[int, torch.Tensor]:
    """Post-block residuals ``{layer: [T, d_model]}`` of one ``[1, T]`` input."""
    with ResidualHooks(model.layers, record=layers, edits=edits) as hooks:
        model.forward(input_ids)
    return {k: hooks.activations[k][0].detach() for k in layers}


def native_head(
    model: LensModel, dtype: torch.dtype
) -> Callable[[torch.Tensor], torch.Tensor]:
    """``model.unembed`` on inputs cast to the residual dtype, so fp32 J-lens
    transports reach a low-precision native head in its own dtype."""
    return lambda residual: model.unembed(residual.to(dtype))


@torch.no_grad()
def readout_cells(
    model: LensModel,
    lens: JacobianLens | None,
    residuals: Mapping[int, torch.Tensor],
    *,
    positions: Sequence[int],
    tracked_ids: Sequence[int],
    top_k: int,
    decode: Decode,
    head: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> list[dict[str, Any]]:
    """J-lens and logit-lens cells for every recorded layer and position.

    ``head`` decodes residuals (default ``model.unembed``); pass a monotone
    higher-precision equivalent of the native head to avoid low-precision ties.
    The target layer (``n_layers - 1``) has the identity transport, so its
    J-lens cell is the head on the final residual.
    """
    target = model.n_layers - 1
    if lens is not None and lens.target_layer not in (None, target):
        raise ValueError(
            f"lens targets layer {lens.target_layer}; readout assumes the final layer"
        )
    dtype = next(iter(residuals.values())).dtype if residuals else torch.float32
    decode_head = head or native_head(model, dtype)
    unique = list(dict.fromkeys(int(t) for t in tracked_ids))
    cells: list[dict[str, Any]] = []
    for layer in sorted(residuals):
        h = residuals[layer][list(positions)]
        heads: dict[str, torch.Tensor | str] = {"logit_lens": decode_head(h).float()}
        if lens is None:
            heads["jlens"] = "no lens supplied"
        elif layer == target:
            heads["jlens"] = heads["logit_lens"]
        elif layer in lens.jacobians:
            heads["jlens"] = decode_head(lens.transport(h, layer)).float()
        else:
            heads["jlens"] = "layer not in the fitted lens"
        for method, scores in heads.items():
            for row, position in enumerate(positions):
                if isinstance(scores, str):
                    cell = CellReadout(
                        method,
                        layer,
                        position,
                        "unavailable",
                        unavailable_reason=scores,
                    )
                else:
                    cell = preview_ranking.cell_from_scores(
                        method,
                        layer,
                        position,
                        scores[row],
                        unique,
                        top_k,
                        lambda t: decode([t]),
                    )
                cells.append(asdict(cell))
    return cells


@torch.no_grad()
def greedy_continuation(
    native_logits: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_ids: Sequence[int] = (),
) -> tuple[list[int], torch.Tensor]:
    """Greedy tokens from the model's native forward (no teacher forcing).

    ``native_logits`` maps ``[1, T]`` ids to ``[1, T, V]`` logits. Returns the
    new token IDs and the first step's next-token logits ``[V]``.
    """
    ids = input_ids
    new: list[int] = []
    first: torch.Tensor | None = None
    for _ in range(max_new_tokens):
        step = native_logits(ids)[0, -1].float()
        first = step if first is None else first
        token = int(torch.sort(step, descending=True, stable=True).indices[0])
        new.append(token)
        if token in stop_ids:
            break
        ids = torch.cat([ids, ids.new_tensor([[token]])], dim=1)
    if first is None:
        raise ValueError("max_new_tokens must be >= 1")
    return new, first


@torch.no_grad()
def head_parity(
    model: LensModel,
    native_logits: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
) -> dict[str, Any]:
    """Compare ``unembed(final residual)`` from hooks with native forward logits."""
    final = capture_residuals(model, input_ids, [model.n_layers - 1])[
        model.n_layers - 1
    ]
    ours = model.unembed(final).float()
    native = native_logits(input_ids)[0].float().to(ours.device)
    top_ours = torch.sort(ours, dim=-1, descending=True, stable=True).indices[:, 0]
    top_native = torch.sort(native, dim=-1, descending=True, stable=True).indices[:, 0]
    return {
        "positions": int(ours.shape[0]),
        "max_abs_logit_diff": float((ours - native).abs().max()),
        "top1_agreement": int((top_ours == top_native).sum()),
    }


def tracked_to_dicts(tracked: Sequence[TrackedToken]) -> list[dict[str, Any]]:
    return [
        {**asdict(t), "token_ids": list(t.token_ids), "text": t.surface}
        for t in tracked
    ]


@dataclass(frozen=True)
class PositionReadoutMetrics:
    """Scalar full-vocab confidence and final-layer alignment for one readout cell."""

    batch_index: int
    method: str
    layer: int
    position_index: int
    position_label: str
    entropy_nats: float
    top1_token_id: int
    top1_prob: float
    logit_margin: float
    prob_margin: float
    topk_mass: float
    residual_norm: float
    kl_to_final_nats: float | None
    top1_agrees_with_final: bool | None


@dataclass(frozen=True)
class PrefixDeltaMetrics:
    """Scalar shift between two readout positions (e.g. prefill -> early prefix)."""

    batch_index: int
    method: str
    layer: int
    src_position_index: int
    dst_position_index: int
    src_label: str
    dst_label: str
    entropy_delta_nats: float
    logit_margin_delta: float
    prob_margin_delta: float
    topk_mass_delta: float
    kl_to_final_delta_nats: float | None
    residual_norm_ratio: float | None
    top1_changed: bool


@dataclass(frozen=True)
class FastReadoutSummary:
    """Pure forward-pass scalar summary across layers, readout positions and deltas."""

    top_k: int
    metrics: tuple[PositionReadoutMetrics, ...]
    jlens_kl_gains: tuple[dict[str, Any], ...]
    prefix_deltas: tuple[PrefixDeltaMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "metrics": [asdict(m) for m in self.metrics],
            "jlens_kl_gains": [dict(row) for row in self.jlens_kl_gains],
            "prefix_deltas": [asdict(d) for d in self.prefix_deltas],
        }


def _score_distribution_stats(
    scores: torch.Tensor, top_k: int
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Vectorized float32 confidence statistics over ``[B, P, V]`` logits."""
    logits = scores.float()
    if logits.shape[-1] < 1:
        raise ValueError("expected non-empty vocabulary dimension")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("expected finite readout logits")
    vocab_size = logits.shape[-1]
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    zero = torch.zeros_like(probs)
    entropy = (
        -(torch.where(probs > 0, probs * log_probs, zero)).sum(dim=-1).clamp_min(0.0)
    )
    k_eff = min(top_k, vocab_size)
    top_n = max(k_eff, 2) if vocab_size >= 2 else 1
    top_vals, top_ids = logits.topk(top_n, dim=-1)
    top_probs = probs.gather(-1, top_ids)
    # Deterministic lowest-token-ID tie breaking matching full_vocab_ranks / preview_ranking.
    vocab_ids = torch.arange(vocab_size, device=logits.device)
    top1_ids = torch.where(logits == top_vals[..., :1], vocab_ids, vocab_size).amin(
        dim=-1
    )
    top1_prob = top_probs[..., 0]
    topk_mass = top_probs[..., :k_eff].sum(dim=-1)
    if vocab_size >= 2:
        logit_margin = top_vals[..., 0] - top_vals[..., 1]
        prob_margin = top_probs[..., 0] - top_probs[..., 1]
    else:
        logit_margin = torch.zeros_like(top1_prob)
        prob_margin = top1_prob
    return (
        probs,
        log_probs,
        entropy,
        top1_ids,
        top1_prob,
        logit_margin,
        prob_margin,
        topk_mass,
    )


def _kl_divergence(
    ref_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    cand_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Forward KL ``KL(ref || cand)`` over ``[B, P, V]`` distributions, safe at 0."""
    cand_aligned = cand_log_probs.to(ref_probs.device)
    zero = torch.zeros_like(ref_probs)
    terms = torch.where(ref_probs > 0, ref_probs * (ref_log_probs - cand_aligned), zero)
    kl = terms.sum(dim=-1).clamp_min(0.0)
    if not bool(torch.isfinite(kl).all()):
        raise ValueError("non-finite KL divergence from extreme readout logits")
    return kl


def _standardize_residuals(
    residuals: Mapping[int, torch.Tensor],
) -> tuple[dict[int, torch.Tensor], int, int]:
    if not residuals:
        raise ValueError("residuals must be non-empty")
    standardized: dict[int, torch.Tensor] = {}
    batch_size: int | None = None
    num_positions: int | None = None
    d_model: int | None = None
    for layer, tensor in residuals.items():
        if tensor.dim() == 2:
            t3 = tensor.unsqueeze(0)
        elif tensor.dim() == 3:
            t3 = tensor
        else:
            raise ValueError(
                f"layer {layer} residual must be [P, D] or [B, P, D], "
                f"got {tuple(tensor.shape)}"
            )
        b, p, d = t3.shape
        if b < 1 or p < 1:
            raise ValueError(f"layer {layer} residual has empty batch or positions")
        if batch_size is None:
            batch_size, num_positions, d_model = b, p, d
        elif (b, p, d) != (batch_size, num_positions, d_model):
            raise ValueError(
                f"layer {layer} residual shape {(b, p, d)} != "
                f"{(batch_size, num_positions, d_model)}"
            )
        standardized[layer] = t3
    assert batch_size is not None and num_positions is not None
    return standardized, batch_size, num_positions


def _compute_prefix_deltas(
    metrics: Sequence[PositionReadoutMetrics],
    by_key: Mapping[tuple[int, str, int, int], PositionReadoutMetrics],
    batch_size: int,
    labels: Sequence[str],
    delta_pairs: Sequence[tuple[int, int]],
) -> list[PrefixDeltaMetrics]:
    deltas: list[PrefixDeltaMetrics] = []
    if not delta_pairs:
        return deltas
    method_layers = sorted({(m.method, m.layer) for m in metrics})
    for method, layer in method_layers:
        for b in range(batch_size):
            for src_idx, dst_idx in delta_pairs:
                src = by_key[(b, method, layer, src_idx)]
                dst = by_key[(b, method, layer, dst_idx)]
                kl_delta = (
                    None
                    if src.kl_to_final_nats is None or dst.kl_to_final_nats is None
                    else dst.kl_to_final_nats - src.kl_to_final_nats
                )
                ratio = (
                    dst.residual_norm / src.residual_norm
                    if src.residual_norm > 0.0
                    else None
                )
                deltas.append(
                    PrefixDeltaMetrics(
                        batch_index=b,
                        method=method,
                        layer=layer,
                        src_position_index=src_idx,
                        dst_position_index=dst_idx,
                        src_label=labels[src_idx],
                        dst_label=labels[dst_idx],
                        entropy_delta_nats=dst.entropy_nats - src.entropy_nats,
                        logit_margin_delta=dst.logit_margin - src.logit_margin,
                        prob_margin_delta=dst.prob_margin - src.prob_margin,
                        topk_mass_delta=dst.topk_mass - src.topk_mass,
                        kl_to_final_delta_nats=kl_delta,
                        residual_norm_ratio=ratio,
                        top1_changed=dst.top1_token_id != src.top1_token_id,
                    )
                )
    return deltas


_DistStats = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _collect_layer_readout(
    layer: int,
    target: int,
    h: torch.Tensor,
    lens: JacobianLens | None,
    decode_head: Callable[[torch.Tensor], torch.Tensor],
    final_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    top_k: int,
    labels: Sequence[str],
    precomputed_logit_stats: _DistStats | None = None,
) -> tuple[list[PositionReadoutMetrics], list[dict[str, Any]]]:
    batch_size, num_positions = h.shape[:2]
    norms = h.float().norm(dim=-1)
    logit_stats = (
        precomputed_logit_stats
        if precomputed_logit_stats is not None
        else _score_distribution_stats(decode_head(h), top_k)
    )
    candidates: list[tuple[str, _DistStats]] = [("logit_lens", logit_stats)]
    if lens is not None:
        if layer == target:
            candidates.append(("jlens", logit_stats))
        elif layer in lens.jacobians:
            flat = h.reshape(-1, h.shape[-1])
            transported = lens.transport(flat, layer).reshape_as(h)
            candidates.append(
                ("jlens", _score_distribution_stats(decode_head(transported), top_k))
            )
    norms_list: list[list[float]] = norms.cpu().tolist()
    rows: list[PositionReadoutMetrics] = []
    kl_by_method: dict[str, list[list[float]]] = {}
    for method, stats in candidates:
        _, log_p, ent, t1, p1, l_marg, p_marg, tk_mass = stats
        kl_list: list[list[float]] | None = None
        agree_list: list[list[bool]] | None = None
        if final_ref is not None:
            kl_tensor = (
                torch.zeros_like(ent)
                if layer == target
                else _kl_divergence(final_ref[0], final_ref[1], log_p)
            )
            kl_list = kl_tensor.cpu().tolist()
            agree_list = (t1.to(final_ref[2].device) == final_ref[2]).cpu().tolist()
            kl_by_method[method] = kl_list
        ent_list, p1_list, lm_list, pm_list, tk_list = (
            torch.stack([ent, p1, l_marg, p_marg, tk_mass], dim=0).cpu().tolist()
        )
        t1_list: list[list[int]] = t1.cpu().tolist()
        for b in range(batch_size):
            for p in range(num_positions):
                rows.append(
                    PositionReadoutMetrics(
                        batch_index=b,
                        method=method,
                        layer=layer,
                        position_index=p,
                        position_label=labels[p],
                        entropy_nats=float(ent_list[b][p]),
                        top1_token_id=int(t1_list[b][p]),
                        top1_prob=float(p1_list[b][p]),
                        logit_margin=float(lm_list[b][p]),
                        prob_margin=float(pm_list[b][p]),
                        topk_mass=float(tk_list[b][p]),
                        residual_norm=float(norms_list[b][p]),
                        kl_to_final_nats=(
                            None if kl_list is None else float(kl_list[b][p])
                        ),
                        top1_agrees_with_final=(
                            None if agree_list is None else bool(agree_list[b][p])
                        ),
                    )
                )
    gains: list[dict[str, Any]] = []
    if "logit_lens" in kl_by_method and "jlens" in kl_by_method:
        ll_kl = kl_by_method["logit_lens"]
        jl_kl = kl_by_method["jlens"]
        for b in range(batch_size):
            for p in range(num_positions):
                ll_val = float(ll_kl[b][p])
                jl_val = float(jl_kl[b][p])
                gains.append(
                    {
                        "batch_index": b,
                        "layer": layer,
                        "position_index": p,
                        "position_label": labels[p],
                        "logit_lens_kl_nats": ll_val,
                        "jlens_kl_nats": jl_val,
                        "kl_gain_nats": ll_val - jl_val,
                    }
                )
    return rows, gains


@torch.no_grad()
def fast_position_readout(
    model: LensModel,
    lens: JacobianLens | None,
    residuals: Mapping[int, torch.Tensor],
    *,
    top_k: int = 5,
    position_labels: Sequence[str] | None = None,
    delta_pairs: Sequence[tuple[int, int]] = (),
    head: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> FastReadoutSummary:
    """Pure forward-pass logit-lens and pre-fitted J-lens scalar readout.

    Evaluates ``head`` only on pre-sliced ``[P, D]`` or ``[B, P, D]`` residuals
    (no backward pass, no full-sequence logit materialization) and returns
    JSON-serializable confidence, final-layer KL alignment, J-lens KL gain, and
    optional position-pair shift deltas (e.g. Turn-0 prefill -> Turn-1 prefix).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    target = model.n_layers - 1
    if lens is not None and lens.target_layer not in (None, target):
        raise ValueError(
            f"lens targets layer {lens.target_layer}; readout assumes the final layer"
        )
    standardized, batch_size, num_positions = _standardize_residuals(residuals)
    labels = (
        [f"pos_{i}" for i in range(num_positions)]
        if position_labels is None
        else list(position_labels)
    )
    if len(labels) != num_positions:
        raise ValueError(
            f"position_labels length {len(labels)} != num_positions {num_positions}"
        )
    for src_idx, dst_idx in delta_pairs:
        if not (0 <= src_idx < num_positions and 0 <= dst_idx < num_positions):
            raise ValueError(
                f"delta pair {(src_idx, dst_idx)} outside [0, {num_positions})"
            )
    dtype = next(iter(standardized.values())).dtype
    decode_head = head or native_head(model, dtype)
    final_stats: _DistStats | None = None
    final_ref: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if target in standardized:
        final_stats = _score_distribution_stats(
            decode_head(standardized[target]), top_k
        )
        final_ref = (final_stats[0], final_stats[1], final_stats[3])
    metrics: list[PositionReadoutMetrics] = []
    kl_gains: list[dict[str, Any]] = []
    for layer in sorted(standardized):
        layer_rows, layer_gains = _collect_layer_readout(
            layer,
            target,
            standardized[layer],
            lens,
            decode_head,
            final_ref,
            top_k,
            labels,
            precomputed_logit_stats=final_stats if layer == target else None,
        )
        metrics.extend(layer_rows)
        kl_gains.extend(layer_gains)
    by_key = {(m.batch_index, m.method, m.layer, m.position_index): m for m in metrics}
    deltas = _compute_prefix_deltas(metrics, by_key, batch_size, labels, delta_pairs)
    return FastReadoutSummary(
        top_k=top_k,
        metrics=tuple(metrics),
        jlens_kl_gains=tuple(kl_gains),
        prefix_deltas=tuple(deltas),
    )
