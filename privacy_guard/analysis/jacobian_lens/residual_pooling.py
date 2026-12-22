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

"""Masked multi-position residual pooling and inter-layer trajectory geometry.

Extracts fixed-width per-layer pooled representations (last real token, masked
mean, masked tail mean, and masked population token standard deviation with
``ddof=0``) plus domain-agnostic inter-layer trajectory scalars from captured
decoder residuals in one forward pass without full-vocabulary logit projection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PooledResiduals:
    """Pooled per-layer representations and inter-layer trajectory geometry.

    Each pooling dictionary maps ``layer -> [B, D]`` detached float32 tensors on
    the corresponding layer's device. ``geometry`` is a ``[B, G]`` detached
    float32 CPU tensor aligned with ``geometry_names``.
    """

    layers: tuple[int, ...]
    last: dict[int, torch.Tensor]
    mean: dict[int, torch.Tensor]
    tail_mean: dict[int, torch.Tensor]
    token_std: dict[int, torch.Tensor]
    geometry_names: tuple[str, ...]
    geometry: torch.Tensor

    def concat_layers(
        self,
        pools: Sequence[str] = ("last", "mean"),
        layers: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Concatenate selected pools and layers into a ``[B, K * D]`` CPU float32 tensor."""
        if isinstance(pools, str):
            raise ValueError(
                "pools must be a sequence of pool names, not a bare string"
            )
        selected_pools = tuple(pools)
        if not selected_pools:
            raise ValueError("pools must be non-empty")
        valid_pools = {
            "last": self.last,
            "mean": self.mean,
            "tail_mean": self.tail_mean,
            "token_std": self.token_std,
        }
        selected_layers = self.layers if layers is None else tuple(layers)
        if not selected_layers:
            raise ValueError("layers must be non-empty")
        parts: list[torch.Tensor] = []
        for pool_name in selected_pools:
            if not isinstance(pool_name, str) or pool_name not in valid_pools:
                raise ValueError(
                    f"unknown pool {pool_name!r}; expected one of {sorted(valid_pools)}"
                )
            table = valid_pools[pool_name]
            for layer in selected_layers:
                if (
                    isinstance(layer, bool)
                    or not isinstance(layer, int)
                    or layer not in table
                ):
                    raise ValueError(
                        f"layer {layer!r} not present in pooled layers {self.layers}"
                    )
                parts.append(table[layer].detach().cpu().float())
        return torch.cat(parts, dim=-1)


def _cosine_rowwise_f64(a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    a_unit = a / a.norm(dim=-1, keepdim=True).clamp_min(eps)
    b_unit = b / b.norm(dim=-1, keepdim=True).clamp_min(eps)
    return (a_unit * b_unit).sum(dim=-1).clamp(-1.0, 1.0)


def _validate_binary_mask(
    attention_mask: torch.Tensor, batch_size: int, seq_len: int
) -> None:
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be 2D [B, T], got {tuple(attention_mask.shape)}"
        )
    if tuple(attention_mask.shape) != (batch_size, seq_len):
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} != "
            f"({batch_size}, {seq_len})"
        )
    if attention_mask.dtype == torch.bool:
        return
    if attention_mask.is_floating_point() or attention_mask.is_complex():
        raise ValueError(
            f"attention_mask must be bool or integer tensor, got {attention_mask.dtype}"
        )
    if bool((attention_mask < 0).any()) or bool((attention_mask > 1).any()):
        raise ValueError("integer attention_mask values must be in {0, 1}")


def _resolve_real_mask(
    batch_size: int,
    seq_len: int,
    attention_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(real_bool [B, T], last_idx [B], real_counts [B])`` on mask device."""
    if attention_mask is None:
        real = torch.ones((batch_size, seq_len), dtype=torch.bool)
        counts = torch.full((batch_size,), seq_len, dtype=torch.long)
        last_idx = torch.full((batch_size,), seq_len - 1, dtype=torch.long)
        return real, last_idx, counts
    _validate_binary_mask(attention_mask, batch_size, seq_len)
    real = attention_mask.ne(0)
    counts = real.long().sum(dim=-1)
    if bool((counts == 0).any()):
        raise ValueError("every sequence in attention_mask must have >= 1 real token")
    positions = torch.arange(seq_len, device=real.device).unsqueeze(0)
    last_idx = torch.where(real, positions, -1).max(dim=-1).values
    return real, last_idx, counts


def _build_tail_mask(
    real: torch.Tensor, counts: torch.Tensor, tail_fraction: float
) -> torch.Tensor:
    """Boolean mask ``[B, T]`` selecting the last ``ceil(tail_fraction * n_real)`` real tokens."""
    rank = real.long().cumsum(dim=-1)
    counts_cpu = counts.cpu()
    keep = (
        torch.ceil(counts_cpu.double() * tail_fraction)
        .long()
        .clamp_min(1)
        .minimum(counts_cpu)
        .to(counts.device)
    )
    cutoff = counts - keep
    return real & (rank > cutoff.unsqueeze(-1))


def _validate_pooling_args(
    residuals: Mapping[int, torch.Tensor],
    tail_fraction: float,
    eps: float,
) -> tuple[tuple[int, ...], int, int, int, float, float]:
    if not residuals:
        raise ValueError("residuals must be non-empty")
    if (
        isinstance(tail_fraction, bool)
        or not isinstance(tail_fraction, (int, float))
        or not math.isfinite(float(tail_fraction))
        or not 0.0 < float(tail_fraction) <= 1.0
    ):
        raise ValueError(
            f"tail_fraction must be a finite number in (0, 1], got {tail_fraction!r}"
        )
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(float(eps))
        or float(eps) <= 0.0
    ):
        raise ValueError(f"eps must be a positive finite number, got {eps!r}")
    for layer in residuals:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError(f"layer key must be an int, got {type(layer).__name__}")
    ordered_layers = tuple(sorted(residuals.keys()))
    first = residuals[ordered_layers[0]]
    if first.dim() != 3:
        raise ValueError(
            f"layer {ordered_layers[0]} residual must be [B, T, D], got {tuple(first.shape)}"
        )
    batch_size, seq_len, d_model = first.shape
    if batch_size < 1 or seq_len < 1 or d_model < 1:
        raise ValueError(
            f"residual dimensions must be positive, got {tuple(first.shape)}"
        )
    for layer in ordered_layers:
        tensor = residuals[layer]
        if not tensor.is_floating_point():
            raise ValueError(
                f"layer {layer} residual must have floating dtype, got {tensor.dtype}"
            )
        if tuple(tensor.shape) != (batch_size, seq_len, d_model):
            raise ValueError(
                f"layer {layer} shape {tuple(tensor.shape)} != "
                f"({batch_size}, {seq_len}, {d_model})"
            )
    return (
        ordered_layers,
        batch_size,
        seq_len,
        d_model,
        float(tail_fraction),
        float(eps),
    )


def _sanitize_real_residuals(
    tensor: torch.Tensor, real_3d: torch.Tensor, layer: int
) -> torch.Tensor:
    """Validate finiteness and float32 range on real tokens only; zero masked positions."""
    real_vals = tensor[real_3d.expand_as(tensor)]
    if not torch.isfinite(real_vals).all():
        raise ValueError(f"layer {layer} residual contains non-finite real tokens")
    f32_max = torch.finfo(torch.float32).max
    if tensor.dtype == torch.float64 and bool((real_vals.abs() > f32_max).any()):
        raise ValueError(
            f"layer {layer} float64 residual exceeds float32 representable range"
        )
    return torch.where(real_3d, tensor, 0.0).float()


def _pool_single_layer(
    h: torch.Tensor,
    real: torch.Tensor,
    tail: torch.Tensor,
    last_idx: torch.Tensor,
    b_idx: torch.Tensor,
    counts_f: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute overflow-safe masked last, mean, tail_mean, and population std (ddof=0)."""
    real_3d = real.unsqueeze(-1)
    tail_3d = tail.unsqueeze(-1)
    tail_counts_f = tail.long().sum(dim=-1).float().clamp_min(1.0).unsqueeze(-1)
    f32_max = torch.finfo(torch.float32).max

    h_last = h[b_idx, last_idx, :]
    # Scale masked inputs to [-1, 1] first so sum and centered differences cannot overflow float32.
    row_scale = (
        torch.where(real_3d, h.abs(), 0.0).amax(dim=(1, 2), keepdim=True).clamp_min(1.0)
    )
    h_scaled = torch.where(real_3d, h / row_scale, 0.0)
    mean_scaled = h_scaled.sum(dim=1) / counts_f
    h_mean = (row_scale.squeeze(1) * mean_scaled).clamp(-f32_max, f32_max)
    tail_scaled = torch.where(tail_3d, h_scaled, 0.0).sum(dim=1) / tail_counts_f
    h_tail = (row_scale.squeeze(1) * tail_scaled).clamp(-f32_max, f32_max)

    diff_scaled = torch.where(real_3d, h_scaled - mean_scaled.unsqueeze(1), 0.0)
    var_scaled = (diff_scaled**2).sum(dim=1) / counts_f
    h_std = (row_scale.squeeze(1) * torch.sqrt(var_scaled.clamp_min(0.0))).clamp_max(
        f32_max
    )
    return h_last, h_mean, h_tail, h_std


def pool_masked_residuals(
    residuals: Mapping[int, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
    *,
    tail_fraction: float = 0.25,
    eps: float = 1e-8,
) -> PooledResiduals:
    """Pool ``[B, T, D]`` layer residuals into detached representations and geometry.

    Runs under ``torch.no_grad()`` (outputs do not carry autograd history),
    computes population token standard deviation (``ddof=0``), supports both
    left-padded and right-padded binary ``{0, 1}`` / ``bool`` masks, and handles
    multi-device layer dictionaries cleanly.
    """
    ordered_layers, batch_size, seq_len, _, tf, eps_f = _validate_pooling_args(
        residuals, tail_fraction, eps
    )
    real_base, last_idx_base, counts_base = _resolve_real_mask(
        batch_size, seq_len, attention_mask
    )
    tail_base = _build_tail_mask(real_base, counts_base, tf)
    batch_arange_base = torch.arange(batch_size)

    last_map: dict[int, torch.Tensor] = {}
    mean_map: dict[int, torch.Tensor] = {}
    tail_map: dict[int, torch.Tensor] = {}
    std_map: dict[int, torch.Tensor] = {}
    geom_names: list[str] = []
    geom_cols: list[torch.Tensor] = []

    prev_last_f64: torch.Tensor | None = None
    prev_mean_f64: torch.Tensor | None = None
    prev_layer: int | None = None

    with torch.no_grad():
        for layer in ordered_layers:
            raw = residuals[layer]
            dev = raw.device
            real_dev = real_base.to(dev)
            h = _sanitize_real_residuals(raw, real_dev.unsqueeze(-1), layer)
            h_last, h_mean, h_tail, h_std = _pool_single_layer(
                h,
                real_dev,
                tail_base.to(dev),
                last_idx_base.to(dev),
                batch_arange_base.to(dev),
                counts_base.to(dev).float().unsqueeze(-1),
            )
            last_map[layer] = h_last
            mean_map[layer] = h_mean
            tail_map[layer] = h_tail
            std_map[layer] = h_std

            # Accumulate CPU geometry in float64 to prevent float32 norm/square overflow.
            last_f64 = h_last.cpu().double()
            mean_f64 = h_mean.cpu().double()
            tail_f64 = h_tail.cpu().double()
            std_f64 = h_std.cpu().double()

            last_norm = last_f64.norm(dim=-1)
            mean_norm = mean_f64.norm(dim=-1)
            rms_std = std_f64.norm(dim=-1) / math.sqrt(std_f64.shape[-1])

            geom_names.extend(
                [
                    f"L{layer}_log_norm_last",
                    f"L{layer}_log_norm_mean",
                    f"L{layer}_token_rms_std",
                    f"L{layer}_cos_last_mean",
                    f"L{layer}_cos_last_tail",
                ]
            )
            geom_cols.extend(
                [
                    torch.log(last_norm.clamp_min(eps_f)),
                    torch.log(mean_norm.clamp_min(eps_f)),
                    rms_std,
                    _cosine_rowwise_f64(last_f64, mean_f64, eps_f),
                    _cosine_rowwise_f64(last_f64, tail_f64, eps_f),
                ]
            )

            if (
                prev_last_f64 is not None
                and prev_mean_f64 is not None
                and prev_layer is not None
            ):
                step_norm = (last_f64 - prev_last_f64).norm(dim=-1)
                rel_step = step_norm / prev_last_f64.norm(dim=-1).clamp_min(eps_f)
                geom_names.extend(
                    [
                        f"L{prev_layer}_to_L{layer}_cos_last",
                        f"L{prev_layer}_to_L{layer}_rel_step_last",
                        f"L{prev_layer}_to_L{layer}_cos_mean",
                    ]
                )
                geom_cols.extend(
                    [
                        _cosine_rowwise_f64(prev_last_f64, last_f64, eps_f),
                        rel_step,
                        _cosine_rowwise_f64(prev_mean_f64, mean_f64, eps_f),
                    ]
                )

            prev_last_f64 = last_f64
            prev_mean_f64 = mean_f64
            prev_layer = layer

    f32_max = torch.finfo(torch.float32).max
    geometry = torch.stack(geom_cols, dim=-1).clamp(-f32_max, f32_max).float()
    return PooledResiduals(
        layers=ordered_layers,
        last=last_map,
        mean=mean_map,
        tail_mean=tail_map,
        token_std=std_map,
        geometry_names=tuple(geom_names),
        geometry=geometry,
    )
