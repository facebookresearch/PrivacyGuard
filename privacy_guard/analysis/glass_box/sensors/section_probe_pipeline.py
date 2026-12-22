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

"""End-to-end section-span feature extraction and bounded-VOI scoring pipeline.

Unifies ``context_packing`` (character/token span alignment and masked hidden-state
pooling) with ``linear_regressor`` (integrity-checked continuous cost regression and
overflow-safe unit-interval ``[0, 1]`` bounded VOI scoring) in a single pure-NumPy,
OSS-safe pipeline.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from privacy_guard.analysis.glass_box.sensors.context_packing import (
    align_section_token_spans,
    pool_section_hidden_states,
    SectionSpan,
    SUPPORTED_HIDDEN_POOLINGS,
)
from privacy_guard.analysis.glass_box.sensors.linear_regressor import (
    LinearRegressorScorer,
)


def _is_non_text_sequence(obj: object) -> bool:
    return isinstance(obj, Sequence) and not isinstance(
        obj, (str, bytes, bytearray, memoryview)
    )


def _require_strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float64") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_unique_names(values: Sequence[str], name: str) -> tuple[str, ...]:
    if not _is_non_text_sequence(values):
        raise ValueError(f"{name} must be a sequence of strings")
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(values):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        if item in seen:
            raise ValueError(f"duplicate entry {item!r} in {name}")
        seen.add(item)
        out.append(item)
    return tuple(out)


@dataclass(frozen=True)
class SectionFeatureSpec:
    """Immutable specification of global pools and ordered prompt-section spans."""

    global_poolings: tuple[str, ...] = ("last", "masked_mean", "tail25_mean")
    section_names: tuple[str, ...] = ()
    tail_fraction: float = 0.25

    def __post_init__(self) -> None:
        pools = _validate_unique_names(self.global_poolings, "global_poolings")
        secs = _validate_unique_names(self.section_names, "section_names")
        if not pools and not secs:
            raise ValueError(
                "SectionFeatureSpec requires at least one global pooling or section name"
            )
        for p in pools:
            if p not in SUPPORTED_HIDDEN_POOLINGS:
                raise ValueError(
                    f"unsupported pooling {p!r}; expected one of {SUPPORTED_HIDDEN_POOLINGS}"
                )
        if set(pools) & set(secs):
            raise ValueError("global_poolings and section_names must be disjoint")
        frac = _require_finite_float(self.tail_fraction, "tail_fraction")
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"tail_fraction must be in (0, 1], got {frac!r}")
        if "tail25_mean" in pools and not math.isclose(frac, 0.25, abs_tol=1e-9):
            raise ValueError(
                "tail25_mean requires tail_fraction=0.25; use 'tail_mean' for custom fractions"
            )
        object.__setattr__(self, "global_poolings", pools)
        object.__setattr__(self, "section_names", secs)
        object.__setattr__(self, "tail_fraction", frac)

    @property
    def feature_blocks(self) -> tuple[str, ...]:
        """Ordered tuple of pooled block names emitted per example."""
        return self.global_poolings + self.section_names

    def expected_feature_dim(self, hidden_dim: int) -> int:
        d = _require_strict_int(hidden_dim, "hidden_dim")
        if d <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {d}")
        return len(self.feature_blocks) * d


@dataclass(frozen=True)
class SectionedScoreBatch:
    """Immutable, picklable output batch of ``score_section_cost_voi``.

    ``clamped_cost_ratios`` holds ``clip(c_hat / cost_reference, min_cost_ratio,
    max_cost_ratio)`` computed cleanly in log-space for log/log1p manifests so
    extreme raw predictions never overflow, and ``effective_costs`` holds
    ``cost_reference * clamped_cost_ratios``.
    """

    probabilities: tuple[float, ...]
    raw_cost_predictions: tuple[float, ...]
    clamped_cost_ratios: tuple[float, ...]
    effective_costs: tuple[float, ...]
    bounded_voi: tuple[float, ...]
    section_names: tuple[str, ...]
    section_span_present: tuple[tuple[bool, ...], ...]


def _span_to_pair(
    sp: object,
    expected_name: str,
    seq_len: int,
    row_idx: int,
    s_idx: int,
) -> tuple[int, int]:
    loc = f"token_spans[{row_idx}][{s_idx}]"
    if isinstance(sp, SectionSpan):
        if sp.name != expected_name:
            raise ValueError(f"{loc} name {sp.name!r} != {expected_name!r}")
        start, end = sp.start, sp.end
    elif (
        isinstance(sp, Sequence)
        and not isinstance(sp, (str, bytes, bytearray, memoryview))
    ) or (isinstance(sp, np.ndarray) and sp.ndim == 1):
        if len(sp) != 2:
            raise ValueError(
                f"{loc} must be a 2-element (start, end) pair, got len={len(sp)}"
            )
        start = _require_strict_int(sp[0], f"{loc}[0]")
        end = _require_strict_int(sp[1], f"{loc}[1]")
    else:
        raise ValueError(
            f"{loc} must be a SectionSpan or 2-int pair, got {type(sp).__name__}"
        )
    if start < 0 or end < start or end > seq_len:
        raise ValueError(f"{loc} ({start}, {end}) out of bounds for seq_len={seq_len}")
    return (start, end)


def _resolve_token_spans_only(
    token_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
    section_names: tuple[str, ...],
    batch_size: int,
    seq_len: int,
) -> list[tuple[tuple[int, int], ...]]:
    if not _is_non_text_sequence(token_spans):
        raise ValueError("token_spans must be a sequence of per-row span sequences")
    if len(token_spans) != batch_size:
        raise ValueError(
            f"token_spans length ({len(token_spans)}) != batch_size ({batch_size})"
        )
    n_sec = len(section_names)
    resolved: list[tuple[tuple[int, int], ...]] = []
    for row_idx, row in enumerate(token_spans):
        if not _is_non_text_sequence(row):
            raise ValueError(f"token_spans[{row_idx}] must be a sequence of spans")
        if len(row) != n_sec:
            raise ValueError(
                f"token_spans[{row_idx}] has {len(row)} spans, expected {n_sec}"
            )
        pairs = tuple(
            _span_to_pair(sp, section_names[s_idx], seq_len, row_idx, s_idx)
            for s_idx, sp in enumerate(row)
        )
        resolved.append(pairs)
    return resolved


def _align_char_spans_batch(
    token_offsets: Sequence[Sequence[Sequence[int]] | np.ndarray],
    char_spans: Sequence[Sequence[SectionSpan]],
    section_names: tuple[str, ...],
    batch_size: int,
    seq_len: int,
) -> list[tuple[tuple[int, int], ...]]:
    if not _is_non_text_sequence(token_offsets) or not _is_non_text_sequence(
        char_spans
    ):
        raise ValueError("token_offsets and char_spans must be sequences")
    if len(token_offsets) != batch_size or len(char_spans) != batch_size:
        raise ValueError(
            f"token_offsets ({len(token_offsets)}) and char_spans ({len(char_spans)}) "
            f"must match batch_size ({batch_size})"
        )
    n_sec = len(section_names)
    resolved: list[tuple[tuple[int, int], ...]] = []
    for row_idx in range(batch_size):
        row_off = token_offsets[row_idx]
        if isinstance(row_off, np.ndarray):
            if row_off.ndim != 2 or row_off.shape[1] != 2:
                raise ValueError(
                    f"token_offsets[{row_idx}] ndarray must have shape [T, 2]"
                )
        elif not _is_non_text_sequence(row_off):
            raise ValueError(
                f"token_offsets[{row_idx}] must be a sequence of (start, end) pairs"
            )
        if len(row_off) != seq_len:
            raise ValueError(
                f"token_offsets[{row_idx}] length ({len(row_off)}) != seq_len ({seq_len})"
            )
        row_cs = char_spans[row_idx]
        if not _is_non_text_sequence(row_cs) or len(row_cs) != n_sec:
            raise ValueError(
                f"char_spans[{row_idx}] must be a sequence of {n_sec} SectionSpans"
            )
        for s_idx, sp in enumerate(row_cs):
            if not isinstance(sp, SectionSpan) or sp.name != section_names[s_idx]:
                raise ValueError(
                    f"char_spans[{row_idx}][{s_idx}] must be a SectionSpan named "
                    f"{section_names[s_idx]!r}"
                )
        aligned = align_section_token_spans(row_off, row_cs)
        resolved.append(tuple((sp.start, sp.end) for sp in aligned))
    return resolved


def _resolve_batch_token_spans(
    spec: SectionFeatureSpec,
    batch_size: int,
    seq_len: int,
    *,
    token_offsets: Sequence[Sequence[Sequence[int]] | np.ndarray] | None,
    char_spans: Sequence[Sequence[SectionSpan]] | None,
    token_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]] | None,
) -> list[tuple[tuple[int, int], ...]] | None:
    if not spec.section_names:
        if (
            token_offsets is not None
            or char_spans is not None
            or token_spans is not None
        ):
            raise ValueError(
                "span inputs were provided but spec.section_names is empty"
            )
        return None
    has_char = token_offsets is not None or char_spans is not None
    has_tok = token_spans is not None
    if has_char and has_tok:
        raise ValueError(
            "provide either (token_offsets + char_spans) or token_spans, not both"
        )
    if has_tok:
        assert token_spans is not None
        return _resolve_token_spans_only(
            token_spans, spec.section_names, batch_size, seq_len
        )
    if token_offsets is None or char_spans is None:
        raise ValueError(
            "spec.section_names is non-empty; provide token_spans or both token_offsets and char_spans"
        )
    return _align_char_spans_batch(
        token_offsets, char_spans, spec.section_names, batch_size, seq_len
    )


def _validate_real_mask(
    attention_mask: np.ndarray | None,
    batch_size: int,
    seq_len: int,
) -> np.ndarray:
    if attention_mask is None:
        return np.ones((batch_size, seq_len), dtype=np.bool_)
    mask = np.asarray(attention_mask)
    if mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"attention_mask must have shape {(batch_size, seq_len)}, got {mask.shape}"
        )
    if mask.dtype == np.bool_:
        real_mask = mask
    elif mask.dtype.kind in ("i", "u"):
        if not bool(np.all((mask == 0) | (mask == 1))):
            raise ValueError("integer attention_mask must contain only 0 or 1")
        real_mask = mask != 0
    else:
        raise ValueError(
            f"attention_mask must be bool or integer 0/1, got dtype={mask.dtype}"
        )
    if not bool(np.all(real_mask.any(axis=1))):
        raise ValueError(
            "every row in attention_mask must have at least one real token"
        )
    return real_mask


def _compute_clamped_ratios(
    raw_cost: np.ndarray,
    *,
    target_transform: str,
    clip_min: float | None,
    clip_max: float | None,
    cost_reference: float,
    min_cost_ratio: float,
    max_cost_ratio: float,
) -> np.ndarray:
    clipped = raw_cost
    if clip_min is not None:
        clipped = np.maximum(clipped, clip_min)
    if clip_max is not None:
        clipped = np.minimum(clipped, clip_max)

    if target_transform == "log":
        log_ratio = np.clip(
            clipped - math.log(cost_reference),
            math.log(min_cost_ratio),
            math.log(max_cost_ratio),
        )
        return np.clip(np.exp(log_ratio), min_cost_ratio, max_cost_ratio)
    if target_transform == "log1p":
        lo_raw = math.log1p(cost_reference * min_cost_ratio)
        hi_raw = math.log1p(cost_reference * max_cost_ratio)
        bounded_raw = np.clip(clipped, lo_raw, hi_raw)
        return np.clip(
            np.expm1(bounded_raw) / cost_reference, min_cost_ratio, max_cost_ratio
        )
    return np.clip(clipped / cost_reference, min_cost_ratio, max_cost_ratio)


def extract_section_feature_matrix(
    hidden: np.ndarray,
    spec: SectionFeatureSpec,
    *,
    attention_mask: np.ndarray | None = None,
    token_offsets: Sequence[Sequence[Sequence[int]] | np.ndarray] | None = None,
    char_spans: Sequence[Sequence[SectionSpan]] | None = None,
    token_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]] | None = None,
) -> tuple[np.ndarray, tuple[tuple[bool, ...], ...]]:
    """Pool ``[B, T, D]`` hidden states according to ``spec`` and report span presence."""
    if not isinstance(spec, SectionFeatureSpec):
        raise ValueError("spec must be a SectionFeatureSpec instance")
    arr = np.asarray(hidden)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(f"hidden must be non-empty 3D [B, T, D], got {arr.shape}")
    batch_size, seq_len, _ = arr.shape
    real_mask = _validate_real_mask(attention_mask, batch_size, seq_len)
    resolved_spans = _resolve_batch_token_spans(
        spec,
        batch_size,
        seq_len,
        token_offsets=token_offsets,
        char_spans=char_spans,
        token_spans=token_spans,
    )
    features = pool_section_hidden_states(
        arr,
        real_mask,
        poolings=spec.global_poolings,
        section_spans=resolved_spans,
        tail_fraction=spec.tail_fraction,
    )
    if resolved_spans is None:
        presence = tuple(() for _ in range(batch_size))
    else:
        presence = tuple(
            tuple(
                bool(s1 > s0 and bool(real_mask[row_idx, s0:s1].any()))
                for s0, s1 in resolved_spans[row_idx]
            )
            for row_idx in range(batch_size)
        )
    return features, presence


def _validate_voi_args(
    probabilities: np.ndarray,
    batch_size: int,
    *,
    cost_reference: float,
    gamma: float,
    min_cost_ratio: float,
    max_cost_ratio: float,
) -> tuple[np.ndarray, float, float, float, float]:
    probs = np.asarray(probabilities)
    if probs.dtype == np.bool_ or probs.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"probabilities must be numeric, got dtype={probs.dtype}")
    probs_f = probs.astype(np.float64, copy=False)
    if probs_f.ndim != 1 or probs_f.shape[0] != batch_size:
        raise ValueError(
            f"probabilities must be 1D of length {batch_size}, got {probs_f.shape}"
        )
    if not bool(np.all(np.isfinite(probs_f))) or bool(
        np.any((probs_f < 0.0) | (probs_f > 1.0))
    ):
        raise ValueError("probabilities must be finite values in [0, 1]")
    c_ref = _require_finite_float(cost_reference, "cost_reference")
    if c_ref <= 0.0:
        raise ValueError(f"cost_reference must be > 0, got {c_ref!r}")
    g = _require_finite_float(gamma, "gamma")
    if g < 0.0:
        raise ValueError(f"gamma must be >= 0, got {g!r}")
    lo = _require_finite_float(min_cost_ratio, "min_cost_ratio")
    hi = _require_finite_float(max_cost_ratio, "max_cost_ratio")
    if lo <= 0.0 or hi < lo:
        raise ValueError(
            f"cost ratio bounds must satisfy 0 < min_cost_ratio <= max_cost_ratio, "
            f"got ({lo!r}, {hi!r})"
        )
    return probs_f, c_ref, g, lo, hi


def score_section_cost_voi(
    hidden: np.ndarray,
    spec: SectionFeatureSpec,
    probabilities: np.ndarray,
    cost_scorer: LinearRegressorScorer,
    *,
    cost_reference: float,
    gamma: float = 1.0,
    min_cost_ratio: float = 0.25,
    max_cost_ratio: float = 4.0,
    attention_mask: np.ndarray | None = None,
    token_offsets: Sequence[Sequence[Sequence[int]] | np.ndarray] | None = None,
    char_spans: Sequence[Sequence[SectionSpan]] | None = None,
    token_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]] | None = None,
) -> SectionedScoreBatch:
    """Extract section-pooled features once and score expected cost & bounded ``[0, 1]`` VOI."""
    if not isinstance(cost_scorer, LinearRegressorScorer):
        raise ValueError("cost_scorer must be a LinearRegressorScorer instance")
    if not isinstance(spec, SectionFeatureSpec):
        raise ValueError("spec must be a SectionFeatureSpec instance")
    arr = np.asarray(hidden)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(f"hidden must be non-empty 3D [B, T, D], got {arr.shape}")
    expected_dim = spec.expected_feature_dim(int(arr.shape[2]))
    if expected_dim != cost_scorer.manifest.feature_dim:
        raise ValueError(
            f"extracted feature_dim ({expected_dim}) != "
            f"cost_scorer feature_dim ({cost_scorer.manifest.feature_dim})"
        )
    probs_f, c_ref, g, lo, hi = _validate_voi_args(
        probabilities,
        int(arr.shape[0]),
        cost_reference=cost_reference,
        gamma=gamma,
        min_cost_ratio=min_cost_ratio,
        max_cost_ratio=max_cost_ratio,
    )

    features, presence = extract_section_feature_matrix(
        arr,
        spec,
        attention_mask=attention_mask,
        token_offsets=token_offsets,
        char_spans=char_spans,
        token_spans=token_spans,
    )
    raw_cost = cost_scorer.predict_raw(features)
    ratios = _compute_clamped_ratios(
        raw_cost,
        target_transform=cost_scorer.manifest.target_transform,
        clip_min=cost_scorer.manifest.clip_min,
        clip_max=cost_scorer.manifest.clip_max,
        cost_reference=c_ref,
        min_cost_ratio=lo,
        max_cost_ratio=hi,
    )
    voi = cost_scorer.predict_bounded_voi(
        probs_f,
        features,
        cost_reference=c_ref,
        gamma=g,
        min_cost_ratio=lo,
        max_cost_ratio=hi,
    )
    effective_costs = c_ref * ratios
    return SectionedScoreBatch(
        probabilities=tuple(float(x) for x in probs_f),
        raw_cost_predictions=tuple(float(x) for x in raw_cost),
        clamped_cost_ratios=tuple(float(x) for x in ratios),
        effective_costs=tuple(float(x) for x in effective_costs),
        bounded_voi=tuple(float(x) for x in voi),
        section_names=spec.section_names,
        section_span_present=presence,
    )
