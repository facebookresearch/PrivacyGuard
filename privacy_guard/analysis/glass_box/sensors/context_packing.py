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

"""Long-context head+tail packing, section-span tracking, and hidden-state pooling.

Provides deterministic character- and token-level packing utilities that preserve
both prompt prefixes and trailing assistant-boundary suffixes under fixed context
budgets, plus pure-NumPy masked multi-pool and section-span hidden-state pooling
for linear glass-box sensors.
"""

import math
import string
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

SUPPORTED_PACK_POLICIES: tuple[str, ...] = ("head", "head_tail")
SUPPORTED_HIDDEN_POOLINGS: tuple[str, ...] = (
    "last",
    "masked_mean",
    "tail25_mean",
    "tail_mean",
)


@dataclass(frozen=True)
class PackedText:
    """Result of clipping raw text to a character budget."""

    text: str
    truncated: bool
    original_chars: int
    head_chars: int
    tail_chars: int


@dataclass(frozen=True)
class PackedTokens:
    """Result of clipping token ids to a token budget while preserving a suffix."""

    token_ids: tuple[int, ...]
    truncated: bool
    original_tokens: int
    head_tokens: int
    tail_tokens: int
    suffix_tokens: int


@dataclass(frozen=True)
class SectionInput:
    """One named text section for proportional multi-section prompt packing."""

    name: str
    text: str
    budget_weight: float = 1.0


@dataclass(frozen=True)
class SectionSpan:
    """Half-open ``[start, end)`` span of a named section in character or token units."""

    name: str
    start: int
    end: int
    truncated: bool = False


@dataclass(frozen=True)
class SectionedPrompt:
    """Budgeted multi-section prompt with exact half-open body character spans."""

    text: str
    spans: tuple[SectionSpan, ...]
    truncated: bool


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {value!r}")
    return int(value)


def _require_positive_int(value: object, name: str) -> int:
    ival = _require_int(value, name)
    if ival <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return ival


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    return fval


def _validate_policy_and_ratio(policy: str, head_ratio: float) -> float:
    if policy not in SUPPORTED_PACK_POLICIES:
        raise ValueError(
            f"unsupported policy {policy!r}; expected one of {SUPPORTED_PACK_POLICIES}"
        )
    ratio = _require_finite_float(head_ratio, "head_ratio")
    if not (0.0 < ratio < 1.0):
        raise ValueError(f"head_ratio must be finite in (0, 1), got {head_ratio!r}")
    return ratio


def _validate_int_sequence(seq: Sequence[int] | np.ndarray, name: str) -> list[int]:
    if isinstance(seq, (str, bytes)):
        raise ValueError(
            f"{name} must be a sequence of integers, not {type(seq).__name__}"
        )
    return [_require_int(item, name) for item in seq]


def _validate_int_pair(
    pair: object, *, name: str, max_bound: int | None = None
) -> tuple[int, int]:
    if isinstance(pair, SectionSpan):
        raw_a: object = pair.start
        raw_b: object = pair.end
    elif isinstance(pair, (tuple, list, np.ndarray)) and len(pair) == 2:
        raw_a, raw_b = pair[0], pair[1]
    else:
        raise ValueError(
            f"{name} must be a (start, end) pair or SectionSpan, got {pair!r}"
        )
    a = _require_int(raw_a, f"{name}[0]")
    b = _require_int(raw_b, f"{name}[1]")
    if a < 0 or b < a or (max_bound is not None and b > max_bound):
        raise ValueError(f"invalid {name} ({a}, {b}) for bound={max_bound}")
    return a, b


def pack_head_tail_text(
    text: str,
    max_chars: int,
    *,
    policy: str = "head_tail",
    head_ratio: float = 0.75,
    separator: str = "\n...\n",
) -> PackedText:
    """Clip ``text`` to ``max_chars`` using ``head`` or ``head_tail`` packing."""
    limit = _require_positive_int(max_chars, "max_chars")
    ratio = _validate_policy_and_ratio(policy, head_ratio)
    orig = len(text)
    if orig <= limit:
        return PackedText(
            text=text,
            truncated=False,
            original_chars=orig,
            head_chars=orig,
            tail_chars=0,
        )
    if policy == "head" or limit <= len(separator) + 1:
        return PackedText(
            text=text[:limit],
            truncated=True,
            original_chars=orig,
            head_chars=limit,
            tail_chars=0,
        )
    budget = limit - len(separator)
    head_chars = max(1, min(budget - 1, int(round(budget * ratio))))
    tail_chars = budget - head_chars
    packed = f"{text[:head_chars]}{separator}{text[-tail_chars:]}"
    return PackedText(
        text=packed,
        truncated=True,
        original_chars=orig,
        head_chars=head_chars,
        tail_chars=tail_chars,
    )


def _prepare_token_inputs(
    token_ids: Sequence[int] | np.ndarray,
    suffix_ids: Sequence[int] | np.ndarray,
    separator_ids: Sequence[int] | np.ndarray,
) -> tuple[list[int], list[int], list[int]]:
    ids = _validate_int_sequence(token_ids, "token_ids")
    if not ids:
        raise ValueError("token_ids must be non-empty")
    suffix = _validate_int_sequence(suffix_ids, "suffix_ids")
    sep = _validate_int_sequence(separator_ids, "separator_ids")
    active_suffix = suffix if (suffix and ids[-len(suffix) :] == suffix) else []
    return ids, active_suffix, sep


def pack_head_tail_tokens(
    token_ids: Sequence[int] | np.ndarray,
    max_tokens: int,
    *,
    suffix_ids: Sequence[int] | np.ndarray = (),
    policy: str = "head_tail",
    head_ratio: float = 0.75,
    separator_ids: Sequence[int] | np.ndarray = (),
) -> PackedTokens:
    """Clip ``token_ids`` to ``max_tokens`` while preserving an existing trailing ``suffix_ids``."""
    limit = _require_positive_int(max_tokens, "max_tokens")
    ratio = _validate_policy_and_ratio(policy, head_ratio)
    ids, active_suffix, sep = _prepare_token_inputs(
        token_ids, suffix_ids, separator_ids
    )
    orig = len(ids)
    if orig <= limit:
        return PackedTokens(
            tuple(ids), False, orig, orig - len(active_suffix), 0, len(active_suffix)
        )
    if len(active_suffix) >= limit:
        raise ValueError(
            f"max_tokens ({limit}) must exceed preserved suffix length ({len(active_suffix)})"
        )
    body = ids[: -len(active_suffix)] if active_suffix else ids
    body_budget = limit - len(active_suffix)
    if policy == "head" or body_budget <= 1:
        head_slice = body[:body_budget]
        return PackedTokens(
            tuple(head_slice + active_suffix),
            True,
            orig,
            len(head_slice),
            0,
            len(active_suffix),
        )
    use_sep = sep if len(sep) + 2 <= body_budget else []
    content_budget = body_budget - len(use_sep)
    head_k = max(1, min(content_budget - 1, int(round(content_budget * ratio))))
    tail_k = content_budget - head_k
    packed = body[:head_k] + use_sep + body[-tail_k:] + active_suffix
    return PackedTokens(tuple(packed), True, orig, head_k, tail_k, len(active_suffix))


def _distribute_largest_remainder(
    alloc: list[int],
    exact_shares: Sequence[tuple[int, float, float]],
    leftover: int,
) -> None:
    """Assign integer remainder units by descending fractional share, then weight."""
    ranked = sorted(
        exact_shares,
        key=lambda item: (-(item[1] - math.floor(item[1])), -item[2], item[0]),
    )
    for idx, _, _ in ranked[:leftover]:
        alloc[idx] += 1


def _allocate_section_budgets(
    lengths: Sequence[int], weights: Sequence[float], total_budget: int
) -> list[int]:
    """Overflow-safe water-filling + Hamilton largest-remainder section allocation."""
    alloc = [0] * len(lengths)
    active = [i for i, length in enumerate(lengths) if length > 0]
    remaining = total_budget

    while active and remaining > 0:
        max_w = max(weights[i] for i in active)
        scaled = [weights[i] / max_w for i in active]
        w_sum = math.fsum(scaled)
        exact = [remaining * (sw / w_sum) for sw in scaled]
        saturated = [i for i, ex in zip(active, exact, strict=True) if ex >= lengths[i]]
        if saturated:
            for i in saturated:
                alloc[i] = lengths[i]
                remaining -= lengths[i]
            sat_set = set(saturated)
            active = [i for i in active if i not in sat_set]
            continue

        pairs: list[tuple[int, float, float]] = []
        used = 0
        for i, ex in zip(active, exact, strict=True):
            floor_val = int(math.floor(ex))
            alloc[i] = floor_val
            used += floor_val
            pairs.append((i, ex, weights[i]))
        leftover = remaining - used
        if leftover > 0:
            _distribute_largest_remainder(alloc, pairs, leftover)
        break
    return alloc


def _validate_header_template(header_template: str) -> None:
    try:
        parsed = list(string.Formatter().parse(header_template))
    except ValueError as exc:
        raise ValueError(f"invalid header_template {header_template!r}") from exc
    for _, field_name, format_spec, conversion in parsed:
        if field_name is None:
            continue
        if field_name != "name" or conversion is not None or format_spec:
            raise ValueError(
                "header_template may only reference plain '{name}' placeholder"
            )


def _validate_sections(
    sections: Sequence[SectionInput], header_template: str
) -> tuple[list[str], list[int], list[float]]:
    if not sections:
        raise ValueError("sections must be non-empty")
    _validate_header_template(header_template)
    seen_names: set[str] = set()
    headers: list[str] = []
    lengths: list[int] = []
    weights: list[float] = []
    for sec in sections:
        if not sec.name or not sec.name.strip():
            raise ValueError("section name must be non-empty")
        if sec.name in seen_names:
            raise ValueError(f"duplicate section name {sec.name!r}")
        w = _require_finite_float(
            sec.budget_weight, f"section {sec.name!r} budget_weight"
        )
        if w <= 0.0:
            raise ValueError(
                f"section {sec.name!r} budget_weight must be positive, got {sec.budget_weight!r}"
            )
        seen_names.add(sec.name)
        headers.append(header_template.format(name=sec.name))
        lengths.append(len(sec.text))
        weights.append(w)
    return headers, lengths, weights


def _assemble_sectioned_prompt(
    sections: Sequence[SectionInput],
    headers: Sequence[str],
    budgets: Sequence[int],
    *,
    policy: str,
    head_ratio: float,
    section_separator: str,
    truncate_separator: str,
) -> SectionedPrompt:
    pieces: list[str] = []
    spans: list[SectionSpan] = []
    cursor = 0
    any_truncated = False
    for idx, sec in enumerate(sections):
        if idx > 0:
            pieces.append(section_separator)
            cursor += len(section_separator)
        pieces.append(headers[idx])
        cursor += len(headers[idx])
        start = cursor
        if budgets[idx] == 0:
            body_text = ""
            sec_trunc = len(sec.text) > 0
        else:
            packed = pack_head_tail_text(
                sec.text,
                budgets[idx],
                policy=policy,
                head_ratio=head_ratio,
                separator=truncate_separator,
            )
            body_text = packed.text
            sec_trunc = packed.truncated
        pieces.append(body_text)
        cursor += len(body_text)
        any_truncated = any_truncated or sec_trunc
        spans.append(
            SectionSpan(name=sec.name, start=start, end=cursor, truncated=sec_trunc)
        )
    return SectionedPrompt(
        text="".join(pieces),
        spans=tuple(spans),
        truncated=any_truncated,
    )


def pack_sectioned_prompt(
    sections: Sequence[SectionInput],
    *,
    max_chars: int,
    policy: str = "head_tail",
    head_ratio: float = 0.75,
    section_separator: str = "\n\n",
    header_template: str = "=== {name} ===\n",
    truncate_separator: str = "\n...\n",
) -> SectionedPrompt:
    """Pack multiple named text sections into ``max_chars`` with exact body char spans."""
    limit = _require_positive_int(max_chars, "max_chars")
    ratio = _validate_policy_and_ratio(policy, head_ratio)
    headers, lengths, weights = _validate_sections(sections, header_template)
    framing_chars = sum(len(h) for h in headers) + len(section_separator) * (
        len(sections) - 1
    )
    if framing_chars > limit:
        raise ValueError(
            f"max_chars ({limit}) is smaller than section framing overhead ({framing_chars})"
        )
    budgets = _allocate_section_budgets(lengths, weights, limit - framing_chars)
    return _assemble_sectioned_prompt(
        sections,
        headers,
        budgets,
        policy=policy,
        head_ratio=ratio,
        section_separator=section_separator,
        truncate_separator=truncate_separator,
    )


def align_section_token_spans(
    offset_mapping: Sequence[Sequence[int]] | np.ndarray,
    spans: Sequence[SectionSpan],
) -> tuple[SectionSpan, ...]:
    """Align character-level ``SectionSpan``s onto half-open token spans ``[start, end)``.

    Uses overlapping non-empty token offsets ``[first_match, last_match + 1)`` so
    subword boundary tokens are included; empty or unmatched sections return
    ``(0, 0)``, which ``pool_section_hidden_states`` fills with the row's global
    masked mean to keep fixed-width feature vectors finite and well-scaled.
    """
    offsets: list[tuple[int, int]] = []
    prev_start = 0
    for pair in offset_mapping:
        c0, c1 = _validate_int_pair(pair, name="offset_mapping entry")
        if c1 > c0:
            if c0 < prev_start:
                raise ValueError(
                    f"offset_mapping non-empty token starts must be non-decreasing ({c0} < {prev_start})"
                )
            prev_start = c0
        offsets.append((c0, c1))

    aligned: list[SectionSpan] = []
    for span in spans:
        s0, s1 = _validate_int_pair(span, name="section span")
        if s0 == s1:
            aligned.append(
                SectionSpan(name=span.name, start=0, end=0, truncated=span.truncated)
            )
            continue
        matched = [
            tok_idx
            for tok_idx, (c0, c1) in enumerate(offsets)
            if c1 > c0 and c0 < s1 and c1 > s0
        ]
        if matched:
            aligned.append(
                SectionSpan(
                    name=span.name,
                    start=matched[0],
                    end=matched[-1] + 1,
                    truncated=span.truncated,
                )
            )
        else:
            aligned.append(
                SectionSpan(name=span.name, start=0, end=0, truncated=span.truncated)
            )
    return tuple(aligned)


def _resolve_real_mask_np(
    attention_mask: np.ndarray | None, batch_size: int, seq_len: int
) -> np.ndarray:
    if attention_mask is None:
        return np.ones((batch_size, seq_len), dtype=np.bool_)
    mask = np.asarray(attention_mask)
    if mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"attention_mask shape {mask.shape} != ({batch_size}, {seq_len})"
        )
    if mask.dtype == np.bool_:
        real = mask
    elif np.issubdtype(mask.dtype, np.integer):
        if bool((mask < 0).any()) or bool((mask > 1).any()):
            raise ValueError("integer attention_mask values must be in {0, 1}")
        real = mask != 0
    else:
        raise ValueError(
            f"attention_mask must be bool or integer array, got {mask.dtype}"
        )
    if bool((real.sum(axis=1) == 0).any()):
        raise ValueError("every sequence in attention_mask must have >= 1 real token")
    return real


def _validate_hidden_array(hidden: np.ndarray) -> np.ndarray:
    arr = np.asarray(hidden)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError(f"hidden must be non-empty 3D [B, T, D], got {arr.shape}")
    if not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"hidden must have real numeric dtype, got {arr.dtype}")
    return arr


def _validate_section_spans_batch(
    section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
    batch_size: int,
    seq_len: int,
) -> list[list[tuple[int, int]]]:
    if len(section_spans) != batch_size:
        raise ValueError(
            f"section_spans length ({len(section_spans)}) != batch_size ({batch_size})"
        )
    n_sections = len(section_spans[0])
    if n_sections == 0:
        raise ValueError("each row in section_spans must contain >= 1 span")
    parsed: list[list[tuple[int, int]]] = []
    for row_idx, row_spans in enumerate(section_spans):
        if len(row_spans) != n_sections:
            raise ValueError(
                f"section_spans row {row_idx} has {len(row_spans)} spans, expected {n_sections}"
            )
        parsed.append(
            [
                _validate_int_pair(sp, name="section span", max_bound=seq_len)
                for sp in row_spans
            ]
        )
    return parsed


def _compute_row_pools(
    arr: np.ndarray,
    real: np.ndarray,
    selected_pools: Sequence[str],
    parsed_spans: Sequence[Sequence[tuple[int, int]]] | None,
    tail_fraction: float,
) -> np.ndarray:
    batch_size, _, d_model = arr.shape
    n_sec = len(parsed_spans[0]) if parsed_spans is not None else 0
    out = np.empty(
        (batch_size, (len(selected_pools) + n_sec) * d_model), dtype=np.float64
    )

    for row_idx in range(batch_size):
        real_pos = np.flatnonzero(real[row_idx])
        real_h = np.asarray(arr[row_idx, real_pos, :], dtype=np.float64)
        if not bool(np.isfinite(real_h).all()):
            raise ValueError(
                f"hidden row {row_idx} contains non-finite values at real token positions"
            )
        row_mean = real_h.mean(axis=0)
        col = 0
        for pool_name in selected_pools:
            if pool_name == "last":
                vec = real_h[-1]
            elif pool_name == "masked_mean":
                vec = row_mean
            else:
                frac = 0.25 if pool_name == "tail25_mean" else tail_fraction
                keep = max(
                    1,
                    min(
                        len(real_pos),
                        int(math.ceil(frac * len(real_pos) - 1e-12)),
                    ),
                )
                vec = real_h[-keep:].mean(axis=0)
            out[row_idx, col : col + d_model] = vec
            col += d_model
        if parsed_spans is not None:
            for s0, s1 in parsed_spans[row_idx]:
                in_span = (real_pos >= s0) & (real_pos < s1)
                vec = real_h[in_span].mean(axis=0) if bool(in_span.any()) else row_mean
                out[row_idx, col : col + d_model] = vec
                col += d_model
    return out


def pool_section_hidden_states(
    hidden: np.ndarray,
    attention_mask: np.ndarray | None = None,
    *,
    poolings: Sequence[str] = ("last", "masked_mean", "tail25_mean"),
    section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]] | None = None,
    tail_fraction: float = 0.25,
) -> np.ndarray:
    """Pool ``[B, T, D]`` hidden states across global pools and optional per-section spans.

    Validates finiteness on all real (unmasked) tokens so masked-out padding values
    do not taint valid rows, accepts either ``(start, end)`` tuples or
    ``SectionSpan`` objects directly from ``align_section_token_spans`` (falling
    back to the row's global masked mean whenever a section span contains zero real
    tokens so fixed-width features remain finite), and returns a finite
    ``[B, (len(poolings) + K) * D]`` float32 feature matrix. Use ``"tail_mean"``
    when passing a custom ``tail_fraction != 0.25``.
    """
    if isinstance(poolings, str):
        raise ValueError("poolings must be a sequence of pool names, not a bare string")
    selected_pools = tuple(poolings)
    if not selected_pools and section_spans is None:
        raise ValueError("at least one pooling or section_spans must be provided")
    for p in selected_pools:
        if p not in SUPPORTED_HIDDEN_POOLINGS:
            raise ValueError(
                f"unsupported pooling {p!r}; expected one of {SUPPORTED_HIDDEN_POOLINGS}"
            )
    frac = _require_finite_float(tail_fraction, "tail_fraction")
    if not (0.0 < frac <= 1.0):
        raise ValueError(
            f"tail_fraction must be finite in (0, 1], got {tail_fraction!r}"
        )
    if "tail25_mean" in selected_pools and not math.isclose(
        frac, 0.25, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            "tail25_mean requires tail_fraction=0.25; use 'tail_mean' for custom tail_fraction"
        )

    arr = _validate_hidden_array(hidden)
    batch_size, seq_len, _ = arr.shape
    real = _resolve_real_mask_np(attention_mask, batch_size, seq_len)
    parsed_spans = (
        _validate_section_spans_batch(section_spans, batch_size, seq_len)
        if section_spans is not None
        else None
    )
    pooled_f64 = _compute_row_pools(arr, real, selected_pools, parsed_spans, frac)
    result = pooled_f64.astype(np.float32, copy=False)
    if not bool(np.isfinite(result).all()):
        raise ValueError("pooled hidden states overflowed float32 range")
    return result
