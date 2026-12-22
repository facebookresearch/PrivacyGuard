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

"""Batched readout-only forward-pass sensor attack for Muse Glimmer decoders.

``BatchedForwardSensorAttack`` implements two accelerator-efficiency patterns
under PrivacyGuard's ``BaseAttack -> BaseAnalysisInput -> BaseAnalysisNode``
architecture:

1. **Left-padded batched readout-only prefill**: variable-length prompts are
   left-padded with explicit causal masks and zero-based position ids so index
   ``-1`` is always the final prompt token, and the vocabulary head runs only on
   ``[batch, d_model]`` readout slices instead of full ``[batch, seq, vocab]``
   logit tensors.
2. **Single-pass multi-checkpoint prefix extraction**: exploiting causal prefix
   invariance, one forward pass over ``prompt + continuation[:max_offset]``
   extracts turn-0 prefill and early-turn prefix checkpoints simultaneously.
"""

import hashlib
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from privacy_guard.analysis.glass_box.activation_input import ModelRef
from privacy_guard.analysis.glass_box.sensors.confidence_sensors import (
    compute_logit_confidence,
    compute_logit_lens_trajectory,
    compute_residual_geometry,
)
from privacy_guard.analysis.glass_box.sensors.sensor_input import (
    ForwardSensorInput,
    SensorRow,
)
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import (
    cache_argument_name,
    GlimmerAdapter,
)
from privacy_guard.attacks.base_attack import BaseAttack
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SensorPrompt:
    """One prompt (and optional early rollout continuation) to sense."""

    example_id: str
    text: str
    continuation_text: str = ""
    metadata_features: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PrefillBenchmarkRow:
    """Measured latency, throughput, and peak accelerator memory for one shape."""

    batch_size: int
    seq_len: int
    num_captured_layers: int
    readout_only: bool
    batch_latency_ms: float
    ms_per_prompt: float
    prompts_per_sec: float
    prefill_tokens_per_sec: float
    peak_memory_allocated_gib: float | None


def left_pad_batch(
    token_lists: Sequence[Sequence[int]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad token sequences with explicit attention masks and 0-based position ids."""
    if not token_lists or any(len(seq) == 0 for seq in token_lists):
        raise ValueError("token_lists must contain non-empty token sequences")
    max_len = max(len(seq) for seq in token_lists)
    batch = len(token_lists)
    input_ids = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    pos_ids = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for i, seq in enumerate(token_lists):
        n = len(seq)
        start = max_len - n
        input_ids[i, start:] = torch.tensor(seq, dtype=torch.long, device=device)
        attn_mask[i, start:] = 1
        pos_ids[i, start:] = torch.arange(n, dtype=torch.long, device=device)
    return input_ids, attn_mask, pos_ids


def _resolve_pad_id(adapter: GlimmerAdapter, pad_token_id: int | None) -> int:
    if pad_token_id is not None:
        return int(pad_token_id)
    for source, attr in (
        (adapter.text_config, "pad_token_id"),
        (adapter.tokenizer, "pad_token_id"),
        (adapter.tokenizer, "eos_token_id"),
    ):
        val = getattr(source, attr, None)
        if val is not None:
            return int(val)
    return 0


def _build_batched_context(
    adapter: GlimmerAdapter,
    embeddings: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
    needed_layer_types: set[str],
) -> tuple[dict[str, Any], Any]:
    mask_kwargs: dict[str, Any] = {
        "config": adapter.text_config,
        "inputs_embeds": embeddings,
        "attention_mask": (
            None if attention_mask is None else attention_mask.to(embeddings.device)
        ),
        "position_ids": position_ids,
    }
    cache_name = cache_argument_name(create_causal_mask)
    if cache_name is not None:
        mask_kwargs[cache_name] = None
    masks: dict[str, Any] = {}
    if "full_attention" in needed_layer_types:
        masks["full_attention"] = create_causal_mask(**mask_kwargs)
    if "sliding_attention" in needed_layer_types:
        masks["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    pos_emb = adapter._rotary(embeddings, position_ids)
    return masks, pos_emb


def _normalize_checkpoint_columns(
    checkpoint_columns: Mapping[int, torch.Tensor],
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> dict[int, torch.Tensor]:
    normalized: dict[int, torch.Tensor] = {}
    for key, cols in checkpoint_columns.items():
        col_t = cols.to(device=device, dtype=torch.long)
        if col_t.shape != (batch_size,):
            raise ValueError(
                f"checkpoint {key} cols shape {col_t.shape} != ({batch_size},)"
            )
        if bool((col_t < 0).any()) or bool((col_t >= seq_len).any()):
            raise ValueError(
                f"checkpoint {key} column indices out of bounds for seq_len={seq_len}"
            )
        normalized[key] = col_t
    return normalized


@torch.no_grad()
def batched_checkpoint_residuals(
    adapter: GlimmerAdapter,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    capture_layers: Sequence[int],
    checkpoint_columns: Mapping[int, torch.Tensor],
) -> dict[int, dict[int, torch.Tensor]]:
    """Run decoder blocks once and slice ``[B, D]`` residuals at every checkpoint column.

    ``capture_layers`` uses 0-based decoder block indices ``0..num_layers-1``.
    ``checkpoint_columns`` maps a checkpoint key to a ``[B]`` tensor of column
    indices inside ``input_ids``.
    """
    if not capture_layers:
        raise ValueError("capture_layers must be non-empty")
    if not checkpoint_columns:
        raise ValueError("checkpoint_columns must be non-empty")
    wanted = {int(lyr) for lyr in capture_layers}
    if min(wanted) < 0 or max(wanted) >= adapter.num_layers:
        raise ValueError(
            f"capture_layers {sorted(wanted)} outside [0, {adapter.num_layers - 1}]"
        )
    embeddings = adapter.embed(input_ids)
    device = embeddings.device
    batch_size, seq_len = input_ids.shape
    pos = (
        torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        if position_ids is None
        else position_ids.to(device=device, dtype=torch.long)
    )
    norm_cols = _normalize_checkpoint_columns(
        checkpoint_columns, batch_size, seq_len, device
    )
    max_layer = max(wanted)
    layer_types = adapter.text_config.layer_types
    rope_theta = adapter.text_config.layer_rope_theta
    masks, pos_emb = _build_batched_context(
        adapter, embeddings, attention_mask, pos, set(layer_types[: max_layer + 1])
    )
    sliced: dict[int, dict[int, torch.Tensor]] = {key: {} for key in norm_cols}
    batch_idx = torch.arange(batch_size, device=device)
    hidden = embeddings
    for idx in range(max_layer + 1):
        hidden = adapter.layers[idx](
            hidden,
            attention_mask=masks[layer_types[idx]],
            position_embeddings=pos_emb if rope_theta[idx] else None,
            position_ids=pos,
        )
        if idx in wanted:
            for key, cols in norm_cols.items():
                sliced[key][idx] = hidden[batch_idx, cols, :].detach()
    return sliced


def _model_ref_from_adapter(
    adapter: GlimmerAdapter, explicit: ModelRef | None = None
) -> ModelRef:
    if explicit is not None:
        return explicit
    try:
        ident = adapter.identity()
        return ModelRef(
            model_id=ident.repo_id,
            revision=ident.revision_sha,
            num_layers=ident.num_layers,
            hidden_size=ident.d_model,
            tokenizer_sha256=ident.tokenizer_sha256,
        )
    except ValueError as exc:
        model_id = (
            str(getattr(adapter.model.config, "_name_or_path", "") or "")
            or type(adapter.model).__name__
        )
        logger.warning(
            "adapter has no pinned ModelIdentity (%s); falling back to unpinned "
            "ModelRef(model_id=%r)",
            exc,
            model_id,
        )
        return ModelRef(
            model_id=model_id,
            revision="unpinned",
            num_layers=adapter.num_layers,
            hidden_size=adapter.d_model,
        )


def _sensor_dict_for_row(
    bi: int,
    conf: Any,
    traj: Any,
    geom: Any,
    probe_layers: tuple[int, ...],
) -> dict[str, float]:
    sensors: dict[str, float] = {
        "entropy_nats": float(conf.entropy_nats[bi]),
        "entropy_bits": float(conf.entropy_bits[bi]),
        "normalized_entropy": float(conf.normalized_entropy[bi]),
        "perplexity": float(conf.perplexity[bi]),
        "renyi2_entropy": float(conf.renyi2_entropy[bi]),
        "top1_prob": float(conf.top1_prob[bi]),
        "top1_logit": float(conf.top1_logit[bi]),
        "logit_margin": float(conf.logit_margin[bi]),
        "prob_margin": float(conf.prob_margin[bi]),
        "top5_mass": float(conf.top5_mass[bi]),
        "top10_mass": float(conf.top10_mass[bi]),
        "stabilization_depth_frac": float(traj.stabilization_depth_frac[bi]),
        "mean_kl_to_final": float(traj.mean_kl_to_final[bi]),
        "mean_jsd_to_final": float(traj.mean_jsd_to_final[bi]),
        "auc_kl_trajectory": float(traj.auc_kl_trajectory[bi]),
        "entropy_drop_early_to_late": float(traj.entropy_drop_early_to_late[bi]),
        "norm_final": float(geom.per_layer_norm[bi][-1]),
        "mean_adjacent_cosine": float(geom.mean_adjacent_cosine[bi]),
        "mean_adjacent_rel_step": float(geom.mean_adjacent_rel_step[bi]),
        "total_drift": float(geom.total_drift[bi]),
        "mid_to_late_cosine": float(geom.mid_to_late_cosine[bi]),
    }
    for j, lyr in enumerate(probe_layers[:-1]):
        sensors[f"kl_l{lyr}_to_final"] = float(traj.per_layer_kl_to_final[bi][j])
    return sensors


def _validate_prompts(prompts: Sequence[SensorPrompt]) -> tuple[SensorPrompt, ...]:
    if not prompts:
        raise ValueError("prompts must be non-empty")
    seen_ids: set[str] = set()
    for prompt in prompts:
        if prompt.example_id in seen_ids:
            raise ValueError(f"duplicate example_id={prompt.example_id!r}")
        seen_ids.add(prompt.example_id)
        for key, val in prompt.metadata_features.items():
            if not math.isfinite(float(val)):
                raise ValueError(
                    f"non-finite metadata {key}={val} for {prompt.example_id!r}"
                )
    return tuple(prompts)


def _validate_prefix_offsets(prefix_offsets: Sequence[int]) -> tuple[int, ...]:
    raw = [int(o) for o in prefix_offsets]
    if not raw or any(o < 0 for o in raw) or raw != sorted(set(raw)):
        raise ValueError(
            "prefix_offsets must be non-empty strictly ascending non-negative ints, "
            f"got {prefix_offsets}"
        )
    return tuple(raw)


def _safe_token_ids(
    adapter: GlimmerAdapter, batch_size: int, seq_len: int, seed: int = 0
) -> torch.Tensor:
    """Sample non-multimodal text token ids with a local RNG (preserving global RNG)."""
    if adapter.vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2, got {adapter.vocab_size}")
    forbidden = set(adapter._multimodal_token_ids)
    upper = min(adapter.vocab_size, 1000)
    allowed = [t for t in range(1, upper) if t not in forbidden]
    if not allowed:
        allowed = [t for t in range(adapter.vocab_size) if t not in forbidden]
    if not allowed:
        raise ValueError("no non-multimodal text token ids available in vocab")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, len(allowed), (batch_size, seq_len), generator=gen)
    pool = torch.tensor(allowed, dtype=torch.long)
    return pool[idx].to(adapter.device)


class BatchedForwardSensorAttack(BaseAttack):
    """Extracts fast forward-pass confidence and trajectory sensors in batched prefill."""

    def __init__(
        self,
        adapter: GlimmerAdapter,
        prompts: Sequence[SensorPrompt],
        *,
        probe_layers: Sequence[int] | None = None,
        prefix_offsets: Sequence[int] = (0,),
        batch_size: int = 8,
        top_k: int = 5,
        add_special_tokens: bool = True,
        use_fp32_head: bool = False,
        pad_token_id: int | None = None,
        encode_fn: Callable[[str, bool], list[int]] | None = None,
        decode_fn: Callable[[Sequence[int]], str] | None = None,
        model_ref: ModelRef | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.prompts: tuple[SensorPrompt, ...] = _validate_prompts(prompts)
        self.prefix_offsets: tuple[int, ...] = _validate_prefix_offsets(prefix_offsets)

        final_block = adapter.num_layers - 1
        if probe_layers is None:
            step = max(adapter.num_layers // 8, 1)
            layers = sorted({*range(0, adapter.num_layers, step), final_block})
        else:
            layers = sorted({int(layer) for layer in probe_layers})
        if not layers or layers[0] < 0 or layers[-1] >= adapter.num_layers:
            raise ValueError(
                f"probe_layers {layers} outside [0, {adapter.num_layers - 1}]"
            )
        if final_block not in layers:
            layers.append(final_block)

        self.adapter = adapter
        self.probe_layers: tuple[int, ...] = tuple(layers)
        self.batch_size = batch_size
        self.top_k = top_k
        self.add_special_tokens = add_special_tokens
        self.use_fp32_head = use_fp32_head
        self.pad_token_id: int = _resolve_pad_id(adapter, pad_token_id)
        self._encode_fn = encode_fn
        self._decode_fn = decode_fn
        self._model_ref: ModelRef = _model_ref_from_adapter(adapter, model_ref)

    def _encode(self, text: str, *, add_special: bool) -> list[int]:
        if self._encode_fn is not None:
            return [int(t) for t in self._encode_fn(text, add_special)]
        encoded = self.adapter.tokenizer(text, add_special_tokens=add_special)
        raw = encoded["input_ids"]
        if isinstance(raw, torch.Tensor):
            return [int(t) for t in raw.reshape(-1).tolist()]
        return [int(t) for t in raw]

    def _head(self, hidden: torch.Tensor) -> torch.Tensor:
        return (
            self.adapter.head_fp32(hidden)
            if self.use_fp32_head
            else self.adapter.head(hidden)
        )

    def _prepare_sequences(
        self,
    ) -> tuple[list[list[int]], list[int]]:
        max_offset = self.prefix_offsets[-1]
        full_seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        for prompt in self.prompts:
            p_ids = self._encode(prompt.text, add_special=self.add_special_tokens)
            if not p_ids:
                raise ValueError(f"prompt {prompt.example_id!r} tokenized to 0 tokens")
            c_ids = (
                self._encode(prompt.continuation_text, add_special=False)[:max_offset]
                if prompt.continuation_text and max_offset > 0
                else []
            )
            full_seqs.append(p_ids + c_ids)
            prompt_lens.append(len(p_ids))
        return full_seqs, prompt_lens

    def _build_chunk_checkpoints(
        self, chunk_seqs: Sequence[list[int]], chunk_plens: Sequence[int], max_len: int
    ) -> tuple[dict[int, torch.Tensor], dict[int, list[int]]]:
        ckpt_cols: dict[int, torch.Tensor] = {}
        active_indices: dict[int, list[int]] = {}
        for offset in self.prefix_offsets:
            cols = []
            active = []
            for bi, (seq, plen) in enumerate(zip(chunk_seqs, chunk_plens, strict=True)):
                if offset == 0 or plen + offset <= len(seq):
                    active.append(bi)
                cols.append((max_len - len(seq)) + min(plen - 1 + offset, len(seq) - 1))
            if active:
                ckpt_cols[offset] = torch.tensor(
                    cols, dtype=torch.long, device=self.adapter.device
                )
                active_indices[offset] = active
        return ckpt_cols, active_indices

    def _scored_prompt_text(
        self,
        prompt: SensorPrompt,
        cont_prefix_ids: Sequence[int],
        total_cont_tokens: int,
    ) -> str:
        if not cont_prefix_ids:
            return prompt.text
        if self._decode_fn is not None:
            return prompt.text + str(self._decode_fn(cont_prefix_ids))
        if self._encode_fn is None and self.adapter.tokenizer is not None:
            return prompt.text + str(
                self.adapter.tokenizer.decode(list(cont_prefix_ids))
            )
        if not prompt.continuation_text:
            return prompt.text
        if total_cont_tokens <= 0 or len(cont_prefix_ids) >= total_cont_tokens:
            return prompt.text + prompt.continuation_text
        approx_chars = max(
            1,
            round(
                len(prompt.continuation_text) * len(cont_prefix_ids) / total_cont_tokens
            ),
        )
        return prompt.text + prompt.continuation_text[:approx_chars]

    def _rows_for_checkpoint(
        self,
        *,
        offset: int,
        turn_index: int,
        active: Sequence[int],
        layer_res: Mapping[int, torch.Tensor],
        chunk_prompts: Sequence[SensorPrompt],
        chunk_seqs: Sequence[list[int]],
        chunk_plens: Sequence[int],
        per_item_ms: float,
    ) -> list[tuple[int, SensorRow]]:
        final_block = self.adapter.num_layers - 1
        idx_t = torch.tensor(active, dtype=torch.long, device=self.adapter.device)
        active_res = {lyr: tensor[idx_t] for lyr, tensor in layer_res.items()}
        final_logits = self._head(active_res[final_block])
        layer_logits = {
            lyr: (final_logits if lyr == final_block else self._head(active_res[lyr]))
            for lyr in self.probe_layers
        }
        conf = compute_logit_confidence(final_logits, top_k=self.top_k)
        traj = compute_logit_lens_trajectory(
            layer_logits, final_logits, max_layer_id=final_block
        )
        geom = compute_residual_geometry(active_res)

        out: list[tuple[int, SensorRow]] = []
        for local_i, bi in enumerate(active):
            prompt = chunk_prompts[bi]
            scored_len = chunk_plens[bi] + offset
            scored_ids = chunk_seqs[bi][:scored_len]
            cont_prefix_ids = chunk_seqs[bi][chunk_plens[bi] : scored_len]
            total_cont_tokens = len(chunk_seqs[bi]) - chunk_plens[bi]
            seq_sha = hashlib.sha256(
                ",".join(map(str, scored_ids)).encode("utf-8")
            ).hexdigest()
            probs = tuple(min(max(float(p), 0.0), 1.0) for p in conf.top_probs[local_i])
            row = SensorRow(
                example_id=prompt.example_id,
                turn_index=turn_index,
                prompt_tokens=scored_len,
                readout_position=-1,
                sensors=_sensor_dict_for_row(
                    local_i, conf, traj, geom, self.probe_layers
                ),
                latency_ms=per_item_ms,
                prompt_sha256=seq_sha,
                prompt_text=self._scored_prompt_text(
                    prompt, cont_prefix_ids, total_cont_tokens
                ),
                metadata_features=dict(prompt.metadata_features),
                top_token_ids=tuple(conf.top_token_ids[local_i]),
                top_token_probs=probs,
            )
            out.append((bi, row))
        return out

    def _run_chunk(
        self,
        chunk_prompts: Sequence[SensorPrompt],
        chunk_seqs: Sequence[list[int]],
        chunk_plens: Sequence[int],
        turn_base: int,
    ) -> list[tuple[int, SensorRow]]:
        b_ids, b_mask, b_pos = left_pad_batch(
            chunk_seqs, self.pad_token_id, self.adapter.device
        )
        ckpt_cols, active_indices = self._build_chunk_checkpoints(
            chunk_seqs, chunk_plens, b_ids.shape[1]
        )
        if not ckpt_cols:
            return []
        is_cuda = self.adapter.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.adapter.device)
        t0 = time.perf_counter()
        sliced = batched_checkpoint_residuals(
            self.adapter, b_ids, b_mask, b_pos, self.probe_layers, ckpt_cols
        )
        if is_cuda:
            torch.cuda.synchronize(self.adapter.device)
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(chunk_prompts)

        chunk_rows: list[tuple[int, SensorRow]] = []
        for idx_off, offset in enumerate(self.prefix_offsets):
            if offset not in active_indices:
                continue
            chunk_rows.extend(
                self._rows_for_checkpoint(
                    offset=offset,
                    turn_index=turn_base + idx_off,
                    active=active_indices[offset],
                    layer_res=sliced[offset],
                    chunk_prompts=chunk_prompts,
                    chunk_seqs=chunk_seqs,
                    chunk_plens=chunk_plens,
                    per_item_ms=per_item_ms,
                )
            )
        return chunk_rows

    @torch.no_grad()
    def run_attack(self) -> ForwardSensorInput:
        full_seqs, prompt_lens = self._prepare_sequences()
        turn_base = 0 if self.prefix_offsets[0] == 0 else 1
        rows_by_prompt: list[list[SensorRow]] = [[] for _ in self.prompts]
        for start in range(0, len(self.prompts), self.batch_size):
            end = min(start + self.batch_size, len(self.prompts))
            chunk_rows = self._run_chunk(
                self.prompts[start:end],
                full_seqs[start:end],
                prompt_lens[start:end],
                turn_base,
            )
            for bi, row in chunk_rows:
                rows_by_prompt[start + bi].append(row)

        dropped = [
            p.example_id
            for p, grp in zip(self.prompts, rows_by_prompt, strict=True)
            if not grp
        ]
        if dropped:
            logger.warning(
                "dropped %d prompt(s) shorter than prefix_offsets=%s: %s",
                len(dropped),
                self.prefix_offsets,
                dropped[:5],
            )
        ordered_rows = [row for group in rows_by_prompt for row in group]
        if not ordered_rows:
            raise ValueError(
                f"no prompt reached any requested prefix_offsets={self.prefix_offsets}"
            )
        return ForwardSensorInput(
            model=self._model_ref,
            layer_ids=self.probe_layers,
            rows=ordered_rows,
            receipt={
                "batch_size": self.batch_size,
                "prefix_offsets": list(self.prefix_offsets),
                "use_fp32_head": self.use_fp32_head,
                "device": str(self.adapter.device),
                "dtype": str(self.adapter.dtype),
            },
        )


def _validate_benchmark_layers(
    adapter: GlimmerAdapter,
    batch_size: int,
    seq_len: int,
    capture_layers: Sequence[int],
    warmup_iters: int,
    timed_iters: int,
) -> list[int]:
    if batch_size < 1 or seq_len < 1 or timed_iters < 1 or warmup_iters < 0:
        raise ValueError(
            "batch_size, seq_len, timed_iters must be >= 1 and warmup_iters >= 0"
        )
    if not capture_layers:
        raise ValueError("capture_layers must be non-empty")
    layers = sorted({int(lyr) for lyr in capture_layers})
    final_block = adapter.num_layers - 1
    if layers[0] < 0 or layers[-1] > final_block:
        raise ValueError(f"capture_layers {layers} outside [0, {final_block}]")
    return layers if final_block in layers else [*layers, final_block]


@torch.no_grad()
def benchmark_batched_prefill(
    adapter: GlimmerAdapter,
    *,
    batch_size: int,
    seq_len: int,
    capture_layers: Sequence[int],
    readout_only: bool = True,
    warmup_iters: int = 1,
    timed_iters: int = 3,
    seed: int = 0,
) -> PrefillBenchmarkRow:
    """Measure batched prefill latency, throughput, and peak memory on ``adapter``."""
    run_layers = _validate_benchmark_layers(
        adapter, batch_size, seq_len, capture_layers, warmup_iters, timed_iters
    )
    final_block = adapter.num_layers - 1
    device = adapter.device
    is_cuda = device.type == "cuda"
    ids = _safe_token_ids(adapter, batch_size, seq_len, seed=seed)
    last_col = torch.full((batch_size,), seq_len - 1, dtype=torch.long, device=device)

    def _step() -> None:
        if readout_only:
            res = batched_checkpoint_residuals(
                adapter, ids, None, None, run_layers, {0: last_col}
            )
            _ = adapter.head(res[0][final_block])
            del res
        else:
            out = adapter.forward_capture(ids, layers=run_layers, compute_logits=True)
            assert out.logits is not None
            _ = out.logits[:, -1, :].clone()
            del out

    for _ in range(warmup_iters):
        _step()
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(timed_iters):
        _step()
    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed = (time.perf_counter() - t0) / timed_iters
    peak_gib = (
        torch.cuda.max_memory_allocated(device) / float(2**30) if is_cuda else None
    )
    return PrefillBenchmarkRow(
        batch_size=batch_size,
        seq_len=seq_len,
        num_captured_layers=len(run_layers),
        readout_only=readout_only,
        batch_latency_ms=elapsed * 1000.0,
        ms_per_prompt=(elapsed * 1000.0) / batch_size,
        prompts_per_sec=batch_size / max(elapsed, 1e-9),
        prefill_tokens_per_sec=(batch_size * seq_len) / max(elapsed, 1e-9),
        peak_memory_allocated_gib=peak_gib,
    )
