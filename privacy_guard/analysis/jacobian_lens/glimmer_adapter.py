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

"""Differentiable residual-stream adapter for Hugging Face Muse Glimmer models.

The adapter wraps an already loaded ``MuseGlimmerForConditionalGeneration``
(transformers >= 5.15) and exposes the text decoder for Jacobian-lens work:

* ``layer i`` is the output of decoder block ``i`` (0-based); ``layer -1`` is
  the normed token embedding that enters block 0.
* ``final_residual`` is the output of the last executed block (before the final
  norm), or the residual at ``stop_after_layer`` when early exit is requested.
* ``head`` applies the native output path exactly as ``model.forward`` does:
  final RMSNorm, ``lm_head``, ``output_multiplier`` and tanh softcapping.

Weights are frozen. Gradients flow from a ``requires_grad`` embedding leaf
through every block, so one backward pass yields derivatives with respect to
every captured residual without detaching intermediate activations.
"""

import functools
import hashlib
import inspect
import logging
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import torch
import transformers
from torch import nn
from transformers import PreTrainedModel
from transformers.masking_utils import (
    create_causal_mask,
    create_sliding_window_causal_mask,
)


logger: logging.Logger = logging.getLogger(__name__)

EMBEDDING_LAYER: int = -1
_HASH_CHUNK_BYTES: int = 64 * 1024 * 1024

ResidualOverride = Callable[[torch.Tensor], torch.Tensor]


class Tokenizer(Protocol):
    """The subset of a Hugging Face tokenizer the adapter uses."""

    def __call__(self, text: str, **kwargs: Any) -> Mapping[str, torch.Tensor]: ...

    def decode(self, token_ids: Sequence[int]) -> str: ...


@dataclass(frozen=True)
class ModelIdentity:
    """Immutable description of the exact model a receipt was produced with."""

    repo_id: str
    revision_sha: str
    safetensors_sha256_index: dict[str, str]
    tokenizer_sha256: str
    config_sha256: str
    modeling_source_sha256: str
    model_class: str
    transformers_version: str
    torch_version: str
    dtype: str
    device: str
    lm_head_separate_from_embedding: bool
    num_layers: int
    d_model: int
    vocab_size: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class ForwardCapture:
    """Residuals captured from one forward pass of the text decoder."""

    input_ids: torch.Tensor
    embeddings: torch.Tensor
    residuals: dict[int, torch.Tensor]
    final_residual: torch.Tensor
    logits: torch.Tensor | None


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


_DEFAULT_MAX_HASH_WORKERS: int = 8


def hash_checkpoint_dir(
    checkpoint_dir: str,
    max_workers: int | None = None,
) -> dict[str, str]:
    """SHA-256 of every safetensors shard, keyed by file name.

    Hashes multi-shard checkpoints in parallel across threads (OpenSSL SHA-256
    releases the GIL) while preserving deterministic sorted key order.
    """
    if max_workers is not None and max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")
    names = sorted(
        name for name in os.listdir(checkpoint_dir) if name.endswith(".safetensors")
    )
    if not names:
        raise FileNotFoundError(f"no .safetensors files in {checkpoint_dir}")
    paths = [os.path.join(checkpoint_dir, name) for name in names]
    workers = (
        min(len(names), os.cpu_count() or 1, _DEFAULT_MAX_HASH_WORKERS)
        if max_workers is None
        else min(len(names), max_workers)
    )
    if workers <= 1:
        return {name: sha256_file(path) for name, path in zip(names, paths)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(sha256_file, paths))
    return dict(zip(names, digests))


@functools.cache
def cache_argument_name(function: Callable[..., object]) -> str | None:
    """Name of the KV-cache parameter of a transformers mask builder.

    transformers 5.19 requires ``past_key_values``; later releases rename it.
    """
    parameters = inspect.signature(function).parameters
    for name in ("past_key_values", "cache"):
        if name in parameters:
            return name
    return None


_INTEGER_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _validate_attention_mask(attention_mask: torch.Tensor) -> None:
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be [batch, seq], got {tuple(attention_mask.shape)}"
        )
    if (
        attention_mask.dtype != torch.bool
        and attention_mask.dtype not in _INTEGER_DTYPES
    ):
        raise ValueError(
            f"attention_mask must be bool or integer, got {attention_mask.dtype}"
        )
    if attention_mask.dtype != torch.bool and bool((attention_mask < 0).any()):
        raise ValueError("attention_mask entries must be non-negative")


def position_ids_from_attention_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Derive 2D causal ``position_ids`` from a 2D ``[B, T]`` attention mask.

    Real (non-zero) tokens receive contiguous 0-based positions per sequence,
    so left-padded batches keep the same RoPE positions as unpadded B=1 runs.
    """
    _validate_attention_mask(attention_mask)
    return (attention_mask.ne(0).long().cumsum(dim=-1) - 1).clamp_min(0)


def normalize_positions(
    positions: Sequence[int] | torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Validate and expand 1D ``[P]`` or 2D ``[B, P]`` readout indices to ``[B, P]``."""
    if isinstance(positions, torch.Tensor):
        if positions.dtype not in _INTEGER_DTYPES:
            raise ValueError(
                f"positions must be integer indices, got {positions.dtype}"
            )
        pos = positions.to(device=device, dtype=torch.long)
    else:
        raw = list(positions)
        if not all(
            isinstance(item, int) and not isinstance(item, bool) for item in raw
        ):
            raise ValueError(
                "positions sequence elements must be ints (not bool/float)"
            )
        pos = torch.tensor(raw, device=device, dtype=torch.long)
    if pos.dim() == 1:
        if pos.numel() == 0:
            raise ValueError("positions must be non-empty")
        pos = pos.unsqueeze(0).expand(batch_size, -1)
    elif pos.dim() == 2:
        if pos.shape[0] != batch_size or pos.shape[1] == 0:
            raise ValueError(
                f"2D positions must have shape [{batch_size}, P>=1], got {tuple(pos.shape)}"
            )
    else:
        raise ValueError(
            f"positions must be 1D [P] or 2D [B, P], got shape {tuple(pos.shape)}"
        )
    if bool(((pos < -seq_len) | (pos >= seq_len)).any()):
        raise ValueError(
            f"position index out of range for seq_len={seq_len}: "
            f"[{int(pos.min())}, {int(pos.max())}]"
        )
    return torch.where(pos < 0, pos + seq_len, pos)


def gather_positions(
    hidden: torch.Tensor,
    positions: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Slice ``[B, T, D]`` residuals to ``[B, P, D]`` at 1D ``[P]`` or 2D ``[B, P]`` indices."""
    if hidden.dim() != 3:
        raise ValueError(
            f"hidden must be [batch, seq, d_model], got {tuple(hidden.shape)}"
        )
    batch_size, seq_len, d_model = hidden.shape
    pos = normalize_positions(positions, batch_size, seq_len, hidden.device)
    index = pos.unsqueeze(-1).expand(-1, -1, d_model)
    return torch.gather(hidden, dim=1, index=index)


def child_module(module: nn.Module, *names: str) -> nn.Module:
    """Follow attribute ``names`` from ``module``, checking each is a Module."""
    for name in names:
        child = getattr(module, name)
        if not isinstance(child, nn.Module):
            raise TypeError(f"{name!r} is {type(child).__name__}, not an nn.Module")
        module = child
    return module


class GlimmerAdapter:
    """Frozen, graph-connected view of a Muse Glimmer text decoder."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: Tokenizer,
        identity: ModelIdentity | None = None,
    ) -> None:
        config: Any = model.config
        text_config: Any = config.text_config
        if text_config.model_type != "muse_glimmer_text":
            raise ValueError(
                f"expected a muse_glimmer_text config, got {text_config.model_type!r}"
            )
        self.model: PreTrainedModel = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.tokenizer: Tokenizer = tokenizer
        self.text_config: Any = text_config
        self._text_model: nn.Module = child_module(model, "model", "language_model")
        self._embed: nn.Module = child_module(self._text_model, "embed_tokens")
        self._final_norm: nn.Module = child_module(self._text_model, "norm")
        self._rotary: nn.Module = child_module(self._text_model, "rotary_emb")
        layers = child_module(self._text_model, "layers")
        lm_head = child_module(model, "lm_head")
        if not isinstance(layers, nn.ModuleList) or not isinstance(lm_head, nn.Linear):
            raise TypeError("expected ModuleList decoder layers and a Linear lm_head")
        self._layers: nn.ModuleList = layers
        self._lm_head: nn.Linear = lm_head
        self.num_layers: int = int(text_config.num_hidden_layers)
        self.d_model: int = int(text_config.hidden_size)
        self.vocab_size: int = int(text_config.vocab_size)
        self.output_multiplier: float = float(text_config.output_multiplier)
        softcap = text_config.final_logit_softcapping
        self.final_logit_softcapping: float | None = (
            None if softcap is None else float(softcap)
        )
        self._multimodal_token_ids: frozenset[int] = frozenset(
            int(token_id)
            for token_id in (
                getattr(config, "image_token_id", None),
                getattr(config, "video_token_id", None),
            )
            if token_id is not None
        )
        self._identity = identity

    @property
    def device(self) -> torch.device:
        return self._lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self._lm_head.weight.dtype

    def identity(self) -> ModelIdentity:
        if self._identity is None:
            raise ValueError("adapter was built without a ModelIdentity")
        return self._identity

    def tokenize(self, text: str, add_special_tokens: bool = True) -> torch.Tensor:
        encoded = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=add_special_tokens
        )
        return encoded["input_ids"].to(self.device)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Normed token embeddings entering block 0 (text-only inputs)."""
        if input_ids.dim() != 2:
            raise ValueError(f"input_ids must be [batch, seq], got {input_ids.shape}")
        if self._multimodal_token_ids and any(
            int(token_id) in self._multimodal_token_ids
            for token_id in input_ids.unique().tolist()
        ):
            raise ValueError("image/video placeholder tokens are not supported")
        return self._embed(input_ids.to(self.device))

    def head(self, hidden: torch.Tensor) -> torch.Tensor:
        """Native output head: final norm, lm_head, output scale, softcap.

        Runs the same modules and dtype sequence as
        ``MuseGlimmerForConditionalGeneration.forward``.
        """
        logits = self._lm_head(self._final_norm(hidden))
        return self._scale_and_softcap(logits)

    def final_norm(self, hidden: torch.Tensor) -> torch.Tensor:
        """The final RMSNorm (``language_model.norm``) alone."""
        return self._final_norm(hidden)

    def head_fp32(self, hidden: torch.Tensor, chunk_rows: int = 32768) -> torch.Tensor:
        """The native head evaluated in float32 to resolve bfloat16 ties."""
        normed = self._final_norm(hidden.float())
        weight = self._lm_head.weight
        parts = [
            normed @ weight[start : start + chunk_rows].float().T
            for start in range(0, weight.shape[0], chunk_rows)
        ]
        return self._scale_and_softcap(torch.cat(parts, dim=-1))

    def head_at_positions(
        self, hidden: torch.Tensor, positions: Sequence[int] | torch.Tensor
    ) -> torch.Tensor:
        """Apply the native output head only at selected readout positions ``[B, P, V]``."""
        return self.head(gather_positions(hidden, positions))

    def head_fp32_at_positions(
        self,
        hidden: torch.Tensor,
        positions: Sequence[int] | torch.Tensor,
        chunk_rows: int = 32768,
    ) -> torch.Tensor:
        """Apply ``head_fp32`` only at selected readout positions ``[B, P, V]``."""
        return self.head_fp32(
            gather_positions(hidden, positions), chunk_rows=chunk_rows
        )

    def raw_unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        """``lm_head(norm(h))`` before output scaling and softcapping."""
        return self._lm_head(self._final_norm(hidden))

    def _scale_and_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits * self.output_multiplier
        cap = self.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def _resolve_mask_and_positions(
        self,
        batch_size: int,
        seq_len: int,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        resolved_mask: torch.Tensor | None = None
        if attention_mask is not None:
            _validate_attention_mask(attention_mask)
            if tuple(attention_mask.shape) != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attention_mask.shape)} != "
                    f"({batch_size}, {seq_len})"
                )
            resolved_mask = attention_mask.to(device=device)
        if position_ids is None:
            if resolved_mask is not None:
                resolved_pos = position_ids_from_attention_mask(resolved_mask)
            else:
                resolved_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        else:
            if position_ids.dtype not in _INTEGER_DTYPES:
                raise ValueError(
                    f"position_ids must be integer indices, got {position_ids.dtype}"
                )
            if (
                position_ids.dim() != 2
                or position_ids.shape[1] != seq_len
                or position_ids.shape[0] not in (1, batch_size)
            ):
                raise ValueError(
                    f"position_ids must have shape [1|{batch_size}, {seq_len}], "
                    f"got {tuple(position_ids.shape)}"
                )
            if bool((position_ids < 0).any()):
                raise ValueError("position_ids entries must be non-negative")
            resolved_pos = position_ids.to(device=device, dtype=torch.long)
        return resolved_mask, resolved_pos

    def _block_context(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], Any, torch.Tensor]:
        batch_size, seq_len = embeddings.shape[:2]
        resolved_mask, resolved_pos = self._resolve_mask_and_positions(
            batch_size, seq_len, attention_mask, position_ids, embeddings.device
        )
        mask_kwargs: dict[str, Any] = {
            "config": self.text_config,
            "inputs_embeds": embeddings,
            "attention_mask": resolved_mask,
            "position_ids": resolved_pos,
        }
        cache_name = cache_argument_name(create_causal_mask)
        if cache_name is not None:
            mask_kwargs[cache_name] = None
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }
        position_embeddings = self._rotary(embeddings, resolved_pos)
        return masks, position_embeddings, resolved_pos

    def _run_blocks(
        self,
        hidden: torch.Tensor,
        start: int,
        capture: Iterable[int],
        overrides: Mapping[int, ResidualOverride] | None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        capture_index: torch.Tensor | None = None,
        stop_after_layer: int | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Run blocks ``start..stop`` (``stop = num_layers - 1`` unless ``stop_after_layer`` is set)."""
        end = self.num_layers if stop_after_layer is None else stop_after_layer + 1
        if start >= end:
            self._resolve_mask_and_positions(
                hidden.shape[0],
                hidden.shape[1],
                attention_mask,
                position_ids,
                hidden.device,
            )
            return hidden, {}
        masks, position_embeddings, resolved_pos = self._block_context(
            hidden, attention_mask=attention_mask, position_ids=position_ids
        )
        wanted = set(capture)
        captured: dict[int, torch.Tensor] = {}
        layer_types = self.text_config.layer_types
        rope_theta = self.text_config.layer_rope_theta
        for index in range(start, end):
            hidden = self._layers[index](
                hidden,
                attention_mask=masks[layer_types[index]],
                position_embeddings=position_embeddings if rope_theta[index] else None,
                position_ids=resolved_pos,
            )
            if overrides is not None and index in overrides:
                hidden = overrides[index](hidden)
            if index in wanted:
                captured[index] = (
                    hidden
                    if capture_index is None
                    else torch.gather(
                        hidden, dim=1, index=capture_index.to(hidden.device)
                    )
                )
        return hidden, captured

    def _validate_layer_index(self, name: str, value: Any, max_allowed: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an int, got {type(value).__name__}")
        if not EMBEDDING_LAYER <= value < self.num_layers:
            raise ValueError(f"{name} {value} outside [-1, {self.num_layers})")
        if value > max_allowed:
            raise ValueError(f"{name} {value} exceeds stop_after_layer={max_allowed}")
        return value

    def _validate_capture_args(
        self,
        layers: Sequence[int] | None,
        compute_logits: bool,
        overrides: Mapping[int, ResidualOverride] | None,
        stop_after_layer: int | None,
    ) -> list[int]:
        max_layer = self.num_layers - 1
        if stop_after_layer is not None:
            max_layer = self._validate_layer_index(
                "stop_after_layer", stop_after_layer, max_layer
            )
            if compute_logits:
                raise ValueError("stop_after_layer requires compute_logits=False")
        if overrides is not None:
            for layer in overrides:
                self._validate_layer_index("override layer", layer, max_layer)
        if layers is None:
            return list(range(max_layer + 1))
        return [
            self._validate_layer_index("layer", layer, max_layer) for layer in layers
        ]

    def forward_capture(
        self,
        input_ids: torch.Tensor,
        layers: Sequence[int] | None = None,
        requires_grad: bool = False,
        compute_logits: bool = True,
        overrides: Mapping[int, ResidualOverride] | None = None,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        readout_positions: Sequence[int] | torch.Tensor | None = None,
        capture_positions: Sequence[int] | torch.Tensor | None = None,
        stop_after_layer: int | None = None,
    ) -> ForwardCapture:
        """Forward pass returning post-block residuals for ``layers``.

        With ``requires_grad`` the embedding output becomes the only autograd
        leaf; every captured residual stays connected to the final residual,
        so ``torch.autograd.grad(final, [residuals...])`` differentiates them
        all in one backward pass. ``overrides`` maps a block index (or -1)
        to a function applied to that block's output before later blocks
        run; captured residuals are the post-override values.

        Pass ``attention_mask`` (``[B, T]``) for left-padded batched prefill;
        ``position_ids`` defaults to contiguous 0-based positions over real
        tokens. Pass ``readout_positions`` (1D ``[P]`` or 2D ``[B, P]``) to
        evaluate ``head`` only at selected positions (``[B, P, V]``), and
        ``capture_positions`` (in no-grad mode) to slice captured layer
        residuals to ``[B, P, D]`` immediately. Pass ``stop_after_layer``
        (with ``compute_logits=False``) to halt decoder execution right after
        that block index (or ``-1`` for embeddings only); ``final_residual``
        then holds the residual at ``stop_after_layer`` and default
        ``layers=None`` captures decoder blocks ``0..stop_after_layer`` (so
        ``layers=None, stop_after_layer=-1`` returns ``residuals={}`` while
        ``final_residual`` holds the embeddings).
        """
        if capture_positions is not None and requires_grad:
            raise ValueError("capture_positions cannot be combined with requires_grad")
        if readout_positions is not None and not compute_logits:
            raise ValueError("readout_positions requires compute_logits=True")
        capture = self._validate_capture_args(
            layers, compute_logits, overrides, stop_after_layer
        )
        grad_context = torch.enable_grad() if requires_grad else torch.no_grad()
        with grad_context:
            embeddings = self.embed(input_ids)
            if requires_grad:
                embeddings = embeddings.detach().requires_grad_(True)
            batch_size, seq_len, d_model = embeddings.shape
            capture_index: torch.Tensor | None = None
            if capture_positions is not None:
                pos = normalize_positions(
                    capture_positions, batch_size, seq_len, embeddings.device
                )
                capture_index = pos.unsqueeze(-1).expand(-1, -1, d_model)
            hidden = embeddings
            if overrides is not None and EMBEDDING_LAYER in overrides:
                hidden = overrides[EMBEDDING_LAYER](hidden)
            final, residuals = self._run_blocks(
                hidden,
                0,
                capture,
                overrides,
                attention_mask=attention_mask,
                position_ids=position_ids,
                capture_index=capture_index,
                stop_after_layer=stop_after_layer,
            )
            if EMBEDDING_LAYER in capture:
                residuals[EMBEDDING_LAYER] = (
                    hidden
                    if capture_index is None
                    else torch.gather(
                        hidden, dim=1, index=capture_index.to(hidden.device)
                    )
                )
            if not compute_logits:
                logits = None
            elif readout_positions is not None:
                logits = self.head_at_positions(final, readout_positions)
            else:
                logits = self.head(final)
        return ForwardCapture(
            input_ids=input_ids,
            embeddings=embeddings,
            residuals=residuals,
            final_residual=final,
            logits=logits,
        )

    def resume_from(
        self,
        layer: int,
        hidden: torch.Tensor,
        compute_logits: bool = True,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        readout_positions: Sequence[int] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Continue the forward pass from the output of block ``layer``.

        ``hidden`` is the full ``[batch, seq, d]`` residual after block
        ``layer`` (``-1`` for the embedding). Positions, causal and sliding
        masks and NoPE layers are rebuilt from the sequence length (and
        optional ``attention_mask`` / ``position_ids``) exactly as in a full
        forward pass. Returns ``(final_residual, logits)``.
        """
        if not EMBEDDING_LAYER <= layer < self.num_layers:
            raise ValueError(f"layer {layer} outside [-1, {self.num_layers})")
        if readout_positions is not None and not compute_logits:
            raise ValueError("readout_positions requires compute_logits=True")
        final, _ = self._run_blocks(
            hidden,
            layer + 1,
            (),
            None,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        if not compute_logits:
            logits = None
        elif readout_positions is not None:
            logits = self.head_at_positions(final, readout_positions)
        else:
            logits = self.head(final)
        return final, logits

    @property
    def n_layers(self) -> int:
        return self.num_layers

    @property
    def layers(self) -> nn.ModuleList:
        """The decoder blocks; forward hooks on them fire in every pass."""
        return self._layers

    def encode(self, text: str) -> torch.Tensor:
        """``[1, T]`` token ids with the tokenizer's default special tokens."""
        return self.tokenize(text, add_special_tokens=True)

    def unembed(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.head(hidden)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run every block and return the final residual (pre final norm).

        When autograd is enabled the embedding output is a ``requires_grad``
        leaf, so hooked block outputs are differentiable. The vocabulary
        head is not evaluated; call ``unembed`` on the result if needed.
        """
        capture = self.forward_capture(
            input_ids,
            layers=(),
            requires_grad=torch.is_grad_enabled(),
            compute_logits=False,
        )
        return capture.final_residual

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward(input_ids)

    def native_logits(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits from the unmodified ``model.forward`` (reference path)."""
        ids = input_ids.to(self.device)
        kwargs: dict[str, Any] = {"input_ids": ids, "use_cache": False}
        if attention_mask is not None or position_ids is not None:
            resolved_mask, resolved_pos = self._resolve_mask_and_positions(
                ids.shape[0], ids.shape[1], attention_mask, position_ids, self.device
            )
            if resolved_mask is not None:
                kwargs["attention_mask"] = resolved_mask
            kwargs["position_ids"] = resolved_pos
        with torch.no_grad():
            return self.model(**kwargs).logits

    def greedy_continuation(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        stop_ids: Collection[int] = (),
    ) -> list[int]:
        """Greedy decode with repeated full native forwards (no KV cache).

        Stops after emitting a token in ``stop_ids``; ties go to the lowest id.
        """
        generated: list[int] = []
        current = input_ids.to(self.device)
        for _ in range(max_new_tokens):
            next_id = int(self.native_logits(current)[0, -1].argmax())
            generated.append(next_id)
            if next_id in stop_ids:
                break
            current = torch.cat(
                [current, torch.tensor([[next_id]], device=current.device)], dim=1
            )
        return generated


def build_identity(
    model: PreTrainedModel,
    checkpoint_dir: str,
    repo_id: str,
    revision_sha: str,
    shard_sha256: Mapping[str, str] | None = None,
) -> ModelIdentity:
    """Hash the local checkpoint and describe the loaded model."""
    config: Any = model.config
    text_config: Any = config.text_config
    modeling_path = inspect.getsourcefile(type(model))
    first_param = next(model.parameters())
    embed_weight = child_module(
        model, "model", "language_model", "embed_tokens"
    ).get_parameter("weight")
    lm_head_weight = child_module(model, "lm_head").get_parameter("weight")
    return ModelIdentity(
        repo_id=repo_id,
        revision_sha=revision_sha,
        safetensors_sha256_index=dict(shard_sha256)
        if shard_sha256 is not None
        else hash_checkpoint_dir(checkpoint_dir),
        tokenizer_sha256=sha256_file(os.path.join(checkpoint_dir, "tokenizer.json")),
        config_sha256=sha256_file(os.path.join(checkpoint_dir, "config.json")),
        modeling_source_sha256=sha256_file(modeling_path) if modeling_path else "",
        model_class=type(model).__name__,
        transformers_version=transformers.__version__,
        torch_version=torch.__version__,
        dtype=str(first_param.dtype).replace("torch.", ""),
        device=str(first_param.device),
        lm_head_separate_from_embedding=lm_head_weight.data_ptr()
        != embed_weight.data_ptr(),
        num_layers=int(text_config.num_hidden_layers),
        d_model=int(text_config.hidden_size),
        vocab_size=int(text_config.vocab_size),
    )
