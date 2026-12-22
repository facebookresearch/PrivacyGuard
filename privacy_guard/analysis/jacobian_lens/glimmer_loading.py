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

"""Load a pinned Muse Glimmer checkpoint into a ``GlimmerAdapter``.

Every J-lens preview job loads the model through ``load_glimmer_adapter`` so
identity, hash verification and loading diagnostics are recorded the same way.
Supported checkpoints are local copies of pinned Hugging Face revisions, e.g.
``hf download meta-models/Muse-Glimmer-1.5-30B --revision <GLIMMER_1_5_REVISION_SHA>``
or ``hf download meta-models/Muse-Glimmer-30B --revision <GLIMMER_REVISION_SHA>``.
"""

import json
import logging
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import (
    build_identity,
    child_module,
    GlimmerAdapter,
    hash_checkpoint_dir,
)
from safetensors import safe_open
from transformers import (  # @dep=fbsource//third-party/pypi/accelerate:accelerate
    AutoTokenizer,
    MuseGlimmerForConditionalGeneration,
)


logger: logging.Logger = logging.getLogger(__name__)

GLIMMER_TOKENIZER_SHA256: str = (
    "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
)

GLIMMER_REPO_ID: str = "meta-models/Muse-Glimmer-30B"
GLIMMER_REVISION_SHA: str = "1297fd7dfeac4598948a5d15886968435c81c2b7"
# Git LFS SHA-256 of each shard at GLIMMER_REVISION_SHA.
GLIMMER_SHARD_SHA256: dict[str, str] = {
    "model-00001-of-00002.safetensors": (
        "8eef61530e1283642c77ce2e6721feb5c6f348fa055c00e90f2844a136372694"
    ),
    "model-00002-of-00002.safetensors": (
        "b58cc2144ba1ba1af4420f67f4ca3ced7f09298510b80464cc75018a0be14381"
    ),
}

GLIMMER_1_5_REPO_ID: str = "meta-models/Muse-Glimmer-1.5-30B"
GLIMMER_1_5_REVISION_SHA: str = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
# Git LFS SHA-256 of each shard at GLIMMER_1_5_REVISION_SHA.
GLIMMER_1_5_SHARD_SHA256: dict[str, str] = {
    "model-00001-of-00012.safetensors": (
        "92cbecd24438599fc8600ded73eb185ed89abc1dc4fb92d8613cbc9ae98bdcb9"
    ),
    "model-00002-of-00012.safetensors": (
        "ad167f48c44a5a82a9e4202f9ec31aa5f6f8a98c8a786f660bfc99e717a2b044"
    ),
    "model-00003-of-00012.safetensors": (
        "5adc0fc5668e126c84e222d1b317d7a1a4000bc1c25a2b5d70a96d51574a5cdf"
    ),
    "model-00004-of-00012.safetensors": (
        "eacf17a529b17c5ebfd9b5c7b9811970406bb9b7aace5cc0527de08dbca06223"
    ),
    "model-00005-of-00012.safetensors": (
        "d8b455f4ab64a11e553226bdfd093a595c17c7c882a02e2de98601aa6d152e39"
    ),
    "model-00006-of-00012.safetensors": (
        "c3e1a6c1c05831d0a19ecf19bac071d87937295b3c6cd0cdb46a283ca809d5e8"
    ),
    "model-00007-of-00012.safetensors": (
        "cb1b66d828c1e299b1726532997c6b18efcb9aeeb449c58ad6e1560559a48ee8"
    ),
    "model-00008-of-00012.safetensors": (
        "6439f7f1a08e990aeecea3b52ae5e90d6ee3e3d55a97d46f0a10272dfa904fdf"
    ),
    "model-00009-of-00012.safetensors": (
        "33a78917ab1bc81f583bf663fb4f2c70f05b0159f75134b27c43bf3dd75bbdd7"
    ),
    "model-00010-of-00012.safetensors": (
        "e894e20ca66d8c5af47f05e52884ce558fae2b165b73d3b7734a72794e78af34"
    ),
    "model-00011-of-00012.safetensors": (
        "97d7399778057b6d313c45b1603c43e6ca27cdc3259c0496c136d56f56557105"
    ),
    "model-00012-of-00012.safetensors": (
        "afabe749552c201b438c6a9a8d2fddfb5a7cddee03195f4907df1b6ed2eeb43a"
    ),
}

DEFAULT_GLIMMER_MODEL: str = "muse_glimmer_30b"


@dataclass(frozen=True)
class GlimmerCheckpointSpec:
    """Pinned Hugging Face checkpoint identity for a Muse Glimmer release."""

    name: str
    repo_id: str
    revision_sha: str
    shard_sha256: Mapping[str, str]
    tokenizer_sha256: str


GLIMMER_CHECKPOINTS: Mapping[str, GlimmerCheckpointSpec] = MappingProxyType(
    {
        "muse_glimmer_30b": GlimmerCheckpointSpec(
            name="muse_glimmer_30b",
            repo_id=GLIMMER_REPO_ID,
            revision_sha=GLIMMER_REVISION_SHA,
            shard_sha256=MappingProxyType(dict(GLIMMER_SHARD_SHA256)),
            tokenizer_sha256=GLIMMER_TOKENIZER_SHA256,
        ),
        "muse_glimmer_1_5_30b": GlimmerCheckpointSpec(
            name="muse_glimmer_1_5_30b",
            repo_id=GLIMMER_1_5_REPO_ID,
            revision_sha=GLIMMER_1_5_REVISION_SHA,
            shard_sha256=MappingProxyType(dict(GLIMMER_1_5_SHARD_SHA256)),
            tokenizer_sha256=GLIMMER_TOKENIZER_SHA256,
        ),
    }
)


def resolve_glimmer_checkpoint(model: str) -> GlimmerCheckpointSpec:
    """Resolve a Muse Glimmer preset name or Hugging Face repo ID."""
    if model in GLIMMER_CHECKPOINTS:
        return GLIMMER_CHECKPOINTS[model]
    for spec in GLIMMER_CHECKPOINTS.values():
        if spec.repo_id == model:
            return spec
    supported = ", ".join(
        f"{spec.name} ({spec.repo_id})" for spec in GLIMMER_CHECKPOINTS.values()
    )
    raise ValueError(
        f"unknown Muse Glimmer checkpoint {model!r}; expected one of: {supported}"
    )


_VISION_MODULES: tuple[str, ...] = (
    "vision_tower",
    "vision_adapter",
    "vision_projection",
)


def checked_weight_names(num_layers: int) -> tuple[str, ...]:
    last = f"model.language_model.layers.{num_layers - 1}"
    return (
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        f"{last}.mlp.down_proj.weight",
        f"{last}.post_feedforward_layernorm.weight",
    )


@dataclass
class LoadReport:
    hash_s: float
    load_s: float
    loading_info: dict[str, list[str]]
    checkpoint_weight_parity: dict[str, dict[str, Any]]
    memory_after_load_gib: float | None
    vision_modules_dropped: list[str]
    dtype_conversion: str | None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def verify_shards(
    checkpoint_dir: str,
    expected: Mapping[str, str],
    max_hash_workers: int | None = None,
) -> dict[str, str]:
    """Hash every shard and refuse to continue unless all match."""
    actual = hash_checkpoint_dir(checkpoint_dir, max_workers=max_hash_workers)
    if actual != expected:
        raise ValueError(
            f"checkpoint hash mismatch: expected {dict(expected)}, got {actual}"
        )
    return actual


def checkpoint_weight_parity(
    model: torch.nn.Module, checkpoint_dir: str, num_layers: int
) -> dict[str, dict[str, Any]]:
    """Compare loaded parameters with tensors read directly from the shards."""
    with open(os.path.join(checkpoint_dir, "model.safetensors.index.json")) as handle:
        weight_map = json.load(handle)["weight_map"]
    params = dict(model.named_parameters())
    result = {}
    for key in checked_weight_names(num_layers):
        with safe_open(os.path.join(checkpoint_dir, weight_map[key]), "pt") as shard:
            stored = shard.get_tensor(key)
        loaded = params[key].detach().to("cpu", stored.dtype)
        result[key] = {
            "shape": list(stored.shape),
            "dtype": str(stored.dtype).replace("torch.", ""),
            "bitwise_equal": bool(torch.equal(loaded, stored)),
        }
    return result


def _drop_vision_modules(model: torch.nn.Module) -> list[str]:
    """Release the perception encoder; text-only inputs never reach it."""
    dropped = []
    inner = child_module(model, "model")
    for name in _VISION_MODULES:
        if getattr(inner, name, None) is not None:
            setattr(inner, name, None)
            dropped.append(f"model.{name}")
    return dropped


def _cast_parameters_in_place(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast one tensor at a time so peak memory stays near the target size.

    Float32 buffers (rotary inverse frequencies) already hold the precision the
    native model computes them in and are left unchanged.
    """
    for module in model.modules():
        for parameter in module.parameters(recurse=False):
            parameter.data = parameter.data.to(dtype)
        for name, buffer in list(module.named_buffers(recurse=False)):
            if buffer.is_floating_point() and buffer.dtype != torch.float32:
                module._buffers[name] = buffer.to(dtype)


def _match_registered_checkpoint(
    expected_sha256: Mapping[str, str] | None,
    revision_sha: str | None,
    repo_id: str | None,
) -> GlimmerCheckpointSpec | None:
    expected_dict = None if expected_sha256 is None else dict(expected_sha256)
    for spec in GLIMMER_CHECKPOINTS.values():
        if repo_id is not None and repo_id != spec.repo_id:
            continue
        if revision_sha is not None and revision_sha != spec.revision_sha:
            continue
        if expected_dict is not None and expected_dict != dict(spec.shard_sha256):
            continue
        return spec
    return None


def _resolve_load_identity(
    expected_sha256: Mapping[str, str] | None,
    revision_sha: str | None,
    repo_id: str | None,
    model: str | None,
) -> tuple[Mapping[str, str], str, str]:
    if model is not None:
        spec = resolve_glimmer_checkpoint(model)
        if repo_id is not None and repo_id != spec.repo_id:
            raise ValueError(
                f"model preset {spec.name!r} pins repo_id {spec.repo_id!r}, "
                f"got conflicting repo_id {repo_id!r}"
            )
        if revision_sha is not None and revision_sha != spec.revision_sha:
            raise ValueError(
                f"model preset {spec.name!r} pins revision_sha {spec.revision_sha!r}, "
                f"got conflicting revision_sha {revision_sha!r}"
            )
        if expected_sha256 is not None and dict(expected_sha256) != dict(
            spec.shard_sha256
        ):
            raise ValueError(
                f"model preset {spec.name!r} pins shard hashes that differ from "
                "expected_sha256"
            )
        return spec.shard_sha256, spec.revision_sha, spec.repo_id
    if expected_sha256 is None and revision_sha is None and repo_id is None:
        spec = GLIMMER_CHECKPOINTS[DEFAULT_GLIMMER_MODEL]
        return spec.shard_sha256, spec.revision_sha, spec.repo_id
    if expected_sha256 is not None and revision_sha is not None and repo_id is not None:
        return expected_sha256, revision_sha, repo_id
    matched = _match_registered_checkpoint(expected_sha256, revision_sha, repo_id)
    if matched is not None:
        return matched.shard_sha256, matched.revision_sha, matched.repo_id
    raise ValueError(
        "partial checkpoint override: pass all three of "
        "(repo_id, revision_sha, expected_sha256) for custom checkpoints, "
        "or select a registered preset via model"
    )


def load_glimmer_adapter(
    checkpoint_dir: str,
    expected_sha256: Mapping[str, str] | None = None,
    revision_sha: str | None = None,
    repo_id: str | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    text_only: bool = True,
    *,
    model: str | None = None,
    max_hash_workers: int | None = None,
) -> tuple[GlimmerAdapter, LoadReport]:
    """Verify, load and wrap the checkpoint.

    The checkpoint is loaded in its stored bfloat16. ``text_only`` drops the
    perception encoder after loading. Another ``dtype`` (float32 for CPU
    reference runs) is applied afterwards, tensor by tensor. Pass ``model``
    (e.g. ``"muse_glimmer_1_5_30b"`` or ``"meta-models/Muse-Glimmer-1.5-30B"``)
    to select a registered Muse Glimmer preset without supplying explicit hashes.
    """
    resolved_sha256, resolved_revision, resolved_repo_id = _resolve_load_identity(
        expected_sha256, revision_sha, repo_id, model
    )
    started = time.perf_counter()
    shard_sha = verify_shards(
        checkpoint_dir, resolved_sha256, max_hash_workers=max_hash_workers
    )
    hash_s = time.perf_counter() - started
    started = time.perf_counter()
    loaded: Any = MuseGlimmerForConditionalGeneration.from_pretrained(
        checkpoint_dir,
        dtype=torch.bfloat16,
        device_map=device,
        output_loading_info=True,
    )
    loaded_model, loading_info = loaded
    tokenizer: Any = AutoTokenizer.from_pretrained(checkpoint_dir)
    num_layers = int(loaded_model.config.text_config.num_hidden_layers)
    weight_parity = checkpoint_weight_parity(loaded_model, checkpoint_dir, num_layers)
    dropped = _drop_vision_modules(loaded_model) if text_only else []
    conversion = None
    if dtype != torch.bfloat16:
        _cast_parameters_in_place(loaded_model, dtype)
        conversion = f"bfloat16->{str(dtype).replace('torch.', '')} after load"
    load_s = time.perf_counter() - started
    identity = build_identity(
        loaded_model, checkpoint_dir, resolved_repo_id, resolved_revision, shard_sha
    )
    report = LoadReport(
        hash_s=hash_s,
        load_s=load_s,
        loading_info={
            key: sorted(str(item) for item in value)
            for key, value in loading_info.items()
        },
        checkpoint_weight_parity=weight_parity,
        memory_after_load_gib=torch.cuda.memory_allocated() / 2**30
        if device.startswith("cuda")
        else None,
        vision_modules_dropped=dropped,
        dtype_conversion=conversion,
    )
    logger.info("loaded %s in %.1fs", identity.model_class, load_s)
    return GlimmerAdapter(loaded_model, tokenizer, identity), report
