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

"""Glass-box activations from a local Transformers forward of Muse Glimmer.

One bf16 forward pass per prompt with the adapter's block hooks, no generation.
Adapter capture layer ``k`` (the output of decoder block ``k``) is boundary id
``k + 1``; the embedding capture (-1) is id 0. The rendered
``glassbox.prompt/v1`` string is tokenized without adding special tokens.
"""

import time
from collections.abc import Sequence

import numpy as np
import torch
from privacy_guard.analysis.glass_box.activation_input import (
    GlassBoxActivationInput,
    PromptRow,
    token_ids_sha256,
)
from privacy_guard.analysis.glass_box.glimmer_prompt import (
    GlassBoxPrompt,
    GLIMMER_MODEL,
    PROMPT_CONTRACT,
    render_glimmer_v1,
    rendered_sha256,
)
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import (
    EMBEDDING_LAYER,
    GlimmerAdapter,
)
from privacy_guard.attacks.base_attack import BaseAttack


class LocalGlimmerAttack(BaseAttack):
    def __init__(
        self,
        adapter: GlimmerAdapter,
        prompts: Sequence[GlassBoxPrompt],
        layer_ids: Sequence[int] | None = None,
        position: int = -1,
    ) -> None:
        identity = adapter.identity()
        if (identity.repo_id, identity.revision_sha, identity.tokenizer_sha256) != (
            GLIMMER_MODEL.model_id,
            GLIMMER_MODEL.revision,
            GLIMMER_MODEL.tokenizer_sha256,
        ):
            raise ValueError(f"adapter is {identity.repo_id}@{identity.revision_sha}")
        self.adapter = adapter
        self.prompts: tuple[GlassBoxPrompt, ...] = tuple(prompts)
        ids = range(adapter.num_layers + 1) if layer_ids is None else layer_ids
        self.layer_ids: tuple[int, ...] = tuple(sorted(set(ids)))
        if (
            not self.layer_ids
            or not 0 <= self.layer_ids[0] <= self.layer_ids[-1] <= adapter.num_layers
        ):
            raise ValueError(
                f"layer ids {self.layer_ids} outside 0..{adapter.num_layers}"
            )
        if not self.prompts or position >= 0:
            raise ValueError("need at least one prompt and a negative position")
        self.position = position
        self.prompt_token_ids: list[list[int]] = []

    def tokenize(self, rendered: str) -> list[int]:
        encoded = self.adapter.tokenizer(rendered, add_special_tokens=False)
        return [int(t) for t in encoded["input_ids"]]

    def run_attack(self) -> GlassBoxActivationInput:
        capture = [layer_id - 1 for layer_id in self.layer_ids]
        rows, activations = [], []
        self.prompt_token_ids = []
        for prompt in self.prompts:
            rendered = render_glimmer_v1(prompt.text)
            ids = self.tokenize(rendered)
            input_ids = torch.tensor(
                [ids], dtype=torch.long, device=self.adapter.device
            )
            started = time.perf_counter()
            out = self.adapter.forward_capture(
                input_ids, layers=capture, compute_logits=False
            )
            states = np.stack(
                [
                    out.residuals[k][0, self.position].float().cpu().numpy()
                    for k in capture
                ]
            )
            seconds = time.perf_counter() - started
            rows.append(
                PromptRow(
                    task_id=prompt.task_id,
                    commit_sha=prompt.commit_sha,
                    prompt_contract=PROMPT_CONTRACT,
                    prompt_sha256=rendered_sha256(rendered),
                    prompt_tokens=len(ids),
                    latency_ms=seconds * 1000.0,
                    token_ids_sha256=token_ids_sha256(ids),
                )
            )
            activations.append(states)
            self.prompt_token_ids.append(ids)
        identity = self.adapter.identity().to_dict()
        return GlassBoxActivationInput(
            model=GLIMMER_MODEL,
            source_kind="local_hf",
            layer_ids=self.layer_ids,
            rows=rows,
            activations=np.stack(activations).astype(np.float32),
            receipt={
                "model_identity": identity,
                "device": str(self.adapter.device),
                "dtype": str(self.adapter.dtype),
                "embedding_capture_layer": EMBEDDING_LAYER,
            },
            position=self.position,
        )
