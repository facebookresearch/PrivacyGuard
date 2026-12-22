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
``k + 1``; the embedding capture (-1) is id 0. Supports both Muse Glimmer 1.0
(``glassbox.prompt/v1``) and Muse Glimmer 1.5 (``glassbox.prompt/v1.5``), and
can read multiple negative prompt positions in a single forward pass.
"""

import time
from collections.abc import Sequence

import numpy as np
import torch
from privacy_guard.analysis.glass_box.activation_input import (
    GlassBoxActivationInput,
    ModelRef,
    PromptRow,
    token_ids_sha256,
)
from privacy_guard.analysis.glass_box.glimmer_prompt import (
    default_prompt_contract,
    GlassBoxPrompt,
    GLIMMER_1_5_MODEL,
    GLIMMER_1_5_REASONING_EFFORT,
    match_glimmer_model,
    PROMPT_CONTRACT,
    prompt_contract_id,
    PROMPT_CONTRACT_V1_5,
    PROMPT_CONTRACT_V1_5_PREFIX,
    render_for_model,
    rendered_sha256,
)
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import (
    EMBEDDING_LAYER,
    GlimmerAdapter,
)
from privacy_guard.attacks.base_attack import BaseAttack

_VALID_PROMPT_CONTRACTS: frozenset[str] = frozenset(
    {PROMPT_CONTRACT, PROMPT_CONTRACT_V1_5, PROMPT_CONTRACT_V1_5_PREFIX}
)


class LocalGlimmerAttack(BaseAttack):
    def __init__(
        self,
        adapter: GlimmerAdapter,
        prompts: Sequence[GlassBoxPrompt],
        layer_ids: Sequence[int] | None = None,
        position: int = -1,
        *,
        prompt_contract: str | None = None,
        reasoning_effort: str = "xhigh",
    ) -> None:
        identity = adapter.identity()
        self.model: ModelRef = match_glimmer_model(
            identity.repo_id, identity.revision_sha, identity.tokenizer_sha256
        )
        self.adapter = adapter
        self.prompts: tuple[GlassBoxPrompt, ...] = tuple(prompts)
        has_turns = any(p.turns for p in self.prompts)
        all_turns = bool(self.prompts) and all(p.turns for p in self.prompts)
        if has_turns and not all_turns:
            raise ValueError(
                "cannot mix single-turn and multi-turn prompts in one attack"
            )
        if any(p.turns and p.text for p in self.prompts):
            raise ValueError("each prompt must provide either text or turns, not both")
        if prompt_contract is None:
            if all_turns:
                if self.model != GLIMMER_1_5_MODEL:
                    raise ValueError(
                        f"multi-turn prefix default requires {GLIMMER_1_5_MODEL.model_id!r}; "
                        f"pass prompt_contract={PROMPT_CONTRACT_V1_5_PREFIX!r} explicitly"
                    )
                contract = PROMPT_CONTRACT_V1_5_PREFIX
            else:
                contract = default_prompt_contract(self.model)
        else:
            contract = prompt_contract
        if contract not in _VALID_PROMPT_CONTRACTS:
            raise ValueError(f"unsupported prompt_contract {contract!r}")
        if contract == PROMPT_CONTRACT_V1_5_PREFIX and not all_turns:
            raise ValueError(
                f"{PROMPT_CONTRACT_V1_5_PREFIX!r} requires non-empty turns on every prompt"
            )
        if all_turns and contract != PROMPT_CONTRACT_V1_5_PREFIX:
            raise ValueError(
                f"multi-turn prompts require {PROMPT_CONTRACT_V1_5_PREFIX!r}, got {contract!r}"
            )
        if (
            contract in {PROMPT_CONTRACT_V1_5, PROMPT_CONTRACT_V1_5_PREFIX}
            and reasoning_effort not in GLIMMER_1_5_REASONING_EFFORT
        ):
            raise ValueError(f"unsupported reasoning_effort {reasoning_effort!r}")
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
        self.prompt_contract: str = contract
        self.reasoning_effort: str = reasoning_effort
        self.prompt_token_ids: list[list[int]] = []

    def tokenize(self, rendered: str) -> list[int]:
        encoded = self.adapter.tokenizer(rendered, add_special_tokens=False)
        return [int(t) for t in encoded["input_ids"]]

    def run_attack_positions(
        self, positions: Sequence[int]
    ) -> dict[int, GlassBoxActivationInput]:
        """Extract activations for every requested negative position in one forward pass per prompt."""
        unique_positions = tuple(dict.fromkeys(int(p) for p in positions))
        if not unique_positions or any(p >= 0 for p in unique_positions):
            raise ValueError(
                f"positions must be a non-empty sequence of negative ints, got {positions!r}"
            )
        min_pos = min(unique_positions)
        prepared: list[tuple[GlassBoxPrompt, str, str, list[int]]] = []
        for prompt in self.prompts:
            rendered, contract = render_for_model(
                self.model,
                prompt.text,
                prompt_contract=self.prompt_contract,
                reasoning_effort=self.reasoning_effort,
                turns=prompt.turns,
            )
            ids = self.tokenize(rendered)
            if abs(min_pos) > len(ids):
                raise ValueError(
                    f"position {min_pos} out of bounds for prompt {prompt.task_id!r} "
                    f"with {len(ids)} tokens"
                )
            prepared.append((prompt, rendered, contract, ids))
        capture = [layer_id - 1 for layer_id in self.layer_ids]
        rows: list[PromptRow] = []
        by_position: dict[int, list[np.ndarray]] = {p: [] for p in unique_positions}
        token_ids_out: list[list[int]] = []
        for prompt, rendered, contract, ids in prepared:
            input_ids = torch.tensor(
                [ids], dtype=torch.long, device=self.adapter.device
            )
            started = time.perf_counter()
            out = self.adapter.forward_capture(
                input_ids, layers=capture, compute_logits=False
            )
            for pos in unique_positions:
                states = np.stack(
                    [out.residuals[k][0, pos].float().cpu().numpy() for k in capture]
                )
                by_position[pos].append(states)
            seconds = time.perf_counter() - started
            rows.append(
                PromptRow(
                    task_id=prompt.task_id,
                    commit_sha=prompt.commit_sha,
                    prompt_contract=contract,
                    prompt_sha256=rendered_sha256(rendered),
                    prompt_tokens=len(ids),
                    latency_ms=seconds * 1000.0,
                    token_ids_sha256=token_ids_sha256(ids),
                )
            )
            token_ids_out.append(ids)
        self.prompt_token_ids = token_ids_out
        identity = self.adapter.identity().to_dict()
        effective_contract = prompt_contract_id(
            self.prompt_contract, self.reasoning_effort
        )
        receipt: dict[str, object] = {
            "model_identity": identity,
            "device": str(self.adapter.device),
            "dtype": str(self.adapter.dtype),
            "embedding_capture_layer": EMBEDDING_LAYER,
            "prompt_contract": effective_contract,
        }
        if self.prompt_contract in {PROMPT_CONTRACT_V1_5, PROMPT_CONTRACT_V1_5_PREFIX}:
            receipt["reasoning_effort"] = self.reasoning_effort
        return {
            pos: GlassBoxActivationInput(
                model=self.model,
                source_kind="local_hf",
                layer_ids=self.layer_ids,
                rows=rows,
                activations=np.stack(by_position[pos]).astype(np.float32),
                receipt=receipt,
                position=pos,
            )
            for pos in unique_positions
        }

    def run_attack(self) -> GlassBoxActivationInput:
        return self.run_attack_positions((self.position,))[self.position]
