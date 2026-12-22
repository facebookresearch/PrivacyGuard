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

import unittest
from dataclasses import dataclass
from typing import Any

import torch
from privacy_guard.analysis.glass_box.glimmer_prompt import (
    ConversationTurn,
    GlassBoxPrompt,
    GLIMMER_1_5_MODEL,
    GLIMMER_MODEL,
    PROMPT_CONTRACT,
    PROMPT_CONTRACT_V1_5,
    PROMPT_CONTRACT_V1_5_PREFIX,
)
from privacy_guard.attacks.glass_box.local_glimmer_attack import LocalGlimmerAttack

D = GLIMMER_MODEL.hidden_size


@dataclass
class _Identity:
    repo_id: str = GLIMMER_MODEL.model_id
    revision_sha: str = GLIMMER_MODEL.revision
    tokenizer_sha256: str = GLIMMER_MODEL.tokenizer_sha256

    def to_dict(self) -> dict[str, object]:
        return {"repo_id": self.repo_id}


@dataclass
class _Capture:
    residuals: dict[int, torch.Tensor]


class _FakeAdapter:
    """Capture layer k holds the value k + 1 at the last token and -(k + 1) elsewhere."""

    num_layers = GLIMMER_MODEL.num_layers
    device = torch.device("cpu")
    dtype = torch.bfloat16

    def __init__(self, identity: _Identity) -> None:
        self._identity = identity
        self.forward_calls = 0

    def identity(self) -> _Identity:
        return self._identity

    def tokenizer(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert not add_special_tokens
        return {"input_ids": list(range(len(text) % 7 + 3))}

    def forward_capture(
        self, input_ids: torch.Tensor, layers: list[int], compute_logits: bool
    ) -> _Capture:
        self.forward_calls += 1
        n = input_ids.shape[1]
        residuals = {}
        for k in layers:
            value = torch.empty((1, n, D))
            for idx in range(n):
                dist_from_end = n - 1 - idx
                value[0, idx] = (
                    float(k + 1)
                    if dist_from_end == 0
                    else -float((k + 1) * dist_from_end)
                )
            residuals[k] = value
        return _Capture(residuals)


class LocalGlimmerAttackTest(unittest.TestCase):
    def test_boundary_ids_and_position(self) -> None:
        prompts = [GlassBoxPrompt("t1", "c1", "hello")]
        adapter: Any = _FakeAdapter(_Identity())
        source = LocalGlimmerAttack(
            adapter, prompts, layer_ids=[0, 36, 52]
        ).run_attack()
        with self.subTest("id i reads capture i - 1 at the last token"):
            self.assertEqual(source.model, GLIMMER_MODEL)
            self.assertEqual(source.layer_ids, (0, 36, 52))
            self.assertEqual(float(source.layer(0)[0, 0]), 0.0)
            self.assertEqual(float(source.layer(36)[0, 0]), 36.0)
            self.assertEqual(float(source.layer(52)[0, 0]), 52.0)
            self.assertEqual(source.rows[0].prompt_contract, PROMPT_CONTRACT)
        with self.subTest("position -2 reads the token before"):
            earlier = LocalGlimmerAttack(adapter, prompts, layer_ids=[36], position=-2)
            self.assertEqual(float(earlier.run_attack().layer(36)[0, 0]), -36.0)
        with self.subTest("another checkpoint or tokenizer is refused"):
            for wrong in (
                _Identity(revision_sha="0" * 40),
                _Identity(tokenizer_sha256="x"),
            ):
                other: Any = _FakeAdapter(wrong)
                with self.assertRaises(ValueError):
                    LocalGlimmerAttack(other, prompts)
        with self.subTest("out-of-range layer ids are refused before any forward"):
            for bad in ([53], [-1, 0], []):
                with self.assertRaisesRegex(ValueError, "outside 0..52"):
                    LocalGlimmerAttack(adapter, prompts, layer_ids=bad)

    def test_glimmer_1_5_and_multi_position_prefix(self) -> None:
        id_1_5 = _Identity(
            repo_id=GLIMMER_1_5_MODEL.model_id,
            revision_sha=GLIMMER_1_5_MODEL.revision,
            tokenizer_sha256=GLIMMER_1_5_MODEL.tokenizer_sha256,
        )
        prompts = [GlassBoxPrompt("t1", "c1", "solve binary search")]
        with self.subTest(
            "glimmer 1.5 defaults to v1.5 contract and allows v1 override"
        ):
            adapter: Any = _FakeAdapter(id_1_5)
            out = LocalGlimmerAttack(adapter, prompts, layer_ids=[0, 52]).run_attack()
            self.assertEqual(out.model, GLIMMER_1_5_MODEL)
            self.assertEqual(out.rows[0].prompt_contract, PROMPT_CONTRACT_V1_5)
            out_v1 = LocalGlimmerAttack(
                adapter, prompts, layer_ids=[52], prompt_contract=PROMPT_CONTRACT
            ).run_attack()
            self.assertEqual(out_v1.rows[0].prompt_contract, PROMPT_CONTRACT)
        with self.subTest("multi-position readout runs one forward pass per prompt"):
            adapter_mp: Any = _FakeAdapter(id_1_5)
            attack = LocalGlimmerAttack(
                adapter_mp, prompts, layer_ids=[36], reasoning_effort="low"
            )
            outputs = attack.run_attack_positions((-1, -2, -3))
            self.assertEqual(adapter_mp.forward_calls, 1)
            self.assertEqual(sorted(outputs), [-3, -2, -1])
            self.assertEqual(float(outputs[-1].layer(36)[0, 0]), 36.0)
            self.assertEqual(float(outputs[-2].layer(36)[0, 0]), -36.0)
            self.assertEqual(float(outputs[-3].layer(36)[0, 0]), -72.0)
            self.assertEqual(
                outputs[-1].rows[0].prompt_contract,
                f"{PROMPT_CONTRACT_V1_5};effort=low",
            )
            self.assertEqual(outputs[-1].receipt["reasoning_effort"], "low")
            # Invalid second prompt fails before any forward call runs.
            adapter_fail: Any = _FakeAdapter(id_1_5)
            bad_batch = [
                GlassBoxPrompt("t1", "c1", "", turns=(ConversationTurn("user", "ok"),)),
                GlassBoxPrompt(
                    "t2", "c2", "", turns=(ConversationTurn("tool", "no_name"),)
                ),
            ]
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(adapter_fail, bad_batch, layer_ids=[36]).run_attack()
            self.assertEqual(adapter_fail.forward_calls, 0)
            with self.assertRaises(ValueError):
                attack.run_attack_positions((0,))
            with self.assertRaises(ValueError):
                attack.run_attack_positions((-100,))
        with self.subTest("early-turn rollout prefix contract and validation"):
            adapter_pref: Any = _FakeAdapter(id_1_5)
            turns = (
                ConversationTurn(role="user", content="fix bug"),
                ConversationTurn(
                    role="assistant",
                    reasoning="inspect tests",
                    content="running pytest",
                    recipient="commentary",
                ),
                ConversationTurn(role="tool", tool_name="bash", content="1 failed"),
            )
            prefix_prompts = [GlassBoxPrompt("t1", "c1", "", turns=turns)]
            out_pref = LocalGlimmerAttack(
                adapter_pref, prefix_prompts, layer_ids=[26, 52]
            ).run_attack()
            self.assertEqual(
                out_pref.rows[0].prompt_contract, PROMPT_CONTRACT_V1_5_PREFIX
            )
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(
                    adapter_pref, prompts + prefix_prompts, layer_ids=[26]
                )
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(
                    adapter_pref,
                    [GlassBoxPrompt("t1", "c1", "both", turns=turns)],
                    layer_ids=[26],
                )
            adapter_v1: Any = _FakeAdapter(_Identity())
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(adapter_v1, prefix_prompts, layer_ids=[26])
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(
                    adapter_pref, prompts, layer_ids=[26], prompt_contract="bad/v0"
                )
            with self.assertRaises(ValueError):
                LocalGlimmerAttack(
                    adapter_pref, prompts, layer_ids=[26], reasoning_effort="turbo"
                )
