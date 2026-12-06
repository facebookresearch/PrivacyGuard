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
    GlassBoxPrompt,
    GLIMMER_MODEL,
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

    def identity(self) -> _Identity:
        return self._identity

    def tokenizer(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert not add_special_tokens
        return {"input_ids": list(range(len(text) % 7 + 3))}

    def forward_capture(
        self, input_ids: torch.Tensor, layers: list[int], compute_logits: bool
    ) -> _Capture:
        n = input_ids.shape[1]
        residuals = {}
        for k in layers:
            value = torch.full((1, n, D), -(k + 1.0))
            value[0, -1] = k + 1.0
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
            self.assertEqual(source.layer_ids, (0, 36, 52))
            self.assertEqual(float(source.layer(0)[0, 0]), 0.0)
            self.assertEqual(float(source.layer(36)[0, 0]), 36.0)
            self.assertEqual(float(source.layer(52)[0, 0]), 52.0)
            self.assertEqual(source.rows[0].prompt_tokens, len("hello") % 7 + 3)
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
