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

import dataclasses
import os
import tempfile
import unittest

import numpy as np
from privacy_guard.analysis.glass_box.activation_input import (
    check_comparable,
    GlassBoxActivationInput,
    ModelRef,
    PromptRow,
)
from privacy_guard.analysis.glass_box.glass_box_node import (
    GlassBoxScoreNode,
    LinearProbeScorer,
    PROBE_SCHEMA,
)
from privacy_guard.analysis.glass_box.glimmer_prompt import (
    render_glimmer_v1,
    select_prompt_path,
    task_prompt,
)

MODEL = ModelRef(model_id="m", revision="r", num_layers=4, hidden_size=8)
ROWS = [
    PromptRow("t1", "c1", "p/v1", "a" * 64, 5),
    PromptRow("t2", "c2", "p/v1", "b" * 64, 9),
]


def _input(
    layer_ids: list[int], activations: np.ndarray, kind: str = "local_hf"
) -> GlassBoxActivationInput:
    return GlassBoxActivationInput(
        model=MODEL,
        source_kind=kind,
        layer_ids=layer_ids,
        rows=ROWS,
        activations=activations.astype(np.float32),
        receipt={"note": "test"},
    )


class GlassBoxTest(unittest.TestCase):
    def test_input_validation_and_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        acts = rng.normal(size=(2, 2, 8))
        source = _input([1, 3], acts)
        with self.subTest("layer lookup and metadata table"):
            np.testing.assert_allclose(source.layer(3), acts[:, 1], rtol=1e-6)
            self.assertEqual(list(source.df_train_user["task_id"]), ["t1", "t2"])
        with self.subTest("save and load keep everything"):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "a.npz")
                source.save(path)
                loaded = GlassBoxActivationInput.load(path)
            self.assertEqual(loaded.metadata(), source.metadata())
            np.testing.assert_array_equal(loaded.activations, source.activations)
        with self.subTest("different tokenization is not comparable"):
            other = GlassBoxActivationInput(
                model=MODEL,
                source_kind="served_hidden_states",
                layer_ids=[1, 3],
                rows=[dataclasses.replace(ROWS[0], prompt_tokens=6), ROWS[1]],
                activations=acts.astype(np.float32),
                receipt={},
            )
            with self.assertRaises(ValueError):
                check_comparable(source, other)
        bad = {
            "unsorted ids": lambda: _input([3, 1], acts),
            "id beyond num_layers": lambda: _input([1, 5], acts),
            "wrong shape": lambda: _input([1], acts),
            "unknown source": lambda: _input([1, 3], acts, kind="other"),
            "nan": lambda: _input([1, 3], np.full((2, 2, 8), np.nan)),
        }
        for name, build in bad.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    build()

    def test_scores_and_parity(self) -> None:
        rng = np.random.default_rng(1)
        all_layers = rng.normal(size=(2, 5, 8))
        reference = _input([0, 1, 2, 3, 4], all_layers)
        served = _input(
            [2, 4], all_layers[:, [2, 4]] * (1 + 1e-3), kind="served_hidden_states"
        )
        manifest = {
            "schema": PROBE_SCHEMA,
            "probe_version": "probe_test",
            "readout": {"layer_id": 2},
            "scorer": {
                "mean": [0.3] * 8,
                "scale": [2.0] * 8,
                "w": [0.5] * 8,
                "b": -0.1,
            },
        }
        scorer = LinearProbeScorer.from_manifest(manifest)
        out = GlassBoxScoreNode(
            served, scorers=[scorer], reference=reference
        ).run_analysis()
        with self.subTest("probe score is the sigmoid of the linear term"):
            h = served.layer(2).astype(np.float64)
            expected = 1 / (1 + np.exp(-(((h - 0.3) / 2.0) @ np.full(8, 0.5) - 0.1)))
            np.testing.assert_allclose(out.scores["probe_test"], expected, rtol=1e-9)
        with self.subTest("matching ids agree, neighbours do not"):
            by_layer = {p.layer_id: p for p in out.parity}
            self.assertEqual(sorted(by_layer), [2, 4])
            self.assertGreater(by_layer[2].cosine_min, 0.9999)
            self.assertLess(by_layer[2].rel_l2_max, 2e-3)
            self.assertLess(by_layer[2].neighbour_cosine_mean[1], 0.9)
            self.assertEqual(sorted(by_layer[4].neighbour_cosine_mean), [3])
            diff = out.score_abs_diff_max["probe_test"]
            assert diff is not None
            self.assertLess(diff, 1e-2)

    def test_prompt_contract(self) -> None:
        with self.subTest("instruction.md wins, then the lowest numbered step"):
            files = {"steps/10_b/instruction.md": "b", "steps/2_a/instruction.md": "a"}
            self.assertEqual(select_prompt_path(files), "steps/2_a/instruction.md")
            self.assertEqual(
                select_prompt_path({**files, "instruction.md": "x"}), "instruction.md"
            )
            self.assertEqual(select_prompt_path({"prompt.txt": "p"}), "prompt.txt")
            self.assertIsNone(select_prompt_path({"README.md": "r"}))
        with self.subTest("truncation and empty files"):
            cut = task_prompt({"instruction.md": "abcdef"}, max_prompt_chars=4)
            assert cut is not None
            self.assertEqual((cut.text, cut.truncated), ("abcd", True))
            self.assertIsNone(task_prompt({"instruction.md": ""}))
        with self.subTest("rendering ends on the assistant header"):
            rendered = render_glimmer_v1("hi")
            self.assertTrue(rendered.startswith("<|begin_of_text|><|start|>system"))
            self.assertTrue(rendered.endswith("<|message|>hi<|eot|><|start|>assistant"))
