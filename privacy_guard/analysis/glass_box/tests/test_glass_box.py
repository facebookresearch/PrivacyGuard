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
    concept_direction_probe,
    GlassBoxScoreNode,
    LinearProbeScorer,
    PROBE_SCHEMA,
    probe_sha256,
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
            "model": {"id": "m", "revision": "r"},
            "readout": {"layer_id": 2, "prompt_template": "p/v1", "token_index": -1},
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


class GlassBoxProbeStatusTest(unittest.TestCase):
    def test_statuses_and_probe_identity(self) -> None:
        source = _input([1, 3], np.random.default_rng(2).normal(size=(2, 2, 8)))
        manifest = {
            "schema": PROBE_SCHEMA,
            "probe_version": "p1",
            "model": {"id": "m", "revision": "r"},
            "readout": {"layer_id": 3, "token_index": -1, "prompt_template": "p/v1"},
            "scorer": {"mean": [0.0] * 8, "scale": [1.0] * 8, "w": [1.0] * 8, "b": 0.0},
            "gate_passed": False,
        }
        readout = manifest["readout"]
        narrow = {"mean": [0.0] * 4, "scale": [1.0] * 4, "w": [1.0] * 4, "b": 0.0}
        cases = {
            "scored": manifest,
            "model_mismatch": {**manifest, "model": {"id": "m", "revision": "other"}},
            "model_mismatch id": {**manifest, "model": {"id": "x", "revision": "r"}},
            "model_mismatch tokenizer": {
                **manifest,
                "model": {"id": "m", "revision": "r", "tokenizer_sha256": "t" * 64},
            },
            "probe_unpinned": {k: v for k, v in manifest.items() if k != "model"},
            "probe_unpinned position": {
                **manifest,
                "readout": {k: v for k, v in readout.items() if k != "token_index"},
            },
            "probe_sha_mismatch": {**manifest, "sha256_of_body_without_sha": "0" * 64},
            "layer_missing": {**manifest, "readout": {**readout, "layer_id": 2}},
            "position_mismatch": {
                **manifest,
                "readout": {**readout, "token_index": -2},
            },
            "prompt_contract_mismatch": {
                **manifest,
                "readout": {**readout, "prompt_template": "p/v2"},
            },
            "dim_mismatch": {**manifest, "scorer": narrow},
        }
        for case, probe in cases.items():
            status = case.split(" ")[0]
            with self.subTest(case):
                scorer = LinearProbeScorer.from_manifest(probe)
                out = GlassBoxScoreNode(source, scorers=[scorer]).run_analysis()
                self.assertEqual(out.statuses["p1"], [status, status])
                for score in out.scores["p1"]:
                    self.assertEqual(score is None, status != "scored")
        with self.subTest("rows on another prompt contract are masked"):
            rows = [ROWS[0], dataclasses.replace(ROWS[1], prompt_contract="p/v2")]
            mixed = GlassBoxActivationInput(
                model=MODEL,
                source_kind="local_hf",
                layer_ids=[1, 3],
                rows=rows,
                activations=source.activations,
                receipt={"note": "test"},
            )
            out = GlassBoxScoreNode(
                mixed, scorers=[LinearProbeScorer.from_manifest(manifest)]
            ).run_analysis()
            self.assertEqual(out.statuses["p1"], ["scored", "prompt_contract_mismatch"])
            self.assertIsNotNone(out.scores["p1"][0])
            self.assertIsNone(out.scores["p1"][1])
        with self.subTest("probe identity and literal gate flag"):
            self.assertEqual(
                probe_sha256({"b": 2, "a": 1, "sha256_of_body_without_sha": "x"}),
                "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777",
            )
            unsigned = {**manifest, "gate_passed": "false"}
            signed = {**unsigned, "sha256_of_body_without_sha": probe_sha256(unsigned)}
            scorer = LinearProbeScorer.from_manifest(signed)
            self.assertFalse(scorer.gate_passed)
            out = GlassBoxScoreNode(source, scorers=[scorer]).run_analysis()
            self.assertEqual(out.statuses["p1"], ["scored", "scored"])
            self.assertEqual(out.probes["p1"]["probe_sha256"], probe_sha256(unsigned))
        with self.subTest("numpy values hash like their JSON form"):
            arrays = {
                **manifest,
                "scorer": {
                    "mean": np.zeros(8),
                    "scale": np.ones(8),
                    "w": np.ones(8),
                    "b": np.float64(0.0),
                },
            }
            self.assertEqual(probe_sha256(arrays), probe_sha256(manifest))
            scorer = LinearProbeScorer.from_manifest(arrays)
            out = GlassBoxScoreNode(source, scorers=[scorer]).run_analysis()
            self.assertEqual(out.statuses["p1"], ["scored", "scored"])
            self.assertTrue(out.probes["p1"]["research_only"])

    def test_concept_direction_probe(self) -> None:
        rng = np.random.default_rng(3)
        concept = rng.normal(size=(5, 8)) + 3.0 * np.eye(8)[0]
        calibration = rng.normal(size=(64, 8))
        model = {"id": "m", "revision": "r"}
        readout = {"token_index": -1, "prompt_template": "p/v1"}
        built = concept_direction_probe(
            concept,
            rng.normal(size=(5, 8)),
            calibration,
            probe_version="c1",
            layer_id=3,
            model=model,
            readout=readout,
        )
        w = np.asarray(built["scorer"]["w"])
        z = calibration @ w + built["scorer"]["b"]
        with self.subTest("z-scored on the calibration prompts"):
            self.assertAlmostEqual(float(z.mean()), 0.0, places=6)
            self.assertAlmostEqual(float(z.std()), 1.0, places=6)
        with self.subTest("the concept side scores higher and the manifest loads"):
            self.assertGreater(float(w[0]), 0.0)
            self.assertEqual(LinearProbeScorer.from_manifest(built).layer_id, 3)
            self.assertFalse(built["gate_passed"])
        with self.subTest("a 1-D or narrower activation array is refused"):
            for bad in (concept[0], concept[:, :4]):
                with self.assertRaises(ValueError):
                    concept_direction_probe(
                        bad,
                        calibration[:5],
                        calibration,
                        probe_version="c4",
                        layer_id=3,
                        model=model,
                        readout=readout,
                    )
        with self.subTest("unpinned model or equal means are refused"):
            with self.assertRaises(ValueError):
                concept_direction_probe(
                    concept,
                    concept,
                    calibration,
                    probe_version="c2",
                    layer_id=3,
                    model=model,
                    readout=readout,
                )
            with self.assertRaises(ValueError):
                concept_direction_probe(
                    concept,
                    calibration[:5],
                    calibration,
                    probe_version="c3",
                    layer_id=3,
                    model={"model_id": "m"},
                    readout=readout,
                )
