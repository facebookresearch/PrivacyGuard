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

"""Unit tests for SectionSensorInput and SectionSensorAnalysisNode."""

import copy
import json
import pickle
import unittest
from typing import Any

import numpy as np
from privacy_guard.analysis.glass_box.sensors.context_packing import SectionSpan
from privacy_guard.analysis.glass_box.sensors.linear_regressor import (
    LinearRegressorScorer,
)
from privacy_guard.analysis.glass_box.sensors.section_sensor_node import (
    SectionSensorAnalysisNode,
    SectionSensorInput,
)


class SectionSensorNodeTest(unittest.TestCase):
    """Tests for multi-section hidden-state attribution and continuous sensor node."""

    def test_section_attribution_ablation_immutability_and_scales(self) -> None:
        rng = np.random.default_rng(123)
        n_tr, n_te = 80, 40

        with self.subTest(
            "dominant_section_attribution_loo_json_pickle_and_immutability"
        ):
            x_instr_tr = rng.normal(size=(n_tr, 6))
            x_doc_tr = rng.normal(size=(n_tr, 4))
            x_tst_tr = rng.normal(size=(n_tr, 5))
            x_instr_te = rng.normal(size=(n_te, 6))
            x_doc_te = rng.normal(size=(n_te, 4))
            x_tst_te = rng.normal(size=(n_te, 5))

            w_i = np.array([0.6, -0.5, 0.3, 0.0, 0.0, 0.0])
            w_t = np.array([1.8, -1.5, 0.9, 0.6, -0.3])
            log_y_tr = (
                1.2
                + x_instr_tr @ w_i
                + x_tst_tr @ w_t
                + rng.normal(scale=0.1, size=n_tr)
            )
            log_y_te = (
                1.2
                + x_instr_te @ w_i
                + x_tst_te @ w_t
                + rng.normal(scale=0.1, size=n_te)
            )
            y_tr = np.exp(log_y_tr)
            y_te = np.exp(log_y_te)
            alphas_list = [0.1, 1.0, 10.0, 100.0]

            inp = SectionSensorInput(
                train_features={
                    "instruction": x_instr_tr,
                    "dockerfile": x_doc_tr,
                    "tests": x_tst_tr,
                },
                test_features={
                    "instruction": x_instr_te,
                    "dockerfile": x_doc_te,
                    "tests": x_tst_te,
                },
                train_targets=y_tr,
                test_targets=y_te,
                train_groups=[f"repo_{i % 10}" for i in range(n_tr)],
                section_coverage_test={
                    "instruction": 1.0,
                    "dockerfile": 0.95,
                    "tests": 0.80,
                },
            )
            node = SectionSensorAnalysisNode(
                inp,
                target_name="usd_cost",
                target_transform="log",
                alphas=alphas_list,
                n_splits=5,
                tail_fraction=0.20,
            )
            # Mutating caller arrays/lists post-init must not affect node invariants
            x_instr_tr[0, 0] = np.nan
            y_tr[0] = -999.0
            y_te[:] = 1.0
            alphas_list.clear()
            ro_map: Any = inp.train_features
            with self.assertRaises(TypeError):
                ro_map["x"] = x_doc_tr

            out = node.run_analysis()
            self.assertEqual(
                [e.section_name for e in out.section_attributions],
                ["tests", "instruction", "dockerfile"],
            )
            self.assertEqual(out.dominant_section, "tests")
            self.assertGreater(out.joint_metrics.r2, 0.95)
            self.assertGreater(out.joint_metrics.tail_auroc, 0.95)
            assert node.joint_manifest is not None
            self.assertTrue(node.joint_manifest.verify_digest())

            by_sec = {e.section_name: e for e in out.section_attributions}
            self.assertGreater(by_sec["tests"].leave_one_out_r2_drop, 0.50)
            self.assertGreater(by_sec["tests"].leave_one_out_tail_auroc_drop, 0.10)
            self.assertLess(abs(by_sec["dockerfile"].leave_one_out_r2_drop), 0.05)
            self.assertAlmostEqual(
                sum(e.weight_l2_share for e in out.section_attributions), 1.0, places=10
            )
            self.assertGreater(by_sec["tests"].weight_l2_share, 0.70)

            # Strict JSON serialization, pickle, and deepcopy roundtrips
            out_dict = node.compute_outputs()
            parsed = json.loads(json.dumps(out_dict, allow_nan=False))
            self.assertEqual(parsed["joint_metrics"]["n_samples"], n_te)
            self.assertEqual(
                pickle.loads(pickle.dumps(out)).joint_manifest_sha256,
                out.joint_manifest_sha256,
            )
            self.assertEqual(
                copy.deepcopy(node).run_analysis().joint_manifest_sha256,
                out.joint_manifest_sha256,
            )

        with self.subTest("single_section_zero_weights_log1p_clip_and_extreme_scales"):
            # Single section + log1p + clip bounds actively affect evaluated metrics
            x_tr = rng.normal(size=(30, 4))
            x_te = rng.normal(size=(15, 4))
            y_tr = np.expm1(np.clip(2.0 + x_tr[:, 0], 0.1, 4.0))
            y_te = np.expm1(np.clip(2.0 + x_te[:, 0], 0.1, 4.0))
            inp_1 = SectionSensorInput(
                {"instruction": x_tr}, {"instruction": x_te}, y_tr, y_te
            )
            out_unclipped = SectionSensorAnalysisNode(
                inp_1, target_transform="log1p", n_splits=3
            ).run_analysis()
            out_clipped = SectionSensorAnalysisNode(
                inp_1, target_transform="log1p", n_splits=3, clip_min=2.0, clip_max=2.0
            ).run_analysis()
            self.assertEqual(
                out_unclipped.section_attributions[0].leave_one_out_r2_drop, 0.0
            )
            self.assertAlmostEqual(
                out_unclipped.section_attributions[0].weight_l2_share, 1.0, places=10
            )
            self.assertNotAlmostEqual(
                out_clipped.joint_metrics.r2, out_unclipped.joint_metrics.r2, places=3
            )

            # Constant features -> zero-weight joint model -> 0.0 shares (no NaN)
            inp_z = SectionSensorInput(
                {"a": np.ones((10, 2)), "b": np.ones((10, 2))},
                {"a": np.ones((6, 2)), "b": np.ones((6, 2))},
                np.arange(1.0, 11.0),
                np.arange(1.0, 7.0),
            )
            out_z = SectionSensorAnalysisNode(inp_z, n_splits=2).run_analysis()
            self.assertEqual(
                [e.weight_l2_share for e in out_z.section_attributions], [0.0, 0.0]
            )

            # Extreme weight scales (tiny weights <= 1e-165 via huge alpha; huge weights 1e140)
            for y_scale, alpha_val in ((1e-100, 1e80), (1e140, 1e-6)):
                xa = rng.normal(size=(20, 3))
                xb = rng.normal(size=(20, 3))
                xa_t = rng.normal(size=(10, 3))
                xb_t = rng.normal(size=(10, 3))
                inp_sc = SectionSensorInput(
                    {"a": xa, "b": xb},
                    {"a": xa_t, "b": xb_t},
                    xa[:, 0] * y_scale,
                    xa_t[:, 0] * y_scale,
                )
                out_sc = SectionSensorAnalysisNode(
                    inp_sc, alphas=(alpha_val,), n_splits=2
                ).run_analysis()
                shares = [e.weight_l2_share for e in out_sc.section_attributions]
                self.assertTrue(all(np.isfinite(s) for s in shares))
                self.assertAlmostEqual(sum(shares), 1.0, places=6)

    def test_from_hidden_states_masked_coverage_and_scorer_integration(self) -> None:
        rng = np.random.default_rng(7)
        n_tr, n_te, seq_len, d_model = 40, 20, 12, 8

        with self.subTest(
            "interior_section_beats_last_and_masked_span_coverage_is_exact"
        ):
            h_tr = rng.normal(scale=0.15, size=(n_tr, seq_len, d_model)).astype(
                np.float32
            )
            h_te = rng.normal(scale=0.15, size=(n_te, seq_len, d_model)).astype(
                np.float32
            )
            sig_tr = rng.normal(size=n_tr)
            sig_te = rng.normal(size=n_te)
            # Put strong signal strictly in interior `instruction` [0, 5) — NOT at final token 11!
            h_tr[:, 0:5, 0] += sig_tr[:, None].astype(np.float32) * 3.5
            h_te[:, 0:5, 0] += sig_te[:, None].astype(np.float32) * 3.5

            y_tr = np.exp(1.0 + 0.8 * sig_tr + rng.normal(scale=0.04, size=n_tr))
            y_te = np.exp(1.0 + 0.8 * sig_te + rng.normal(scale=0.04, size=n_te))

            # Mask out tokens [8, 12) on half of test rows so non-empty `tests` span [8, 12) has 50% real coverage!
            te_mask = np.ones((n_te, seq_len), dtype=np.int64)
            te_mask[10:, 8:12] = 0

            tr_spans = [
                (
                    SectionSpan("instruction", 0, 5),
                    SectionSpan("dockerfile", 5, 8),
                    SectionSpan("tests", 8, 12),
                )
                for _ in range(n_tr)
            ]
            te_spans = [
                (
                    SectionSpan("instruction", 0, 5),
                    SectionSpan("dockerfile", 5, 8)
                    if i < 10
                    else SectionSpan("dockerfile", 0, 0),
                    SectionSpan("tests", 8, 12),
                )
                for i in range(n_te)
            ]

            inp = SectionSensorInput.from_hidden_states(
                train_hidden=h_tr,
                test_hidden=h_te,
                train_targets=y_tr,
                test_targets=y_te,
                section_names=("instruction", "dockerfile", "tests"),
                train_section_spans=tr_spans,
                test_section_spans=te_spans,
                test_attention_mask=te_mask,
                global_poolings=("last",),
            )
            self.assertEqual(
                inp.section_names, ("last", "instruction", "dockerfile", "tests")
            )
            self.assertAlmostEqual(inp.section_coverage_test["instruction"], 1.0)
            self.assertAlmostEqual(inp.section_coverage_test["dockerfile"], 0.5)
            self.assertAlmostEqual(inp.section_coverage_test["tests"], 0.5)

            node = SectionSensorAnalysisNode(
                inp,
                target_name="expected_cost_usd",
                target_transform="log",
                alphas=(0.1, 1.0, 10.0),
                n_splits=4,
            )
            out = node.run_analysis()
            self.assertEqual(out.dominant_section, "instruction")
            by_h = {e.section_name: e for e in out.section_attributions}
            self.assertGreater(by_h["instruction"].solo_metrics.r2, 0.95)
            self.assertLess(by_h["last"].solo_metrics.r2, 0.25)
            self.assertGreater(out.joint_metrics.r2, 0.80)

            assert node.joint_manifest is not None
            scorer = LinearRegressorScorer(node.joint_manifest)
            x_te_joint = np.concatenate(
                [inp.test_features[k] for k in inp.section_names], axis=1
            )
            voi = scorer.predict_bounded_voi(
                np.full(n_te, 0.5),
                x_te_joint,
                cost_reference=float(np.median(y_tr)),
                gamma=0.75,
            )
            self.assertEqual(voi.shape, (n_te,))
            self.assertTrue(bool(np.all((voi >= 0.0) & (voi < 1.0))))

        with self.subTest("default_global_poolings_is_strictly_per_section"):
            inp_sec_only = SectionSensorInput.from_hidden_states(
                train_hidden=h_tr,
                test_hidden=h_te,
                train_targets=y_tr,
                test_targets=y_te,
                section_names=("instruction", "dockerfile", "tests"),
                train_section_spans=tr_spans,
                test_section_spans=te_spans,
            )
            self.assertEqual(
                inp_sec_only.section_names, ("instruction", "dockerfile", "tests")
            )

    def test_input_and_config_validation_errors(self) -> None:
        x_tr = np.ones((6, 3), dtype=np.float64)
        x_te = np.ones((4, 3), dtype=np.float64)
        y_tr = np.arange(1.0, 7.0)
        y_te = np.arange(1.0, 5.0)
        h_tr = np.ones((4, 6, 4), dtype=np.float32)
        h_te = np.ones((4, 6, 4), dtype=np.float32)
        sp_ok = [((0, 3), (3, 6)) for _ in range(4)]

        with self.subTest("section_input_and_from_hidden_states_errors"):
            with self.assertRaises(ValueError):
                SectionSensorInput({"a": x_tr}, {"b": x_te}, y_tr, y_te)
            with self.assertRaises(ValueError):
                SectionSensorInput({"a": x_tr}, {"a": np.ones((4, 2))}, y_tr, y_te)
            with self.assertRaises(ValueError):
                SectionSensorInput(
                    {"a": x_tr},
                    {"a": x_te},
                    y_tr,
                    y_te,
                    section_coverage_test={"a": 10**400},
                )
            with self.assertRaises(ValueError):
                SectionSensorInput(
                    {"a": x_tr}, {"a": x_te}, y_tr, y_te, train_groups=np.zeros((6, 2))
                )
            bad_unhash: Any = [["g"] for _ in range(6)]
            with self.assertRaises(ValueError):
                SectionSensorInput(
                    {"a": x_tr}, {"a": x_te}, y_tr, y_te, train_groups=bad_unhash
                )
            # Mismatched d_model between train_hidden and test_hidden rejected upfront
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    np.ones((4, 6, 8), dtype=np.float32),
                    y_tr[:4],
                    y_te,
                    ("a", "b"),
                    sp_ok,
                    sp_ok,
                )
            # Span count mismatch and SectionSpan.name mismatch rejected upfront
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    h_te,
                    y_tr[:4],
                    y_te,
                    ("a",),
                    sp_ok,
                    sp_ok,
                )
            swapped = [
                (SectionSpan("b", 0, 3), SectionSpan("a", 3, 6)) for _ in range(4)
            ]
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    h_te,
                    y_tr[:4],
                    y_te,
                    ("a", "b"),
                    swapped,
                    sp_ok,
                )
            # Duplicate / bare-string global_poolings & invalid section_names rejected with ValueError
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    h_te,
                    y_tr[:4],
                    y_te,
                    ("a", "b"),
                    sp_ok,
                    sp_ok,
                    global_poolings=("last", "last"),
                )
            bad_pool: Any = "last"
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    h_te,
                    y_tr[:4],
                    y_te,
                    ("a", "b"),
                    sp_ok,
                    sp_ok,
                    global_poolings=bad_pool,
                )
            bad_names: Any = [["a"], ["b"]]
            with self.assertRaises(ValueError):
                SectionSensorInput.from_hidden_states(
                    h_tr,
                    h_te,
                    y_tr[:4],
                    y_te,
                    bad_names,
                    sp_ok,
                    sp_ok,
                )

        with self.subTest("upfront_node_config_validation_errors"):
            inp = SectionSensorInput(
                {"a": x_tr},
                {"a": x_te},
                y_tr,
                y_te,
                train_groups=["g0", "g0", "g0", "g1", "g1", "g1"],
            )
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(inp, target_transform="sqrt")
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(inp, alphas=())
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(inp, alphas=(-1.0,))
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(
                    inp, n_splits=3
                )  # only 2 unique train_groups!
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(inp, n_splits=2, clip_min=5.0, clip_max=1.0)
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(inp, n_splits=2, target_name="  ")
            const_inp = SectionSensorInput({"a": x_tr}, {"a": x_te}, y_tr, np.ones(4))
            with self.assertRaises(ValueError):
                SectionSensorAnalysisNode(const_inp, n_splits=2)
