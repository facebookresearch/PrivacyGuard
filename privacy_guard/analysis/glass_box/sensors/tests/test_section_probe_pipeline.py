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

"""End-to-end tests for section_probe_pipeline and cross-module sensors contract."""

import copy
import math
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from privacy_guard.analysis.glass_box.sensors.context_packing import (
    align_section_token_spans,
    pack_sectioned_prompt,
    SectionInput,
    SectionSpan,
)
from privacy_guard.analysis.glass_box.sensors.linear_regressor import (
    fit_dual_ridge_regressor,
    LinearRegressorManifest,
    LinearRegressorScorer,
)
from privacy_guard.analysis.glass_box.sensors.section_probe_pipeline import (
    extract_section_feature_matrix,
    score_section_cost_voi,
    SectionFeatureSpec,
)
from privacy_guard.analysis.glass_box.sensors.section_sensor_node import (
    SectionSensorAnalysisNode,
    SectionSensorInput,
)


def _word_offsets(text: str) -> list[tuple[int, int]]:
    """Deterministic whitespace token offsets for testing char->token alignment."""
    offsets: list[tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        start = i
        while i < n and not text[i].isspace():
            i += 1
        if i > start:
            offsets.append((start, i))
    return offsets


class SectionProbePipelineTest(unittest.TestCase):
    """Cross-module tests for section feature extraction, cost regression, and VOI."""

    def test_end_to_end_pack_align_fit_manifest_score_and_node(self) -> None:
        rng = np.random.default_rng(2026)

        with self.subTest("dockerfile_only_signal_end_to_end_boundary_contract"):
            packed = pack_sectioned_prompt(
                sections=(
                    SectionInput(
                        "instruction", "implement fast parser for nested json", 2.0
                    ),
                    SectionInput(
                        "dockerfile", "FROM python slim RUN apt install gcc", 1.0
                    ),
                    SectionInput("tests", "def test_parser assert parse ok", 1.0),
                ),
                max_chars=500,
            )
            offsets = _word_offsets(packed.text)
            aligned = align_section_token_spans(offsets, packed.spans)
            doc_span = aligned[1]
            self.assertEqual(doc_span.name, "dockerfile")
            self.assertGreater(doc_span.end, doc_span.start)

            seq_len = len(offsets)
            d_model = 6
            n_tr, n_te = 40, 12
            spec = SectionFeatureSpec(
                global_poolings=("last",),
                section_names=("instruction", "dockerfile", "tests"),
            )
            self.assertEqual(spec.expected_feature_dim(d_model), 4 * d_model)

            h_tr = rng.normal(scale=0.12, size=(n_tr, seq_len, d_model)).astype(
                np.float32
            )
            h_te = rng.normal(scale=0.12, size=(n_te, seq_len, d_model)).astype(
                np.float32
            )
            sig_tr = rng.normal(size=n_tr)
            sig_te = rng.normal(size=n_te)
            # Inject signal strictly into the aligned dockerfile token span.
            h_tr[:, doc_span.start : doc_span.end, 0] += (
                sig_tr[:, None].astype(np.float32) * 3.0
            )
            h_te[:, doc_span.start : doc_span.end, 0] += (
                sig_te[:, None].astype(np.float32) * 3.0
            )
            costs_tr = np.exp(1.5 + 0.7 * sig_tr + rng.normal(scale=0.05, size=n_tr))
            costs_te = np.exp(1.5 + 0.7 * sig_te + rng.normal(scale=0.05, size=n_te))

            x_tr, pres_tr = extract_section_feature_matrix(
                h_tr,
                spec,
                token_offsets=[offsets] * n_tr,
                char_spans=[packed.spans] * n_tr,
            )
            self.assertEqual(x_tr.dtype, np.float32)
            self.assertEqual(x_tr.shape, (n_tr, 4 * d_model))
            self.assertTrue(all(all(row) for row in pres_tr))
            # Exact numerical parity on the dockerfile slice (block index 2: last, instr, docker)
            expected_doc_mean = h_tr[:, doc_span.start : doc_span.end, :].mean(axis=1)
            np.testing.assert_allclose(
                x_tr[:, 2 * d_model : 3 * d_model], expected_doc_mean, atol=1e-5
            )

            fit = fit_dual_ridge_regressor(
                x_tr,
                costs_tr,
                target_name="usd_cost",
                target_transform="log",
                alphas=(0.1, 1.0, 10.0),
                n_splits=4,
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                m_path = Path(tmpdir) / "cost_manifest.json"
                pinned_sha = fit.manifest.to_json(m_path)
                loaded = LinearRegressorManifest.from_json(
                    m_path, verify_sha256=True, expected_sha256=pinned_sha
                )
            scorer = LinearRegressorScorer(loaded)
            c_ref = float(np.median(costs_tr))
            probs_te = np.linspace(0.0, 1.0, n_te)

            scored = score_section_cost_voi(
                h_te,
                spec,
                probs_te,
                scorer,
                cost_reference=c_ref,
                gamma=0.75,
                token_offsets=[offsets] * n_te,
                char_spans=[packed.spans] * n_te,
            )
            x_te, _ = extract_section_feature_matrix(
                h_te,
                spec,
                token_offsets=[offsets] * n_te,
                char_spans=[packed.spans] * n_te,
            )
            ref_voi = scorer.predict_bounded_voi(
                probs_te, x_te, cost_reference=c_ref, gamma=0.75
            )
            np.testing.assert_allclose(scored.bounded_voi, ref_voi, atol=1e-12)
            self.assertEqual(
                scored.section_names, ("instruction", "dockerfile", "tests")
            )
            self.assertTrue(all(all(r) for r in scored.section_span_present))
            self.assertEqual(scored.bounded_voi[0], 0.0)
            self.assertGreater(scored.bounded_voi[-1], 0.2)
            self.assertGreater(
                float(np.corrcoef(costs_te, scored.effective_costs)[0, 1]), 0.90
            )
            self.assertEqual(pickle.loads(pickle.dumps(scored)), scored)
            self.assertEqual(copy.deepcopy(scored), scored)

            # Feed the exact aligned spans into SectionSensorAnalysisNode -> dockerfile must win
            sec_inp = SectionSensorInput.from_hidden_states(
                h_tr,
                h_te,
                costs_tr,
                costs_te,
                ("instruction", "dockerfile", "tests"),
                [aligned] * n_tr,
                [aligned] * n_te,
            )
            node_out = SectionSensorAnalysisNode(
                sec_inp, target_transform="log", alphas=(1.0, 10.0), n_splits=4
            ).run_analysis()
            self.assertEqual(node_out.dominant_section, "dockerfile")
            self.assertGreater(node_out.joint_metrics.r2, 0.85)

    def test_token_spans_overflow_safety_masked_presence_and_transforms(self) -> None:
        rng = np.random.default_rng(11)
        h = rng.normal(size=(4, 10, 4)).astype(np.float32)

        with self.subTest(
            "raw_tuple_spans_masked_presence_and_extreme_raw_no_overflow"
        ):
            mask = np.ones((4, 10), dtype=np.int64)
            mask[2:, 6:10] = 0
            spec = SectionFeatureSpec(
                global_poolings=("last",),
                section_names=("instruction", "tests"),
            )
            raw_spans = [((0, 6), (6, 10)) for _ in range(4)]
            feats, presence = extract_section_feature_matrix(
                h, spec, attention_mask=mask, token_spans=raw_spans
            )
            self.assertEqual(feats.shape, (4, 12))
            self.assertEqual(
                presence,
                ((True, True), (True, True), (True, False), (True, False)),
            )

            # Extreme raw=800.0 overflows unclipped exp(), but score_section_cost_voi stays finite
            h_huge = np.full((2, 4, 2), 800.0, dtype=np.float32)
            spec_s = SectionFeatureSpec(global_poolings=("last",))
            m_log = LinearRegressorManifest(
                schema="glassbox.regressor/v1",
                feature_dim=2,
                target_name="usd",
                target_transform="log",
                alpha=1.0,
                mean=(0.0, 0.0),
                scale=(1.0, 1.0),
                weights=(1.0, 0.0),
                intercept=0.0,
            )
            batch_huge = score_section_cost_voi(
                h_huge,
                spec_s,
                np.array([0.0, 0.5]),
                LinearRegressorScorer(m_log),
                cost_reference=2.0,
                gamma=400.0,
                min_cost_ratio=0.25,
                max_cost_ratio=4.0,
            )
            self.assertEqual(batch_huge.clamped_cost_ratios, (4.0, 4.0))
            self.assertEqual(batch_huge.effective_costs, (8.0, 8.0))
            self.assertEqual(batch_huge.bounded_voi[0], 0.0)
            self.assertTrue(
                np.isfinite(batch_huge.bounded_voi[1])
                and 0.0 < batch_huge.bounded_voi[1] <= 1.0
            )

        with self.subTest("log1p_identity_gamma0_and_global_only_mode"):
            spec_g = SectionFeatureSpec(
                global_poolings=("last", "tail_mean"),
                section_names=(),
                tail_fraction=0.5,
            )
            feats_g, pres_g = extract_section_feature_matrix(h, spec_g)
            self.assertEqual(feats_g.shape, (4, 8))
            self.assertEqual(pres_g, ((), (), (), ()))

            for transform in ("identity", "log1p"):
                m = LinearRegressorManifest(
                    schema="glassbox.regressor/v1",
                    feature_dim=8,
                    target_name="usd",
                    target_transform=transform,
                    alpha=1.0,
                    mean=tuple([0.0] * 8),
                    scale=tuple([1.0] * 8),
                    weights=tuple([0.5] + [0.0] * 7),
                    intercept=2.0,
                )
                scorer = LinearRegressorScorer(m)
                probs = np.array([0.0, 0.25, 0.5, 1.0])
                out_t = score_section_cost_voi(
                    h, spec_g, probs, scorer, cost_reference=1.5, gamma=0.5
                )
                ref_t = scorer.predict_bounded_voi(
                    probs, feats_g, cost_reference=1.5, gamma=0.5
                )
                np.testing.assert_allclose(out_t.bounded_voi, ref_t, atol=1e-12)

                out_g0 = score_section_cost_voi(
                    h, spec_g, probs, scorer, cost_reference=1.5, gamma=0.0
                )
                np.testing.assert_allclose(
                    out_g0.bounded_voi, probs / (1.0 + probs), atol=1e-12
                )

            # Verify manifest clip_min / clip_max are honored identically to LinearRegressorScorer
            m_clip = LinearRegressorManifest(
                schema="glassbox.regressor/v1",
                feature_dim=8,
                target_name="usd",
                target_transform="log",
                alpha=1.0,
                mean=tuple([0.0] * 8),
                scale=tuple([1.0] * 8),
                weights=tuple([5.0] + [0.0] * 7),
                intercept=0.0,
                clip_min=0.0,
                clip_max=math.log(3.0),
            )
            sc_clip = LinearRegressorScorer(m_clip)
            out_clip = score_section_cost_voi(
                h, spec_g, np.array([0.2, 0.4, 0.6, 0.8]), sc_clip, cost_reference=2.0
            )
            ref_clip = sc_clip.predict_bounded_voi(
                np.array([0.2, 0.4, 0.6, 0.8]), feats_g, cost_reference=2.0
            )
            np.testing.assert_allclose(out_clip.bounded_voi, ref_clip, atol=1e-12)
            self.assertTrue(
                all(0.5 <= r <= 1.5 + 1e-12 for r in out_clip.clamped_cost_ratios)
            )

    def test_spec_and_pipeline_validation_errors(self) -> None:
        h = np.ones((2, 6, 4), dtype=np.float32)

        with self.subTest("invalid_spec_configurations"):
            for idx, kwargs in enumerate(
                (
                    {"global_poolings": (), "section_names": ()},
                    {"global_poolings": ("unknown",)},
                    {"global_poolings": ("last",), "section_names": ("last",)},
                    {"global_poolings": ("tail25_mean",), "tail_fraction": 0.5},
                    {"global_poolings": ("last", "last")},
                    {"global_poolings": ("last",), "tail_fraction": 10**400},
                    {"global_poolings": ("last",), "tail_fraction": True},
                )
            ):
                bad_kw: Any = kwargs
                with self.subTest(spec_case=idx):
                    with self.assertRaises(ValueError):
                        SectionFeatureSpec(**bad_kw)
            mv_bad: Any = memoryview(b"")
            with self.assertRaises(ValueError):
                SectionFeatureSpec(global_poolings=mv_bad, section_names=("a",))
            with self.assertRaises(ValueError):
                SectionFeatureSpec().expected_feature_dim(0)

        with self.subTest("malformed_spans_offsets_and_attention_mask"):
            spec = SectionFeatureSpec(global_poolings=(), section_names=("a", "b"))
            good_off = [[(i, i + 1) for i in range(6)]] * 2
            good_cs = [(SectionSpan("a", 0, 3), SectionSpan("b", 3, 6))] * 2

            for idx, bad_tok in enumerate(
                (
                    [((0, 3, 99), (3, 6))] * 2,  # 3-tuple
                    [((False, True), (3, 6))] * 2,  # bools
                    [((0.5, 3.0), (3, 6))] * 2,  # floats
                    [(("0", "3"), (3, 6))] * 2,  # strings
                    [((-1, 3), (3, 6))] * 2,  # negative start
                    [((4, 2), (3, 6))] * 2,  # end < start
                    [((0, 7), (3, 6))] * 2,  # end > seq_len
                    [(SectionSpan("b", 0, 3), SectionSpan("a", 3, 6))] * 2,  # swapped
                    {0: [(0, 3), (3, 6)]},  # dict container
                )
            ):
                bt: Any = bad_tok
                with self.subTest(bad_tok_case=idx):
                    with self.assertRaises(ValueError):
                        extract_section_feature_matrix(h, spec, token_spans=bt)

            # Empty/wrong-length offsets, non-sequence char_spans, both/neither provided
            with self.assertRaises(ValueError):
                extract_section_feature_matrix(h, spec)
            with self.assertRaises(ValueError):
                extract_section_feature_matrix(
                    h,
                    spec,
                    token_spans=[((0, 3), (3, 6))] * 2,
                    token_offsets=good_off,
                    char_spans=good_cs,
                )
            for bad_off in (
                [[(i, i + 1) for i in range(5)]] * 2,  # len != seq_len
                ["", ""],  # string rows
                [{}, {}],  # dict rows
            ):
                bo: Any = bad_off
                with self.assertRaises(ValueError):
                    extract_section_feature_matrix(
                        h, spec, token_offsets=bo, char_spans=good_cs
                    )
            dict_cs: Any = [{SectionSpan("a", 0, 3): 1, SectionSpan("b", 3, 6): 2}] * 2
            with self.assertRaises(ValueError):
                extract_section_feature_matrix(
                    h, spec, token_offsets=good_off, char_spans=dict_cs
                )
            for bad_mask in (
                np.ones((2, 5), dtype=np.int64),  # wrong shape
                np.full((2, 6), 2, dtype=np.int64),  # value > 1
                np.zeros((2, 6), dtype=np.int64),  # all-zero row
                np.ones((2, 6), dtype=np.float32),  # float mask
            ):
                with self.assertRaises(ValueError):
                    extract_section_feature_matrix(
                        h,
                        SectionFeatureSpec(global_poolings=("last",)),
                        attention_mask=bad_mask,
                    )

        with self.subTest("invalid_probabilities_scorer_and_voi_params"):
            spec_l = SectionFeatureSpec(global_poolings=("last",))
            scorer = LinearRegressorScorer(
                LinearRegressorManifest(
                    schema="glassbox.regressor/v1",
                    feature_dim=4,
                    target_name="usd",
                    target_transform="log",
                    alpha=1.0,
                    mean=(0.0, 0.0, 0.0, 0.0),
                    scale=(1.0, 1.0, 1.0, 1.0),
                    weights=(1.0, 0.0, 0.0, 0.0),
                    intercept=0.0,
                )
            )
            for bad_p in (
                np.array([np.nan, 0.5]),
                np.array([np.inf, 0.5]),
                np.array([-0.1, 0.5]),
                np.array([1.2, 0.5]),
                np.array([True, False]),
                np.array([0.5]),
            ):
                with self.assertRaises(ValueError):
                    score_section_cost_voi(h, spec_l, bad_p, scorer, cost_reference=1.0)
            bad_scorer: Any = "not_a_scorer"
            with self.assertRaises(ValueError):
                score_section_cost_voi(
                    h, spec_l, np.array([0.5, 0.5]), bad_scorer, cost_reference=1.0
                )
            with self.assertRaises(ValueError):
                score_section_cost_voi(
                    h, spec_l, np.array([0.5, 0.5]), scorer, cost_reference=0.0
                )
            with self.assertRaises(ValueError):
                score_section_cost_voi(
                    h,
                    spec_l,
                    np.array([0.5, 0.5]),
                    scorer,
                    cost_reference=1.0,
                    gamma=-1.0,
                )
