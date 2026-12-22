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

import os
import pickle
import tempfile
import unittest

import numpy as np
from privacy_guard.analysis.glass_box.gating.forward_signal_input import (
    ForwardSignalInput,
    SCHEMA_VERSION,
    SignalRow,
)
from privacy_guard.analysis.glass_box.gating.gating_policy_node import (
    apply_calibration,
    CalibrationStats,
    compute_auprc,
    compute_auroc,
    compute_calibration_metrics,
    DECISION_EARLY_REJECT,
    DECISION_ESCALATE,
    DECISION_FAST_ACCEPT,
    evaluate_gating_policy_cv,
    ForwardGatingPolicyNode,
    GatingPolicyConfig,
    pareto_frontier_indices,
)


def _sample_input(with_outcomes: bool = True) -> ForwardSignalInput:
    rows = [
        SignalRow(
            item_id=f"item_{i}",
            prompt_tokens=64 + 16 * i,
            latency_ms=40.0 + 5.0 * i,
            peak_vram_gib=55.5,
            outcome=(1 if i >= 4 else 0) if with_outcomes else None,
            rollout_cost=1.0,
            group="hard" if i < 4 else "easy",
        )
        for i in range(8)
    ]
    entropy = np.array([4.2, 3.9, 3.5, 3.2, 1.4, 1.1, 0.8, 0.5])
    margin = np.array([0.1, 0.2, 0.4, 0.6, 2.2, 2.8, 3.4, 4.1])
    probe = np.array([-1.5, -1.0, -0.4, -0.1, 0.9, 1.4, 2.0, 2.5])
    signals = np.column_stack([entropy, margin, probe])
    return ForwardSignalInput(
        model_id="meta-models/Muse-Glimmer-1.5-30B",
        model_revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
        sensor_names=("entropy", "margin", "probe"),
        rows=rows,
        signals=signals,
        receipt={"run": "unit_test"},
    )


class ForwardSignalInputTest(unittest.TestCase):
    def test_validation_subset_and_serialization(self) -> None:
        source = _sample_input()
        with self.subTest("column access and subsetting"):
            np.testing.assert_allclose(source.column("entropy")[0], 4.2)
            sub = source.subset([0, 5, 7])
            self.assertEqual(
                [r.item_id for r in sub.rows], ["item_0", "item_5", "item_7"]
            )
            self.assertEqual(sub.signals.shape, (3, 3))
            outcomes = sub.outcomes()
            assert outcomes is not None
            self.assertEqual(outcomes.tolist(), [0, 1, 1])

        with self.subTest("save and load round trip"):
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "signals.json")
                source.save(path)
                loaded = ForwardSignalInput.load(path)
            self.assertEqual(loaded.to_dict(), source.to_dict())

        with self.subTest("invalid inputs raise ValueError"):
            bad_cases = {
                "empty sensors": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=(),
                    rows=source.rows,
                    signals=np.zeros((8, 0)),
                ),
                "duplicate item id": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("a",),
                    rows=[SignalRow("dup", 10), SignalRow("dup", 12)],
                    signals=np.ones((2, 1)),
                ),
                "bad outcome": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("a",),
                    rows=[SignalRow("x", 10, outcome=2)],
                    signals=np.ones((1, 1)),
                ),
                "non-positive rollout cost": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("a",),
                    rows=[SignalRow("x", 10, rollout_cost=0.0)],
                    signals=np.ones((1, 1)),
                ),
                "nan signal": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("a",),
                    rows=[SignalRow("x", 10)],
                    signals=np.array([[np.nan]]),
                ),
                "non-serializable receipt": lambda: ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("a",),
                    rows=[SignalRow("x", 10)],
                    signals=np.ones((1, 1)),
                    receipt={"bad": object()},
                ),
                "empty subset": lambda: source.subset([]),
                "from_dict None model_id": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": None,
                        "model_revision": "r",
                        "sensor_names": ["a"],
                        "rows": [{"item_id": "x", "prompt_tokens": 1}],
                        "signals": [[1.0]],
                    }
                ),
                "from_dict bad row keys": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": "m",
                        "model_revision": "r",
                        "sensor_names": ["a"],
                        "rows": [{"unknown_key": 1}],
                        "signals": [[1.0]],
                    }
                ),
                "from_dict string prompt_tokens": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": "m",
                        "model_revision": "r",
                        "sensor_names": ["a"],
                        "rows": [{"item_id": "x", "prompt_tokens": "12"}],
                        "signals": [[1.0]],
                    }
                ),
                "from_dict string rollout_cost": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": "m",
                        "model_revision": "r",
                        "sensor_names": ["a"],
                        "rows": [
                            {"item_id": "x", "prompt_tokens": 12, "rollout_cost": "1.0"}
                        ],
                        "signals": [[1.0]],
                    }
                ),
                "from_dict unhashable sensor name": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": "m",
                        "model_revision": "r",
                        "sensor_names": [{"bad": 1}],
                        "rows": [{"item_id": "x", "prompt_tokens": 12}],
                        "signals": [[1.0]],
                    }
                ),
                "from_dict non-mapping receipt": lambda: ForwardSignalInput.from_dict(
                    {
                        "schema": SCHEMA_VERSION,
                        "model_id": "m",
                        "model_revision": "r",
                        "sensor_names": ["a"],
                        "rows": [{"item_id": "x", "prompt_tokens": 12}],
                        "signals": [[1.0]],
                        "receipt": ["not-a-dict"],
                    }
                ),
            }
            for name, fn in bad_cases.items():
                with self.subTest(name):
                    with self.assertRaises(ValueError):
                        fn()


class ForwardGatingPolicyNodeTest(unittest.TestCase):
    def test_metrics_calibration_and_pareto_helpers(self) -> None:
        with self.subTest("exact AUROC and AUPRC with ties and single-class"):
            labels = np.array([0, 0, 1, 1])
            self.assertAlmostEqual(
                compute_auroc(labels, np.array([0.1, 0.2, 0.8, 0.9])) or 0.0,
                1.0,
                places=9,
            )
            self.assertAlmostEqual(
                compute_auroc(labels, np.array([0.5, 0.5, 0.5, 0.5])) or 0.0,
                0.5,
                places=9,
            )
            self.assertAlmostEqual(
                compute_auprc(labels, np.array([0.1, 0.2, 0.8, 0.9])) or 0.0,
                1.0,
                places=9,
            )
            self.assertAlmostEqual(
                compute_auprc(labels, np.array([0.5, 0.5, 0.5, 0.5])) or 0.0,
                0.5,
                places=9,
            )
            self.assertIsNone(compute_auroc(np.array([1, 1]), np.array([0.2, 0.8])))
            self.assertIsNone(compute_auprc(np.array([0, 0]), np.array([0.2, 0.8])))

        with self.subTest("calibration metrics and boundaries"):
            labels = np.array([0, 0, 1, 1])
            probs = np.array([0.1, 0.1, 0.9, 0.9])
            brier, ece, nll = compute_calibration_metrics(labels, probs, n_bins=5)
            self.assertAlmostEqual(brier, 0.01, places=9)
            self.assertAlmostEqual(ece, 0.1, places=9)
            self.assertAlmostEqual(nll, -np.log(0.9), places=9)
            b0, e0, _ = compute_calibration_metrics(
                np.array([0, 1]), np.array([0.0, 1.0]), n_bins=2
            )
            self.assertAlmostEqual(b0, 0.0, places=9)
            self.assertAlmostEqual(e0, 0.0, places=9)

        with self.subTest("pareto frontier and validation errors"):
            objs = [
                (0.80, 100.0),
                (0.90, 80.0),
                (0.85, 50.0),
                (0.85, 90.0),
                (0.95, 120.0),
            ]
            self.assertEqual(
                pareto_frontier_indices(np.asarray(objs), maximize=(True, False)),
                [1, 2, 4],
            )
            with self.assertRaises(ValueError):
                pareto_frontier_indices([(0.9, float("nan"))], maximize=(True, False))
            with self.assertRaises(ValueError):
                compute_auroc(np.array([0, 1]), np.array([0.1, np.nan]))
            with self.assertRaises(ValueError):
                compute_auroc(np.array([0, 2]), np.array([0.1, 0.9]))
            with self.assertRaises(ValueError):
                compute_auprc(np.array([0, 1, 1]), np.array([0.1, 0.9]))
            with self.assertRaises(ValueError):
                compute_calibration_metrics(
                    np.array([0, 1]), np.array([0.2, 0.8]), n_bins=0
                )

        with self.subTest("apply_calibration guards mismatches and missing rank refs"):
            bad_stats = [
                CalibrationStats("rank", ("a",), (0.0,), (1.0,), reference_values=()),
                CalibrationStats("unknown", ("a",), (0.0,), (1.0,)),
                CalibrationStats("zscore", ("a",), (0.0,), (1.0,)),
            ]
            with self.assertRaises(ValueError):
                apply_calibration(np.ones((2, 1)), bad_stats[0])
            with self.assertRaises(ValueError):
                apply_calibration(np.ones((2, 1)), bad_stats[1])
            with self.assertRaises(ValueError):
                apply_calibration(np.ones((2, 3)), bad_stats[2])

    def test_gating_policy_routing_saturation_and_ties(self) -> None:
        source = _sample_input(with_outcomes=True)
        raw_weights = {"entropy": -1.0, "margin": 1.0, "probe": 1.0}
        cfg = GatingPolicyConfig(
            sensor_weights=raw_weights,
            normalization="zscore",
            temperature=1.0,
            bias=0.0,
            reject_threshold=0.5,
            accept_threshold=0.95,
            sensor_cost_units=0.02,
        )
        with self.subTest(
            "config isolates caller dict, hashes consistently, and pickles"
        ):
            raw_weights["entropy"] = 999.0
            self.assertEqual(cfg.sensor_weights["entropy"], -1.0)
            reordered = GatingPolicyConfig(
                sensor_weights={"probe": 1.0, "entropy": -1.0, "margin": 1.0},
                normalization="zscore",
                temperature=1.0,
                bias=0.0,
                reject_threshold=0.5,
                accept_threshold=0.95,
                sensor_cost_units=0.02,
            )
            self.assertEqual(cfg, reordered)
            self.assertEqual(hash(cfg), hash(reordered))
            self.assertEqual(pickle.loads(pickle.dumps(cfg)), cfg)

        out = ForwardGatingPolicyNode(source, cfg).run_analysis()
        with self.subTest("routing, escalate band, cost savings, and compute_outputs"):
            self.assertEqual(out.auroc, 1.0)
            self.assertEqual(out.auprc, 1.0)
            self.assertAlmostEqual(out.coverage, 0.5, places=6)
            self.assertAlmostEqual(out.accepted_precision or 0.0, 1.0, places=6)
            self.assertAlmostEqual(out.accepted_recall or 0.0, 1.0, places=6)
            self.assertAlmostEqual(out.baseline_cost_per_positive or 0.0, 2.0, places=6)
            self.assertAlmostEqual(out.gated_cost_per_positive or 0.0, 1.04, places=6)
            self.assertAlmostEqual(out.cost_reduction_ratio or 0.0, 0.48, places=6)
            self.assertEqual(out.decisions[:4], [DECISION_EARLY_REJECT] * 4)
            self.assertIn(DECISION_ESCALATE, out.decisions[4:])
            self.assertIn(DECISION_FAST_ACCEPT, out.decisions[4:])
            self.assertGreater(out.escalate_rate, 0.0)
            self.assertAlmostEqual(out.mean_latency_ms or 0.0, 57.5, places=6)
            self.assertAlmostEqual(
                out.throughput_items_per_sec or 0.0, 1000.0 / 57.5, places=6
            )
            as_dict = ForwardGatingPolicyNode(source, cfg).compute_outputs()
            self.assertEqual(as_dict["auroc"], 1.0)

        with self.subTest("unlabeled inputs match labeled routing and throughput"):
            unlabeled = _sample_input(with_outcomes=False)
            u_out = ForwardGatingPolicyNode(unlabeled, cfg).run_analysis()
            self.assertIsNone(u_out.auroc)
            self.assertIsNone(u_out.cost_reduction_ratio)
            self.assertEqual(u_out.decisions, out.decisions)
            self.assertAlmostEqual(
                u_out.throughput_items_per_sec or 0.0, 1000.0 / 57.5, places=6
            )

        with self.subTest("float64 sigmoid saturation preserves exact rank metrics"):
            rows = [
                SignalRow(f"s_{i}", 10, outcome=1 if i >= 5 else 0) for i in range(10)
            ]
            large_scores = np.arange(10.0, 110.0, 10.0).reshape(10, 1)
            sat_in = ForwardSignalInput(
                model_id="m",
                model_revision="r",
                sensor_names=("score",),
                rows=rows,
                signals=large_scores,
            )
            sat_cfg = GatingPolicyConfig(
                sensor_weights={"score": 1.0}, normalization="none", temperature=1.0
            )
            sat_out = ForwardGatingPolicyNode(sat_in, sat_cfg).run_analysis()
            self.assertEqual(sat_out.auroc, 1.0)
            self.assertEqual(sat_out.auprc, 1.0)
            self.assertEqual(sat_out.risk_coverage_curve[0].precision, 1.0)

        with self.subTest(
            "tied scores at risk-coverage cutoff are row-order invariant"
        ):
            rows_a = [
                SignalRow(f"a_{i}", 10, outcome=1 if i < 2 else 0) for i in range(4)
            ]
            rows_b = [
                SignalRow(f"b_{i}", 10, outcome=0 if i < 2 else 1) for i in range(4)
            ]
            tied = np.ones((4, 1))
            t_cfg = GatingPolicyConfig(
                sensor_weights={"s": 1.0},
                normalization="zscore",
                coverage_grid=(0.5, 1.0),
            )
            out_a = ForwardGatingPolicyNode(
                ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("s",),
                    rows=rows_a,
                    signals=tied,
                ),
                t_cfg,
            ).run_analysis()
            out_b = ForwardGatingPolicyNode(
                ForwardSignalInput(
                    model_id="m",
                    model_revision="r",
                    sensor_names=("s",),
                    rows=rows_b,
                    signals=tied,
                ),
                t_cfg,
            ).run_analysis()
            self.assertEqual(
                out_a.risk_coverage_curve[0].precision,
                out_b.risk_coverage_curve[0].precision,
            )
            self.assertEqual(out_a.risk_coverage_curve[0].actual_coverage, 1.0)

    def test_normalizations_cv_and_edge_cases(self) -> None:
        source = _sample_input(with_outcomes=True)
        for mode in ("none", "zscore", "rank", "minmax"):
            with self.subTest(f"normalization={mode}"):
                cfg = GatingPolicyConfig(
                    sensor_weights={"entropy": -1.0, "margin": 0.5, "probe": 0.5},
                    normalization=mode,
                    reject_threshold=0.4,
                    accept_threshold=0.7,
                )
                cv = evaluate_gating_policy_cv(source, cfg, n_folds=4, seed=7)
                self.assertIsNotNone(cv["oof_auroc"])
                self.assertGreater(cv["oof_auroc"] or 0.0, 0.9)
                self.assertIsNotNone(cv["oof_brier_score"])

        with self.subTest("binary gating and explicit out-of-sample calibration"):
            cal = source.subset([0, 1, 4, 5])
            ev = source.subset([2, 3, 6, 7])
            bin_cfg = GatingPolicyConfig(
                sensor_weights={"entropy": -1.0},
                normalization="zscore",
                reject_threshold=0.5,
                accept_threshold=0.5,
            )
            ev_out = ForwardGatingPolicyNode(
                ev, bin_cfg, calibration_input=cal
            ).run_analysis()
            self.assertEqual(ev_out.escalate_rate, 0.0)
            self.assertEqual(ev_out.auroc, 1.0)

        with self.subTest("invalid config and CV bounds rejected"):
            with self.assertRaises(ValueError):
                GatingPolicyConfig(
                    sensor_weights={"entropy": -1.0},
                    reject_threshold=0.8,
                    accept_threshold=0.4,
                ).validate()
            with self.assertRaises(ValueError):
                ForwardGatingPolicyNode(
                    source,
                    GatingPolicyConfig(sensor_weights={"missing_sensor": 1.0}),
                )
            with self.assertRaises(ValueError):
                evaluate_gating_policy_cv(
                    source,
                    GatingPolicyConfig(sensor_weights={"entropy": -1.0}),
                    n_folds=1,
                )
