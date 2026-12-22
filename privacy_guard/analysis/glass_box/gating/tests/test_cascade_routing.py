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

import pickle
import unittest
from types import MappingProxyType
from typing import Any

import numpy as np
from privacy_guard.analysis.glass_box.gating.cascade_routing import (
    CascadeRoutingConfig,
    CascadeRoutingNode,
    paired_bootstrap_lift,
    ROUTE_EARLY_REJECT,
    ROUTE_FULL_ROLLOUT,
    ROUTE_SKIP_TRIVIAL,
    VERDICT_INCONCLUSIVE,
    VERDICT_LIFT_CONFIRMED,
    VERDICT_SHIP_BASELINE,
)
from privacy_guard.analysis.glass_box.gating.forward_signal_input import (
    ForwardSignalInput,
    SignalRow,
)


def _three_band_input() -> tuple[ForwardSignalInput, np.ndarray, np.ndarray]:
    # 9 items: 3 unsolvable (0/k), 3 sweet-spot (1..k-1/k), 3 too-easy (k/k)
    rows = [
        SignalRow(item_id=f"t_{i}", prompt_tokens=64, rollout_cost=100.0)
        for i in range(9)
    ]
    scores = np.array([-3.0, -2.5, -2.0, -0.2, 0.0, 0.2, 2.0, 2.5, 3.0]).reshape(9, 1)
    unsolvable = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int64)
    too_easy = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    src = ForwardSignalInput(
        model_id="example-org/example-model",
        model_revision="rev-0001",
        sensor_names=("turn1_probe",),
        rows=rows,
        signals=scores,
    )
    return src, unsolvable, too_easy


class CascadeRoutingTest(unittest.TestCase):
    def test_paired_bootstrap_lift_verdicts(self) -> None:
        rng = np.random.default_rng(123)
        n = 60
        labels = np.array([0] * 30 + [1] * 30)
        weak_base = rng.normal(0.0, 1.0, size=n) + 0.1 * labels
        strong_cand = rng.normal(0.0, 0.4, size=n) + 2.5 * labels

        with self.subTest("clear positive lift confirms lift_confirmed"):
            rep = paired_bootstrap_lift(
                labels, strong_cand, weak_base, n_bootstrap=400, seed=7
            )
            self.assertEqual(rep.verdict, VERDICT_LIFT_CONFIRMED)
            assert rep.ci_low is not None and rep.delta_auroc is not None
            assert rep.prob_candidate_better is not None
            self.assertGreater(rep.ci_low, 0.0)
            self.assertGreater(rep.delta_auroc, 0.2)
            self.assertGreater(rep.prob_candidate_better, 0.95)

        with self.subTest("candidate worse than baseline returns ship_baseline"):
            rep = paired_bootstrap_lift(
                labels, weak_base, strong_cand, n_bootstrap=200, seed=7
            )
            self.assertEqual(rep.verdict, VERDICT_SHIP_BASELINE)
            assert rep.delta_auroc is not None and rep.ci_high is not None
            self.assertLess(rep.delta_auroc, 0.0)
            self.assertLess(rep.ci_high, 0.0)

        with self.subTest(
            "identical scores return ship_baseline; overlapping CI inconclusive"
        ):
            tied = paired_bootstrap_lift(
                labels, strong_cand, strong_cand, n_bootstrap=100, seed=7
            )
            self.assertEqual(tied.verdict, VERDICT_SHIP_BASELINE)
            self.assertEqual(tied.delta_auroc, 0.0)
            noisy = paired_bootstrap_lift(
                labels,
                weak_base + rng.normal(0.0, 0.05, size=n),
                weak_base,
                n_bootstrap=200,
                seed=7,
            )
            self.assertEqual(noisy.verdict, VERDICT_INCONCLUSIVE)

        with self.subTest(
            "insufficient valid resamples or single-class return inconclusive"
        ):
            # 1 positive out of 20 items: some resamples drop the positive -> valid < 20.
            imbalanced = np.array([1] + [0] * 19, dtype=np.int64)
            small = paired_bootstrap_lift(
                imbalanced,
                np.linspace(1.0, 0.0, 20),
                np.linspace(0.0, 1.0, 20),
                n_bootstrap=20,
                min_valid_resamples=20,
                seed=7,
            )
            self.assertEqual(small.verdict, VERDICT_INCONCLUSIVE)
            single = paired_bootstrap_lift(
                np.ones(10, dtype=np.int64),
                np.linspace(0.0, 1.0, 10),
                np.linspace(1.0, 0.0, 10),
                n_bootstrap=50,
            )
            self.assertEqual(single.verdict, VERDICT_INCONCLUSIVE)
            self.assertIsNone(single.delta_auroc)

        with self.subTest("invalid bootstrap parameters or labels rejected"):
            with self.assertRaises(ValueError):
                paired_bootstrap_lift(labels, strong_cand, weak_base, n_bootstrap=0)
            with self.assertRaises(ValueError):
                paired_bootstrap_lift(
                    labels,
                    strong_cand,
                    weak_base,
                    n_bootstrap=5,
                    min_valid_resamples=20,
                )
            with self.assertRaises(ValueError):
                paired_bootstrap_lift(labels, strong_cand, weak_base, confidence=1.0)
            with self.assertRaises(ValueError):
                paired_bootstrap_lift(
                    np.array([-1, 1, -1, 1]),
                    np.array([0.1, 0.9, 0.2, 0.8]),
                    np.array([0.5, 0.5, 0.5, 0.5]),
                )

    def test_two_sided_cascade_routing_and_token_savings(self) -> None:
        src, unsolvable, too_easy = _three_band_input()
        weights = {"turn1_probe": 1.0}
        cfg = CascadeRoutingConfig(
            sensor_weights=weights,
            normalization="none",
            temperature=1.0,
            unsolvable_threshold=0.25,
            too_easy_threshold=0.75,
            prefix_cost_fraction=0.10,
            screening_cost_units=5.0,
        )
        with self.subTest(
            "config is truly immutable, hashes consistently, and pickles"
        ):
            weights["turn1_probe"] = -99.0
            self.assertEqual(cfg.sensor_weights["turn1_probe"], 1.0)
            self.assertIsInstance(cfg.sensor_weights, MappingProxyType)
            mutable_view: Any = cfg.sensor_weights
            with self.assertRaises(TypeError):
                mutable_view["turn1_probe"] = 2.0
            other = CascadeRoutingConfig(
                sensor_weights={"turn1_probe": 1.0},
                normalization="none",
                temperature=1.0,
                unsolvable_threshold=0.25,
                too_easy_threshold=0.75,
                prefix_cost_fraction=0.10,
                screening_cost_units=5.0,
            )
            self.assertEqual(hash(cfg), hash(other))
            self.assertEqual(pickle.loads(pickle.dumps(cfg)), cfg)

        out = CascadeRoutingNode(
            src,
            cfg,
            unsolvable_flags=unsolvable,
            too_easy_flags=too_easy,
        ).run_analysis()
        with self.subTest(
            "perfect 3-band separation accounts for prefix + screening cost"
        ):
            self.assertEqual(
                out.routes,
                [ROUTE_EARLY_REJECT] * 3
                + [ROUTE_FULL_ROLLOUT] * 3
                + [ROUTE_SKIP_TRIVIAL] * 3,
            )
            self.assertAlmostEqual(out.full_rollout_coverage, 1.0 / 3.0, places=6)
            self.assertAlmostEqual(out.auroc_solvable or 0.0, 1.0, places=6)
            self.assertAlmostEqual(out.auroc_too_easy or 0.0, 1.0, places=6)
            self.assertAlmostEqual(out.sweet_spot_recall or 0.0, 1.0, places=6)
            self.assertAlmostEqual(
                out.unsolvable_early_reject_rate or 0.0, 1.0, places=6
            )
            self.assertAlmostEqual(out.too_easy_skip_rate or 0.0, 1.0, places=6)
            # Baseline=900; gated=3*100 + 6*10 + 9*5 = 405 -> 55% savings.
            self.assertAlmostEqual(out.total_rollout_cost_baseline, 900.0, places=6)
            self.assertAlmostEqual(out.total_rollout_cost_gated, 405.0, places=6)
            self.assertAlmostEqual(out.rollout_cost_savings_ratio, 0.55, places=6)
            self.assertAlmostEqual(
                out.net_cost_per_sweet_spot_savings_ratio or 0.0, 0.55, places=6
            )

        with self.subTest(
            "out-of-sample calibration and empty sweet-spot band handled"
        ):
            z_cfg = CascadeRoutingConfig(
                sensor_weights={"turn1_probe": 1.0},
                normalization="zscore",
                unsolvable_threshold=0.25,
                too_easy_threshold=0.75,
            )
            cal_out = CascadeRoutingNode(
                src.subset([0, 4, 8]),
                z_cfg,
                calibration_input=src.subset([1, 2, 3, 5, 6, 7]),
                unsolvable_flags=np.array([1, 0, 0]),
                too_easy_flags=np.array([0, 1, 1]),
            ).run_analysis()
            self.assertIsNone(cal_out.sweet_spot_recall)
            self.assertIsNone(cal_out.net_cost_per_sweet_spot_savings_ratio)

        with self.subTest(
            "invalid thresholds, prefix/screening cost, and flag shapes rejected"
        ):
            with self.assertRaises(ValueError):
                CascadeRoutingConfig(
                    sensor_weights={"turn1_probe": 1.0},
                    unsolvable_threshold=0.8,
                    too_easy_threshold=0.2,
                ).validate()
            with self.assertRaises(ValueError):
                CascadeRoutingConfig(
                    sensor_weights={"turn1_probe": 1.0},
                    prefix_cost_fraction=1.5,
                ).validate()
            with self.assertRaises(ValueError):
                CascadeRoutingConfig(
                    sensor_weights={"turn1_probe": 1.0},
                    screening_cost_units=-1.0,
                ).validate()
            with self.assertRaises(ValueError):
                CascadeRoutingNode(src, cfg, unsolvable_flags=np.array(1))
            with self.assertRaises(ValueError):
                CascadeRoutingNode(
                    src, cfg, unsolvable_flags=np.zeros((9, 1), dtype=np.int64)
                )
            with self.assertRaises(ValueError):
                CascadeRoutingNode(
                    src,
                    cfg,
                    unsolvable_flags=[1] * 9,
                    too_easy_flags=[1] + [0] * 8,
                )
