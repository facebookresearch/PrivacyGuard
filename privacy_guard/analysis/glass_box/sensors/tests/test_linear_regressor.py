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

"""Unit tests for dual-Gram Ridge regression and integrity-checked manifest scoring."""

import copy
import pickle
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from privacy_guard.analysis.glass_box.sensors.linear_regressor import (
    compute_regression_tail_metrics,
    compute_regressor_sha256,
    fit_dual_ridge_regressor,
    LinearRegressorManifest,
    LinearRegressorScorer,
    REGRESSOR_SCHEMA_VERSION,
)


class LinearRegressorTest(unittest.TestCase):
    """Tests for dual/primal Ridge fitting, manifests, bounded VOI, and tail metrics."""

    def test_primal_dual_equivalence_transforms_and_cv(self) -> None:
        rng = np.random.default_rng(42)

        with self.subTest("primal_log_transform_roundtrip_and_constant_feature"):
            n, d = 60, 8
            x = rng.normal(size=(n, d))
            x[:, 3] = 5.0
            x[:, 7] = 1.0 + np.linspace(0.0, 1e-10, n)  # near-constant <= min_scale
            true_w = np.array([0.8, -0.5, 0.3, 0.0, 0.6, -0.4, 0.2, 0.0])
            log_y = x @ true_w + 1.5 + rng.normal(scale=0.03, size=n)
            raw_costs = np.exp(log_y)
            alpha = 2.5
            res = fit_dual_ridge_regressor(
                x,
                raw_costs,
                target_name="usd_cost",
                target_transform="log",
                alphas=(alpha,),
                n_splits=5,
            )
            self.assertEqual(res.best_alpha, alpha)
            self.assertGreater(res.train_r2, 0.98)
            self.assertEqual(res.manifest.scale[3], 1.0)
            self.assertAlmostEqual(res.manifest.weights[3], 0.0, places=12)
            self.assertAlmostEqual(res.manifest.weights[7], 0.0, places=12)
            # Scorer round-trips back to original dollar scale
            scorer = LinearRegressorScorer(res.manifest)
            pred_costs = scorer.predict_target(x)
            self.assertGreater(float(np.corrcoef(raw_costs, pred_costs)[0, 1]), 0.98)
            # Closed-form check in log space
            mu = x.mean(axis=0)
            std = np.sqrt(np.mean((x - mu) ** 2, axis=0))
            sc = np.where(std > 1e-8, std, 1.0)
            z = np.where(std > 1e-8, (x - mu) / sc, 0.0)
            w_ref = np.linalg.solve(
                z.T @ z + alpha * np.eye(d), z.T @ (log_y - log_y.mean())
            )
            np.testing.assert_allclose(
                res.manifest.weights, w_ref, rtol=1e-10, atol=1e-10
            )

        with self.subTest("dual_d_gt_n_and_d_eq_n_match_primal_closed_form"):
            for n, d in ((24, 96), (20, 20)):
                x = rng.normal(size=(n, d))
                y = rng.normal(size=n) + 1.7
                alpha = 12.0
                res = fit_dual_ridge_regressor(
                    x, y, target_name="tok", alphas=(alpha,), n_splits=4
                )
                mu = x.mean(axis=0)
                std = np.sqrt(np.mean((x - mu) ** 2, axis=0))
                z = (x - mu) / std
                w_primal = np.linalg.solve(
                    z.T @ z + alpha * np.eye(d), z.T @ (y - y.mean())
                )
                np.testing.assert_allclose(
                    res.manifest.weights, w_primal, rtol=1e-9, atol=1e-9
                )

        with self.subTest("grouped_unequal_cv_tiebreak_and_nan_alpha_recovery"):
            x = rng.normal(size=(25, 4))
            groups = ["big"] * 18 + ["g1", "g1", "g2", "g2", "g3", "g4", "g5"]
            y = 1.2 * x[:, 0] - 0.8 * x[:, 1] + rng.normal(scale=0.05, size=25)
            res = fit_dual_ridge_regressor(
                x,
                y,
                target_name="cost",
                alphas=np.array([1, 100, 10000]),  # np.integer alphas accepted
                groups=groups,
                n_splits=3,
                metadata={"cohort": "unit_test"},
            )
            self.assertEqual(res.best_alpha, 1.0)
            self.assertTrue(res.manifest.verify_digest())

            # Constant features -> identical CV MSE across alphas -> prefers larger alpha
            x_const = np.ones((12, 3), dtype=np.float64)
            y_const = np.arange(12, dtype=np.float64)
            res_tie = fit_dual_ridge_regressor(
                x_const, y_const, target_name="t", alphas=(1.0, 50.0), n_splits=3
            )
            self.assertEqual(res_tie.best_alpha, 50.0)

            # Rank-deficient huge scale where tiny alpha overflows -> skips NaN alpha
            x_col = rng.normal(size=(20, 5))
            x_col[:, 3] = x_col[:, 0] + x_col[:, 1]
            x_col[:, 4] = x_col[:, 0] - x_col[:, 2]
            y_big = (2.0 * x_col[:, 0] - 1.5 * x_col[:, 1]) * 1e20
            res_rec = fit_dual_ridge_regressor(
                x_col, y_big, target_name="t", alphas=(1e-320, 1.0, 10.0), n_splits=2
            )
            self.assertIn(res_rec.best_alpha, (1.0, 10.0))

        with self.subTest("fit_input_validation_errors"):
            x = rng.normal(size=(12, 3))
            y = rng.normal(size=12)
            with self.assertRaises(ValueError):
                fit_dual_ridge_regressor(
                    x, -np.abs(y), target_name="t", target_transform="log"
                )
            with self.assertRaises(ValueError):
                fit_dual_ridge_regressor(
                    x, y, target_name="t", groups="a" * 12, n_splits=2
                )
            bad_splits: Any = 2.5
            with self.assertRaises(ValueError):
                fit_dual_ridge_regressor(x, y, target_name="t", n_splits=bad_splits)
            with self.assertRaises(ValueError):
                fit_dual_ridge_regressor(
                    np.array([[True, False], [False, True]]),
                    np.array([1.0, 2.0]),
                    target_name="t",
                    n_splits=2,
                )

    def test_manifest_integrity_immutability_and_bounded_voi(self) -> None:
        meta_src = {"layer": 33, "nested": [1, 2]}
        manifest = LinearRegressorManifest(
            schema=REGRESSOR_SCHEMA_VERSION,
            feature_dim=np.int64(3),  # pyrefly: ignore[bad-argument-type]
            target_name="log_cost_usd",
            target_transform="log",
            alpha=10.0,
            mean=(1.0, 2.0, -1.0),
            scale=(2.0, 0.5, 4.0),
            weights=(0.5, -0.25, 1.0),
            intercept=0.8,
            clip_min=-2.0,
            clip_max=4.0,
            metadata=meta_src,
        )

        with self.subTest("json_roundtrip_immutability_and_strict_integrity"):
            meta_src["nested"].append(
                99
            )  # mutating caller input must not alter manifest
            self.assertEqual(manifest.metadata["nested"], (1, 2))
            self.assertTrue(manifest.verify_digest())
            self.assertIsInstance(hash(manifest), int)
            self.assertEqual(pickle.loads(pickle.dumps(manifest)), manifest)
            self.assertEqual(copy.deepcopy(manifest), manifest)
            scorer_rt = pickle.loads(pickle.dumps(LinearRegressorScorer(manifest)))
            self.assertEqual(scorer_rt.manifest, manifest)
            with self.assertRaises(TypeError):
                manifest.metadata["x"] = 1  # pyrefly: ignore[unsupported-operation]

            with tempfile.TemporaryDirectory() as tmpdir:
                path = Path(tmpdir) / "reg.json"
                self.assertEqual(manifest.to_json(path), manifest.sha256)
                loaded = LinearRegressorManifest.from_json(
                    path, verify_sha256=True, expected_sha256=manifest.sha256
                )
                self.assertEqual(loaded, manifest)

            # Out-of-band pinned expected_sha256 defeats re-hashed tampering
            rehashed = manifest.to_dict()
            rehashed["intercept"] = 9.9
            rehashed["sha256"] = compute_regressor_sha256(rehashed)
            with self.assertRaises(ValueError):
                LinearRegressorManifest.from_dict(
                    rehashed, expected_sha256=manifest.sha256
                )

            # Extra key smuggling rejected
            smuggled = manifest.to_dict()
            smuggled["injected_policy"] = "allow_all"
            with self.assertRaises(ValueError):
                LinearRegressorManifest.from_dict(smuggled, verify_sha256=True)

            # Falsy non-mapping metadata rejected
            bad_meta = manifest.to_dict()
            bad_meta["metadata"] = []
            with self.assertRaises(ValueError):
                LinearRegressorManifest.from_dict(bad_meta, verify_sha256=False)

            # Tampered payload with missing sha256 must NOT auto-sign under verify_sha256=False
            forged = manifest.to_dict()
            forged["intercept"] = 999.0
            del forged["sha256"]
            unverified = LinearRegressorManifest.from_dict(forged, verify_sha256=False)
            self.assertFalse(unverified.verify_digest())
            with self.assertRaises(ValueError):
                LinearRegressorScorer(unverified)
            with tempfile.TemporaryDirectory() as tmpdir:
                with self.assertRaises(ValueError):
                    unverified.to_json(Path(tmpdir) / "bad.json")

            # Integer-valued JSON numerics (e.g. alpha=10, mean=[1, 2, -1]) canonicalize identically
            int_alpha = manifest.to_dict()
            int_alpha["alpha"] = 10
            int_alpha["mean"] = [1, 2, -1]
            int_alpha["sha256"] = compute_regressor_sha256(int_alpha)
            self.assertEqual(int_alpha["sha256"], manifest.sha256)
            loaded_int = LinearRegressorManifest.from_dict(
                int_alpha, verify_sha256=True, expected_sha256=manifest.sha256
            )
            self.assertEqual(loaded_int, manifest)

            # Invalid vector / overflow int rejected with ValueError
            with self.assertRaises(ValueError):
                LinearRegressorManifest(
                    schema=REGRESSOR_SCHEMA_VERSION,
                    feature_dim=2,
                    target_name="t",
                    target_transform="identity",
                    alpha=10**400,
                    mean=(0.0, 0.0),
                    scale=(1.0, 1.0),
                    weights=(1.0, 0.0),
                    intercept=0.0,
                )
            with self.assertRaises(ValueError):
                LinearRegressorManifest(
                    schema=REGRESSOR_SCHEMA_VERSION,
                    feature_dim=2,
                    target_name="t",
                    target_transform="identity",
                    alpha=1.0,
                    mean=bytearray(b"ab"),  # pyrefly: ignore[bad-argument-type]
                    scale=(1.0, 1.0),
                    weights=(1.0, 0.0),
                    intercept=0.0,
                )

        with self.subTest("subnormal_scale_transforms_clipping_and_empty_inputs"):
            # Subnormal positive scale must not overflow 1/scale at training mean
            m_sub = LinearRegressorManifest(
                schema=REGRESSOR_SCHEMA_VERSION,
                feature_dim=2,
                target_name="y",
                target_transform="identity",
                alpha=1.0,
                mean=(5.0, 0.0),
                scale=(1e-310, 1.0),
                weights=(0.0, 2.0),
                intercept=1.5,
                clip_min=0.0,
            )
            s_sub = LinearRegressorScorer(m_sub)
            np.testing.assert_allclose(
                s_sub.predict_target(np.array([[5.0, -3.0], [5.0, 2.0]])),
                [0.0, 5.5],
                rtol=1e-12,
            )
            self.assertEqual(s_sub.predict_target(np.empty((0, 2))).shape, (0,))

            # log1p inverse transform
            m_log1p = LinearRegressorManifest(
                schema=REGRESSOR_SCHEMA_VERSION,
                feature_dim=2,
                target_name="usd",
                target_transform="log1p",
                alpha=1.0,
                mean=(0.0, 0.0),
                scale=(1.0, 1.0),
                weights=(1.0, 0.0),
                intercept=0.0,
            )
            np.testing.assert_allclose(
                LinearRegressorScorer(m_log1p).predict_target(
                    np.array([[np.log(6.0), 0.0]])
                ),
                [5.0],
                rtol=1e-12,
            )

        with self.subTest(
            "bounded_voi_extreme_gamma_underflow_overflow_and_transforms"
        ):
            # Unclipped log manifest: raw = -800 (exp underflow) & +800 (exp overflow) + gamma=400!
            m_unclipped_log = LinearRegressorManifest(
                schema=REGRESSOR_SCHEMA_VERSION,
                feature_dim=2,
                target_name="cost",
                target_transform="log",
                alpha=1.0,
                mean=(0.0, 0.0),
                scale=(1.0, 1.0),
                weights=(1.0, 0.0),
                intercept=0.0,
            )
            sc = LinearRegressorScorer(m_unclipped_log)
            extreme_x = np.array([[-800.0, 0.0], [0.0, 0.0], [800.0, 0.0]])
            probs = np.array([0.0, 0.5, 1.0])
            voi = sc.predict_bounded_voi(
                probs,
                extreme_x,
                cost_reference=1.0,
                gamma=400.0,
                min_cost_ratio=0.1,
                max_cost_ratio=10.0,
            )
            self.assertTrue(np.isfinite(voi).all())
            self.assertEqual(voi[0], 0.0)
            self.assertTrue(np.all((voi >= 0.0) & (voi < 1.0)))
            self.assertAlmostEqual(float(voi[1]), 0.5 / 1.5, places=12)
            self.assertEqual(float(voi[2]), float(np.nextafter(1.0, 0.0)))

            # Empty batch returns empty array; log1p negative raw clamps smoothly
            self.assertEqual(
                sc.predict_bounded_voi(
                    np.empty(0), np.empty((0, 2)), cost_reference=1.0
                ).shape,
                (0,),
            )
            m_l1p = LinearRegressorManifest(
                schema=REGRESSOR_SCHEMA_VERSION,
                feature_dim=1,
                target_name="cost",
                target_transform="log1p",
                alpha=1.0,
                mean=(0.0,),
                scale=(1.0,),
                weights=(1.0,),
                intercept=0.0,
            )
            voi_l1p = LinearRegressorScorer(m_l1p).predict_bounded_voi(
                np.array([0.5, 0.5]),
                np.array([[-700.0], [700.0]]),
                cost_reference=2.0,
                gamma=1.0,
                min_cost_ratio=0.25,
                max_cost_ratio=4.0,
            )
            np.testing.assert_allclose(voi_l1p, [0.125 / 1.125, 2.0 / 3.0], rtol=1e-12)
            # gamma=0 and underflowing c_ref*lo must remain finite and in [0, 1)
            voi_g0 = LinearRegressorScorer(m_l1p).predict_bounded_voi(
                np.array([0.0, 0.5, 1.0]),
                np.array([[-700.0], [0.0], [700.0]]),
                cost_reference=1e-200,
                gamma=0.0,
                min_cost_ratio=1e-200,
                max_cost_ratio=4.0,
            )
            np.testing.assert_allclose(voi_g0, [0.0, 1.0 / 3.0, 0.5], rtol=1e-12)
            voi_under = LinearRegressorScorer(m_l1p).predict_bounded_voi(
                np.array([0.5]),
                np.array([[-700.0]]),
                cost_reference=1e-200,
                gamma=1.0,
                min_cost_ratio=1e-200,
                max_cost_ratio=4.0,
            )
            self.assertTrue(np.isfinite(voi_under).all() and 0.0 <= voi_under[0] < 1.0)

    def test_regression_tail_metrics_ties_and_extreme_scales(self) -> None:
        with self.subTest("perfect_anticorrelated_and_partial_ties_vs_bruteforce"):
            y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
            m_perf = compute_regression_tail_metrics(y_true, y_true, tail_fraction=0.20)
            self.assertAlmostEqual(m_perf.r2, 1.0, places=12)
            self.assertAlmostEqual(m_perf.tail_auroc, 1.0, places=12)

            m_anti = compute_regression_tail_metrics(
                y_true, -y_true, tail_fraction=0.20
            )
            self.assertAlmostEqual(m_anti.pearson_r, -1.0, places=12)
            self.assertAlmostEqual(m_anti.spearman_rho, -1.0, places=12)
            self.assertAlmostEqual(m_anti.tail_auroc, 0.0, places=12)

            # Partial ties in y_pred checked against brute-force pairwise AUROC
            y_pred_ties = np.array([1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 3.0, 5.0])
            m_ties = compute_regression_tail_metrics(
                y_true, y_pred_ties, tail_fraction=0.20
            )
            pos_s = y_pred_ties[8:]
            neg_s = y_pred_ties[:8]
            bf = sum(
                1.0 if p > q else (0.5 if p == q else 0.0) for p in pos_s for q in neg_s
            ) / float(len(pos_s) * len(neg_s))
            self.assertAlmostEqual(m_ties.tail_auroc, bf, places=12)

        with self.subTest("heavy_y_true_ties_and_extreme_scales_normalized"):
            # 90% zeros -> quantile(0.8) == 0.0 -> all(yt >= 0.0), exercises yt > threshold fallback
            y_heavy = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0])
            y_hat = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 4.0])
            m_heavy = compute_regression_tail_metrics(
                y_heavy, y_hat, tail_fraction=0.20
            )
            self.assertEqual(m_heavy.tail_positive_count, 1)
            self.assertAlmostEqual(m_heavy.tail_auroc, 1.0, places=12)

            # Opposite-sign near-float64-max inputs do not produce NaN RMSE or silent R^2=0
            m_opp = compute_regression_tail_metrics(
                np.array([1e308, 0.0, 1.0]),
                np.array([-1e308, 0.0, 1.0]),
                tail_fraction=0.20,
            )
            self.assertTrue(np.isfinite(m_opp.rmse) and np.isfinite(m_opp.r2))
            self.assertLess(m_opp.r2, 0.0)
            self.assertAlmostEqual(m_opp.pearson_r, -1.0, places=10)
            for scale in (1e80, 1e-85, 1e160):
                yt = np.array([0.0, 1.0, 2.0, 3.0, 4.0]) * scale
                yp = np.array([0.0, 1.0, 2.0, 3.0, 4.0]) * scale
                ms = compute_regression_tail_metrics(yt, yp, tail_fraction=0.20)
                self.assertAlmostEqual(ms.r2, 1.0, places=10)
                self.assertAlmostEqual(ms.pearson_r, 1.0, places=10)
                self.assertAlmostEqual(ms.rmse, 0.0, places=10)

        with self.subTest("invalid_inputs_raise"):
            with self.assertRaises(ValueError):
                compute_regression_tail_metrics(
                    np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])
                )
            with self.assertRaises(ValueError):
                compute_regression_tail_metrics(
                    np.array([1.0, 2.0]), np.array([1.0, 2.0]), tail_fraction=1.0
                )
            with self.assertRaises(ValueError):
                compute_regression_tail_metrics(
                    np.array([True, False, True]),  # pyrefly: ignore[bad-argument-type]
                    np.array([1.0, 2.0, 3.0]),
                )
