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

import numpy as np
from privacy_guard.analysis.glass_box.activation_input import (
    GlassBoxActivationInput,
    ModelRef,
    PromptRow,
)
from privacy_guard.analysis.glass_box.glass_box_node import (
    GlassBoxScoreNode,
    LinearProbeScorer,
)
from privacy_guard.analysis.glass_box.probes.jlens_readout_node import (
    JacobianLensTrajectoryNode,
    TRAJECTORY_SCHEMA,
)
from privacy_guard.analysis.glass_box.probes.solvability_probe import (
    auprc,
    auroc,
    evaluate_text_baseline_gate,
    evaluate_turn_prefix_lift,
    export_probe_manifest,
    fit_linear_probe,
    PassKTargets,
    pool_activations,
    PoolConfig,
    PROBE_EVAL_SCHEMA,
    SolvabilityProbeNode,
    stratified_folds,
)


def _make_input(
    activations: np.ndarray,
    layer_ids: list[int],
    *,
    num_layers: int = 4,
    task_prefix: str = "t",
) -> GlassBoxActivationInput:
    n, _, d = activations.shape
    model = ModelRef(model_id="m", revision="r", num_layers=num_layers, hidden_size=d)
    rows = [
        PromptRow(
            f"{task_prefix}{i}", "c0", "glassbox.prompt/v1.5", f"{i:064x}", 16 + i
        )
        for i in range(n)
    ]
    return GlassBoxActivationInput(
        model=model,
        source_kind="local_hf",
        layer_ids=layer_ids,
        rows=rows,
        activations=activations.astype(np.float32),
        receipt={"test": True},
    )


class JacobianLensTrajectoryNodeTest(unittest.TestCase):
    def test_prefitted_jlens_reduces_kl_and_handles_nontrivial_trajectories(
        self,
    ) -> None:
        rng = np.random.default_rng(7)
        n, d, vocab = 6, 8, 12
        q1, _ = np.linalg.qr(rng.normal(size=(d, d)))
        q2, _ = np.linalg.qr(rng.normal(size=(d, d)))
        h4 = rng.normal(size=(n, d)) * 2.0
        h1 = h4 @ q1
        h2 = h4 @ q2
        acts = np.stack([h1, h2, h4], axis=1)
        source = _make_input(acts, [1, 2, 4], num_layers=4)
        w_head = rng.normal(size=(vocab, d))

        def head_fn(h: np.ndarray) -> np.ndarray:
            return h @ w_head.T

        node = JacobianLensTrajectoryNode(
            source, jacobians={1: q1, 2: q2}, head_fn=head_fn, kl_threshold=1e-4
        )
        out = node.run_analysis()
        with self.subTest(
            "exact J_l transport achieves near-zero KL and positive gain"
        ):
            self.assertEqual(out.schema, TRAJECTORY_SCHEMA)
            self.assertEqual(out.monitored_layers, [1, 2])
            for layer_metrics in out.per_layer:
                self.assertLess(max(layer_metrics.jlens_kl_to_final), 1e-6)
                self.assertTrue(all(layer_metrics.jlens_top1_agrees_final))
                self.assertGreater(float(np.mean(layer_metrics.jlens_kl_gain)), 0.1)
            names, mat = out.to_feature_matrix()
            self.assertEqual(mat.shape, (n, len(names)))
            self.assertAlmostEqual(out.summary["mean_convergence_layer"], 1.0, places=6)
        with self.subTest(
            "noisy early layer yields positive JSD, finite slope, and non-convergence sentinel"
        ):
            noisy_acts = np.stack(
                [h1 + rng.normal(scale=1.5, size=(n, d)), h2, h4], axis=1
            )
            noisy_src = _make_input(noisy_acts, [1, 2, 4], num_layers=4)
            noisy_out = JacobianLensTrajectoryNode(
                noisy_src, jacobians={1: q1, 2: q2}, head_fn=head_fn, kl_threshold=1e-6
            ).run_analysis()
            self.assertGreater(noisy_out.summary["mean_early_late_jsd"], 0.01)
            self.assertGreater(noisy_out.summary["mean_jlens_kl_auc"], 0.01)
            self.assertTrue(
                all(
                    f["jlens_convergence_layer"] in {2.0, 5.0}
                    for f in noisy_out.prompt_features
                )
            )
            # Extreme logits (no 0 * -inf NaN).
            extreme_out = JacobianLensTrajectoryNode(
                noisy_src,
                jacobians={1: q1, 2: q2},
                head_fn=lambda h: (h @ w_head.T) * 500.0,
            ).run_analysis()
            _, emat = extreme_out.to_feature_matrix()
            self.assertTrue(np.isfinite(emat).all())
        with self.subTest(
            "invalid shapes, missing Jacobians, empty prompts, and bad head are refused"
        ):
            for bad_call in (
                lambda: JacobianLensTrajectoryNode(
                    source, {1: np.zeros((4, 4))}, head_fn
                ),
                lambda: JacobianLensTrajectoryNode(
                    source, {1: np.full((d, d), np.nan)}, head_fn
                ),
                lambda: JacobianLensTrajectoryNode(
                    source, {1: q1}, head_fn, final_layer_id=3
                ),
                lambda: JacobianLensTrajectoryNode(
                    source, {}, head_fn, monitored_layers=[4]
                ),
                lambda: JacobianLensTrajectoryNode(
                    source,
                    {1: q1, 2: q2},
                    head_fn,
                    final_layer_id=1,
                    monitored_layers=[1, 2],
                ),
                lambda: JacobianLensTrajectoryNode(
                    source, {1: q1}, lambda h: np.zeros((len(h), 0))
                ).run_analysis(),
            ):
                with self.assertRaises(ValueError):
                    bad_call()


class SolvabilityProbeNodeTest(unittest.TestCase):
    def test_pooling_kkt_convergence_and_manifest_round_trip(self) -> None:
        rng = np.random.default_rng(11)
        n, d = 30, 64
        y = np.asarray([0] * 15 + [1] * 15, dtype=np.int64)
        signal = np.zeros(d, dtype=np.float64)
        signal[0] = 3.0
        h2 = rng.normal(size=(n, d)) + np.outer(y * 2 - 1, signal)
        h4 = rng.normal(size=(n, d)) + np.outer(y * 2 - 1, signal * 0.5)
        source = _make_input(np.stack([h2, h4], axis=1), [2, 4], num_layers=4)

        with self.subTest("pooling modes and duplicate layer_ids refusal"):
            self.assertEqual(
                pool_activations(source, PoolConfig("single_layer", (2,))).shape, (n, d)
            )
            self.assertEqual(
                pool_activations(source, PoolConfig("band_mean", (2, 4))).shape, (n, d)
            )
            self.assertEqual(
                pool_activations(source, PoolConfig("band_max", (2, 4))).shape, (n, d)
            )
            self.assertEqual(
                pool_activations(source, PoolConfig("band_concat", (2, 4))).shape,
                (n, 2 * d),
            )
            with self.assertRaises(ValueError):
                pool_activations(source, PoolConfig("band_mean", (2, 2)))
        with self.subTest(
            "backtracking Newton converges to KKT optimum on imbalanced separable data"
        ):
            y_imb = np.asarray([1] * 10 + [0] * 190, dtype=np.int64)
            x_imb = np.column_stack(
                [y_imb.astype(np.float64), rng.normal(scale=0.1, size=200)]
            )
            probe = fit_linear_probe(x_imb, y_imb, l2_reg=1.0)
            probs = probe.predict_proba(x_imb)
            self.assertGreater(auroc(y_imb, probs), 0.999)
            z = (x_imb - probe.mean) / probe.scale
            grad_w = z.T @ (probs - y_imb) + 1.0 * probe.w
            grad_b = float(np.sum(probs - y_imb))
            self.assertLess(float(np.max(np.abs(grad_w))), 1e-5)
            self.assertLess(abs(grad_b), 1e-5)
        with self.subTest(
            "manifest export validates inputs and scores identically via LinearProbeScorer"
        ):
            x = source.layer(2)
            probe = fit_linear_probe(x, y, l2_reg=5.0, pca_components=8)
            probs = probe.predict_proba(x)
            manifest = export_probe_manifest(
                probe,
                probe_version="solv_l2_v1",
                layer_id=2,
                model={"id": "m", "revision": "r"},
                prompt_template="glassbox.prompt/v1.5",
                token_index=-1,
            )
            scorer = LinearProbeScorer.from_manifest(manifest)
            out = GlassBoxScoreNode(source, scorers=[scorer]).run_analysis()
            self.assertEqual(out.statuses["solv_l2_v1"], ["scored"] * n)
            np.testing.assert_allclose(out.scores["solv_l2_v1"], probs, rtol=1e-6)
            with self.assertRaises(ValueError):
                export_probe_manifest(
                    probe,
                    probe_version="bad",
                    layer_id=2,
                    model={"model_id": "m"},
                    prompt_template="glassbox.prompt/v1.5",
                )
            with self.assertRaises(ValueError):
                auroc(y, np.full(n, np.nan))
            with self.assertRaises(ValueError):
                stratified_folds(y, n_folds=1)

    def test_text_baseline_gate_stacker_leakage_and_turn_prefix_lift(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        n_pass = tuple([0] * 14 + [2] * 12 + [5] * 14)
        targets = PassKTargets(k=5, n_pass=n_pass)

        # Case A: D >> N pure-noise activations + informative text must NOT leak via stacker.
        texts_easy = [
            f"complex graph dynamic programming constraint proof {i:03d}"
            if c < 5
            else f"simple reverse string helper {i:03d}"
            for i, c in enumerate(n_pass)
        ]
        high_dim_noise = rng.normal(size=(n, 512))
        gate_text_wins = evaluate_text_baseline_gate(
            texts_easy,
            high_dim_noise,
            targets.binary_target("too_easy"),
            target_name="too_easy",
            n_folds=4,
            seed=0,
        )
        with self.subTest(
            "D>>N noise activations do not corrupt fused probe or beat text"
        ):
            self.assertGreater(gate_text_wins.text_baseline.auroc, 0.9)
            self.assertGreater(gate_text_wins.fused_probe.auroc, 0.85)
            self.assertEqual(gate_text_wins.recommendation, "ship_text_baseline")

        # Case B: zero text signal, weak Turn-0, strong Turn-1 prefix + pca_components alignment.
        d = 16
        generic_texts = ["solve algorithmic task item"] * n
        y_unsolv = targets.binary_target("unsolvable")
        dir_vec = np.zeros(d, dtype=np.float64)
        dir_vec[0] = 3.5
        turn0 = _make_input(rng.normal(size=(n, 2, d)), [2, 4], num_layers=4)
        turn1_arr = rng.normal(size=(n, 2, d))
        turn1_arr[:, 1, :] += np.outer(y_unsolv * 2 - 1, dir_vec)
        turn1 = _make_input(turn1_arr, [2, 4], num_layers=4)

        node = SolvabilityProbeNode(
            turn0,
            generic_texts,
            targets,
            pool_config=PoolConfig("single_layer", (4,), l2_reg=5.0, pca_components=4),
            target_names=("unsolvable", "solvable"),
            prefix_input=turn1,
            prefix_token_fraction=0.1,
            n_folds=4,
            seed=0,
        )
        out = node.run_analysis()
        with self.subTest(
            "Turn-1 prefix beats text, threads pca_components, and gates solvable properly"
        ):
            self.assertEqual(out.schema, PROBE_EVAL_SCHEMA)
            self.assertEqual(out.activation_source, "prefix")
            res = out.gate_results["unsolvable"]
            lift = out.turn_lift["unsolvable"]
            self.assertEqual(lift.gated_arm, res.recommendation)
            self.assertAlmostEqual(
                res.activation_probe.auroc, lift.turn_prefix_auroc, places=12
            )
            self.assertGreater(res.delta_auroc_activation_vs_text, 0.3)
            self.assertGreater(lift.delta_auroc_prefix_vs_turn0, 0.25)
            self.assertGreater(lift.estimated_rollout_token_savings, 0.15)
            # Constant uninformative predictor on 'solvable' (65% positive) must NOT claim savings.
            zero_lift = evaluate_turn_prefix_lift(
                generic_texts,
                np.zeros((n, 4)),
                np.zeros((n, 4)),
                targets.binary_target("solvable"),
                target_name="solvable",
                prefix_token_fraction=0.1,
                n_folds=4,
                seed=0,
            )
            self.assertEqual(zero_lift.estimated_rollout_token_savings, 0.0)
            # Misaligned prefix_input task_ids are refused.
            bad_prefix = _make_input(
                turn1_arr, [2, 4], num_layers=4, task_prefix="other"
            )
            with self.assertRaises(ValueError):
                SolvabilityProbeNode(
                    turn0, generic_texts, targets, prefix_input=bad_prefix
                )
            # Tie-grouped AUPRC is order-invariant.
            self.assertAlmostEqual(
                auprc(np.array([1, 0, 1, 0]), np.array([0.5, 0.5, 0.5, 0.5])),
                auprc(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])),
                places=12,
            )
            # Group-isolated CV keeps same-group items strictly on one side of each split.
            groups = [f"repo_{i // 4}" for i in range(n)]
            g_folds = stratified_folds(y_unsolv, n_folds=4, seed=0, groups=groups)
            for tr, va in g_folds:
                self.assertEqual(
                    {groups[i] for i in tr} & {groups[i] for i in va}, set()
                )
            # extra_metadata reaches the text baseline cleanly (fair comparison).
            meta_sig = y_unsolv.astype(np.float64)[:, None]
            meta_out = SolvabilityProbeNode(
                turn0,
                generic_texts,
                targets,
                pool_config=PoolConfig("single_layer", (4,), l2_reg=5.0),
                target_names=("unsolvable",),
                extra_metadata=meta_sig,
                groups=groups,
                n_folds=4,
                seed=0,
            ).run_analysis()
            self.assertGreater(
                meta_out.gate_results["unsolvable"].text_baseline.auroc, 0.99
            )
            self.assertEqual(
                meta_out.gate_results["unsolvable"].recommendation, "ship_text_baseline"
            )
