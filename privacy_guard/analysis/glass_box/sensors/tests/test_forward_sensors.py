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

import math
import os
import tempfile
import unittest
from typing import Any, cast

import numpy as np
import torch
from privacy_guard.analysis.glass_box.activation_input import ModelRef
from privacy_guard.analysis.glass_box.sensors.confidence_sensors import (
    compute_logit_confidence,
    compute_logit_lens_trajectory,
    compute_prefix_shift,
    compute_residual_geometry,
)
from privacy_guard.analysis.glass_box.sensors.sensor_input import (
    ForwardSensorInput,
    SensorRow,
)
from privacy_guard.analysis.glass_box.sensors.sensor_node import (
    ForwardSensorAnalysisNode,
)
from privacy_guard.analysis.glass_box.sensors.text_baseline import (
    binary_auprc,
    binary_auroc,
    run_text_baseline_gate,
    stratified_folds,
)

MODEL = ModelRef(model_id="open-model", revision="rev1", num_layers=12, hidden_size=16)


class ConfidenceSensorsTest(unittest.TestCase):
    def test_logit_confidence_and_validation(self) -> None:
        uniform = torch.zeros(1, 16)
        peaked = torch.tensor([[10.0, 2.0] + [0.0] * 14])
        batch = torch.cat([uniform, peaked], dim=0)
        res = compute_logit_confidence(batch, top_k=3)
        with self.subTest("uniform logits achieve maximum entropy"):
            self.assertAlmostEqual(res.entropy_nats[0], math.log(16.0), places=5)
            self.assertAlmostEqual(res.normalized_entropy[0], 1.0, places=5)
            self.assertAlmostEqual(res.logit_margin[0], 0.0, places=5)
            self.assertAlmostEqual(res.top1_prob[0], 1.0 / 16.0, places=5)
        with self.subTest("peaked logits have low entropy and exact margin"):
            self.assertLess(res.entropy_nats[1], 0.05)
            self.assertAlmostEqual(res.logit_margin[1], 8.0, places=5)
            self.assertGreater(res.top1_prob[1], 0.99)
            self.assertEqual(res.top_token_ids[1][0], 0)
            self.assertEqual(len(res.top_token_ids[1]), 3)
        with self.subTest("extreme finite logits avoid 0*(-inf) NaNs"):
            extreme = torch.tensor([[2e38, -2e38, 0.0]])
            out = compute_logit_confidence(extreme, top_k=2)
            self.assertTrue(math.isfinite(out.entropy_nats[0]))
            self.assertAlmostEqual(out.entropy_nats[0], 0.0, places=5)
            self.assertGreaterEqual(out.renyi2_entropy[0], 0.0)
        with self.subTest("invalid shapes and non-finite inputs raise"):
            for bad in (
                torch.zeros(16),
                torch.zeros(1, 1),
                torch.tensor([[float("nan"), 0.0]]),
            ):
                with self.assertRaises(ValueError):
                    compute_logit_confidence(bad)

    def test_logit_lens_trajectory_and_residual_geometry(self) -> None:
        final = torch.tensor([[8.0, 1.0, 0.0, 0.0], [0.0, 6.0, 1.0, 0.0]])
        layer_logits = {
            0: torch.tensor([[0.0, 0.0, 5.0, 0.0], [0.0, 6.0, 1.0, 0.0]]),
            4: torch.tensor([[7.0, 1.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]]),
            8: torch.tensor([[8.0, 1.0, 0.0, 0.0], [0.0, 6.0, 1.0, 0.0]]),
        }
        traj = compute_logit_lens_trajectory(layer_logits, final, max_layer_id=8)
        with self.subTest("stabilization layer finds earliest persistent lock-in"):
            self.assertEqual(traj.stabilization_layer, [4, 8])
            self.assertAlmostEqual(traj.stabilization_depth_frac[0], 0.5, places=5)
            self.assertAlmostEqual(traj.stabilization_depth_frac[1], 1.0, places=5)
            self.assertAlmostEqual(traj.per_layer_kl_to_final[0][-1], 0.0, places=5)
            self.assertGreater(traj.mean_kl_to_final[0], 0.0)
            self.assertGreater(traj.auc_kl_trajectory[0], 0.0)
        with self.subTest(
            "intermediate-only layers keep all KL terms and flag unstabilized"
        ):
            inter = {
                4: torch.tensor([[8.0, 1.0, 0.0, 0.0]]),
                8: torch.tensor([[0.0, 0.0, 8.0, 0.0]]),
            }
            inter_traj = compute_logit_lens_trajectory(
                inter, final[:1], max_layer_id=12
            )
            self.assertEqual(inter_traj.stabilization_layer, [None])
            self.assertAlmostEqual(
                inter_traj.stabilization_depth_frac[0], 1.0, places=5
            )
            self.assertGreater(inter_traj.mean_kl_to_final[0], 1.0)
        with self.subTest(
            "residual geometry measures norms, cosine, 2-layer drift, and rejects D=0"
        ):
            h0 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
            h4 = torch.tensor([[1.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
            h8 = torch.tensor([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
            geom = compute_residual_geometry({0: h0, 4: h4, 8: h8})
            self.assertAlmostEqual(geom.total_drift[0], 1.0, places=5)
            self.assertAlmostEqual(geom.total_drift[1], 0.0, places=5)
            self.assertAlmostEqual(geom.mean_adjacent_rel_step[1], 0.0, places=5)
            self.assertAlmostEqual(geom.per_layer_norm[1][0], 2.0, places=5)
            geom2 = compute_residual_geometry({0: h0[:1], 8: h8[:1]})
            self.assertAlmostEqual(geom2.mid_to_late_cosine[0], 0.0, places=5)
            with self.assertRaises(ValueError):
                compute_residual_geometry({0: torch.zeros(2, 0)})
        with self.subTest("prefix shift tracks turn-0 to turn-k deltas"):
            shift = compute_prefix_shift(
                {"entropy_nats": 2.0, "logit_margin": 3.0},
                {"entropy_nats": 4.0, "logit_margin": 1.0},
            )
            self.assertAlmostEqual(shift["delta_entropy_nats"], 2.0, places=6)
            self.assertAlmostEqual(shift["delta_logit_margin"], -2.0, places=6)
            self.assertAlmostEqual(
                shift["entropy_ratio_prefix_over_prefill"], 2.0, places=6
            )


class ForwardSensorNodeAndGateTest(unittest.TestCase):
    def test_sensor_input_round_trip_and_validation(self) -> None:
        rows = [
            SensorRow(
                example_id="ex0",
                turn_index=0,
                prompt_tokens=16,
                readout_position=-1,
                sensors={"entropy_nats": 1.5, "logit_margin": 2.5},
                latency_ms=12.0,
                prompt_text="Compute 2 + 2",
                metadata_features={"difficulty_hint": 0.1},
                top_token_ids=(1, 2),
                top_token_probs=(0.8, 0.1),
            ),
            SensorRow(
                example_id="ex0",
                turn_index=1,
                prompt_tokens=32,
                readout_position=-1,
                sensors={"entropy_nats": 0.8, "logit_margin": 4.0},
                latency_ms=15.0,
                prompt_text="Compute 2 + 2 -> 4",
                metadata_features={"difficulty_hint": 0.1},
                top_token_ids=(1, 2),
                top_token_probs=(0.95, 0.02),
            ),
        ]
        source = ForwardSensorInput(
            model=MODEL, layer_ids=[0, 6, 11], rows=rows, receipt={"note": "ok"}
        )
        with self.subTest(
            "save omits raw prompt_text by default and preserves matrices"
        ):
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "sensors.json")
                source.save(path)
                loaded = ForwardSensorInput.load(path)
            self.assertEqual(loaded.rows[0].prompt_text, "")
            self.assertEqual(loaded.to_dict(), source.to_dict())
            mat, names = loaded.feature_matrix()
            self.assertEqual(names, ["entropy_nats", "logit_margin"])
            self.assertEqual(mat.shape, (2, 2))
        with self.subTest(
            "invalid rows, NaN latency/receipt, or negative layers raise"
        ):
            with self.assertRaises(ValueError):
                ForwardSensorInput(
                    model=MODEL, layer_ids=[0], rows=[rows[0], rows[0]], receipt={}
                )
            with self.assertRaises(ValueError):
                ForwardSensorInput(
                    model=MODEL, layer_ids=[-1, 0], rows=[rows[0]], receipt={}
                )
            with self.assertRaises(ValueError):
                ForwardSensorInput(
                    model=MODEL,
                    layer_ids=[0],
                    rows=[rows[0]],
                    receipt={"bad": float("nan")},
                )
            bad_latency = SensorRow(
                example_id="bad_lat",
                turn_index=0,
                prompt_tokens=4,
                readout_position=-1,
                sensors={"entropy_nats": 1.0},
                latency_ms=float("nan"),
            )
            with self.assertRaises(ValueError):
                ForwardSensorInput(
                    model=MODEL, layer_ids=[0], rows=[bad_latency], receipt={}
                )

    def test_text_baseline_gate_multi_turn_and_analysis_node(self) -> None:
        rng = np.random.default_rng(7)
        n = 40
        labels = [1 if i < n // 2 else 0 for i in range(n)]
        rows = []
        for i, y in enumerate(labels):
            ent = float(rng.normal(0.7 if y == 1 else 3.2, 0.35))
            margin = float(rng.normal(4.0 if y == 1 else 0.5, 0.4))
            rows.append(
                SensorRow(
                    example_id=f"task_{i}",
                    turn_index=0,
                    prompt_tokens=20 + (i % 3),
                    readout_position=-1,
                    sensors={"entropy_nats": ent, "logit_margin": margin},
                    latency_ms=25.0,
                    prompt_text="Solve the given benchmark prompt accurately.",
                    metadata_features={"prompt_group": float(i % 2)},
                )
            )
        source = ForwardSensorInput(
            model=MODEL, layer_ids=[0, 6, 11], rows=rows, receipt={}
        )
        node = ForwardSensorAnalysisNode(
            source,
            binary_targets={"solvable": labels, "degenerate": [0] * n},
            run_baseline_gate=True,
            n_folds=4,
            cv_seed=0,
        )
        out = node.run_analysis()
        with self.subTest("white-box sensors beat uninformative text baseline"):
            gate = out.baseline_gates["solvable"]
            self.assertGreater(gate.forward_sensors_only.auroc, 0.95)
            self.assertLess(gate.text_metadata_baseline.auroc, 0.65)
            self.assertGreater(gate.delta_auroc_sensors_vs_text, 0.30)
            self.assertTrue(gate.beats_text_baseline)
            self.assertIn("degenerate", out.skipped_targets)
            self.assertEqual(len(out.sensor_rankings["solvable"]), 2)
            self.assertIn("sensor_distributions", node.compute_outputs())
        with self.subTest("ax feature dict reuses output and exports combined delta"):
            flat = node.to_ax_feature_dict(out)
            self.assertGreater(flat["gate.solvable.delta_vs_text"], 0.30)
            self.assertIn("gate.solvable.delta_combined_vs_text", flat)
            self.assertEqual(flat["gate.solvable.beats_text"], 1.0)
        with self.subTest("multi-turn grouped CV prevents cross-fold example leakage"):
            mt_rows = []
            mt_labels = []
            for i in range(20):
                y_i = i % 2
                unique_text = f"unique_prompt_token_{i} constant_body"
                for turn in (0, 1):
                    mt_rows.append(
                        SensorRow(
                            example_id=f"mt_{i}",
                            turn_index=turn,
                            prompt_tokens=10 + turn * 8,
                            readout_position=-1,
                            sensors={
                                "entropy_nats": float(rng.normal(2.0, 0.5)),
                                "logit_margin": float(rng.normal(1.0, 0.5)),
                            },
                            prompt_text=unique_text,
                        )
                    )
                    mt_labels.append(y_i)
            mt_src = ForwardSensorInput(
                model=MODEL, layer_ids=[0, 11], rows=mt_rows, receipt={}
            )
            mt_out = ForwardSensorAnalysisNode(
                mt_src, binary_targets={"rand": mt_labels}, n_folds=4, cv_seed=0
            ).run_analysis()
            self.assertEqual(mt_out.prefix_shift_pairs, 20)
            self.assertIn("delta_entropy_nats", mt_out.prefix_shift_distributions)
            # Without grouping, TF-IDF memorizes unique_prompt_token_i to AUROC=1.0.
            self.assertLess(
                mt_out.baseline_gates["rand"].text_metadata_baseline.auroc, 0.75
            )

    def test_text_baseline_gate_ties_and_validation(self) -> None:
        with self.subTest("tied scores give order-invariant AUPRC equal to base rate"):
            y_a = np.array([1, 1, 0, 0])
            y_b = np.array([0, 0, 1, 1])
            tied = np.array([0.5, 0.5, 0.5, 0.5])
            self.assertAlmostEqual(binary_auprc(y_a, tied), 0.5, places=6)
            self.assertAlmostEqual(binary_auprc(y_b, tied), 0.5, places=6)
            self.assertAlmostEqual(binary_auroc(y_a, tied), 0.5, places=6)
            with self.assertRaises(ValueError):
                binary_auroc(np.array([0, 2, 1]), np.array([0.1, 0.5, 0.9]))
            with self.assertRaises(ValueError):
                binary_auroc(
                    np.array([0.6, 0.2, 1.5, 0.0]), np.array([0.1, 0.2, 0.3, 0.4])
                )
            with self.assertRaises(ValueError):
                ForwardSensorAnalysisNode(
                    ForwardSensorInput(
                        model=MODEL,
                        layer_ids=[0],
                        rows=[
                            SensorRow("e1", 0, 4, -1, {"entropy_nats": 1.0}),
                            SensorRow("e2", 0, 4, -1, {"entropy_nats": 2.0}),
                        ],
                        receipt={},
                    ),
                    binary_targets={"frac": cast(Any, [0.6, 1.5])},
                )
            with self.assertRaises(ValueError):
                binary_auroc(y_a, np.array([float("nan"), 0.5, 0.4, 0.3]))
            with self.assertRaises(ValueError):
                stratified_folds(y_a, n_folds=1)
        with self.subTest("text baseline gate returns False when text captures signal"):
            rng = np.random.default_rng(11)
            n = 30
            labels = [1 if i < n // 2 else 0 for i in range(n)]
            texts = [
                f"easy arithmetic addition sum {i}"
                if y == 1
                else f"impossible unsolvable paradox proof {i}"
                for i, y in enumerate(labels)
            ]
            gate = run_text_baseline_gate(
                target_name="too_easy",
                labels=labels,
                sensor_features=rng.normal(size=(n, 2)),
                texts=texts,
                prompt_tokens=[10 if y == 1 else 80 for y in labels],
                n_folds=3,
                seed=0,
            )
            self.assertGreater(gate.text_metadata_baseline.auroc, 0.95)
            self.assertFalse(gate.beats_text_baseline)
            with self.assertRaises(ValueError):
                run_text_baseline_gate(
                    target_name="bad_l2",
                    labels=labels,
                    sensor_features=rng.normal(size=(n, 2)),
                    texts=texts,
                    prompt_tokens=[10] * n,
                    l2=0.0,
                )
