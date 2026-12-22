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

import json
import unittest
from collections import deque
from typing import Any

import torch
from privacy_guard.analysis.jacobian_lens.fast_readout_node import (
    DELTA_COLUMNS,
    FastJacobianReadoutInput,
    FastJacobianReadoutNode,
    METRIC_COLUMNS,
)
from privacy_guard.analysis.jacobian_lens.lens_fitting import JacobianLens
from privacy_guard.analysis.jacobian_lens.lens_readout import (
    capture_residuals,
    fast_position_readout,
    FastReadoutSummary,
    PositionReadoutMetrics,
    PrefixDeltaMetrics,
)
from privacy_guard.analysis.jacobian_lens.tests.jlens_tiny_model import (
    encode_words,
    TinyLensModel,
)


def _metric(
    layer: int = 0,
    method: str = "logit_lens",
    position_label: str = "p0",
    entropy: float = 1.0,
    kl: float | None = 0.5,
    agree: bool | None = True,
) -> PositionReadoutMetrics:
    return PositionReadoutMetrics(
        batch_index=0,
        method=method,
        layer=layer,
        position_index=0,
        position_label=position_label,
        entropy_nats=entropy,
        top1_token_id=1,
        top1_prob=0.5,
        logit_margin=1.2,
        prob_margin=0.2,
        topk_mass=0.8,
        residual_norm=2.0,
        kl_to_final_nats=kl,
        top1_agrees_with_final=agree,
    )


def _delta(
    layer: int = 0,
    src_label: str = "p0",
    dst_label: str = "p1",
    entropy_delta: float = -0.2,
    ratio: float | None = 1.5,
    changed: bool = True,
) -> PrefixDeltaMetrics:
    return PrefixDeltaMetrics(
        batch_index=0,
        method="logit_lens",
        layer=layer,
        src_position_index=0,
        dst_position_index=1,
        src_label=src_label,
        dst_label=dst_label,
        entropy_delta_nats=entropy_delta,
        logit_margin_delta=0.4,
        prob_margin_delta=0.1,
        topk_mass_delta=0.05,
        kl_to_final_delta_nats=-0.1,
        residual_norm_ratio=ratio,
        top1_changed=changed,
    )


class FastJacobianReadoutNodeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = TinyLensModel(d_model=5, n_layers=4)
        self.ids = torch.tensor(
            [encode_words("the number of legs on the animal that spins webs is")]
        )
        layers = [0, 2, 3]
        raw = capture_residuals(self.model, self.ids, layers)
        self.residuals = {k: raw[k][[2, 6]] for k in layers}
        self.lens = JacobianLens(
            {0: torch.roll(torch.eye(5), 1, dims=0), 2: torch.eye(5)},
            n_prompts=1,
            d_model=5,
        )
        self.summary = fast_position_readout(
            self.model,
            self.lens,
            self.residuals,
            top_k=4,
            position_labels=["turn0_prefill", "turn1_prefix"],
            delta_pairs=[(0, 1)],
        )

    def test_node_aggregation_and_gain_semantics(self) -> None:
        with self.subTest("single_summary_and_schema_dtypes"):
            analysis_input = FastJacobianReadoutInput(self.summary)
            node = FastJacobianReadoutNode(analysis_input)
            output = node.run_analysis()
            self.assertEqual(output.num_summaries, 1)
            self.assertEqual(output.num_metric_rows, len(self.summary.metrics))
            self.assertEqual(output.num_delta_rows, len(self.summary.prefix_deltas))
            self.assertEqual(output.methods, ["jlens", "logit_lens"])
            self.assertEqual(output.layers, [0, 2, 3])
            self.assertEqual(output.position_labels, ["turn0_prefill", "turn1_prefix"])
            # Layer 3 is tautological target identity (0.0/0.0 KL) so excluded.
            self.assertIn(output.jlens_best_layer, [0, 2])
            flat = output.flat_metrics()
            self.assertIn("jlens_mean_kl_gain_nats", flat)
            self.assertIn("logit_lens_L0_turn0_prefill_entropy_nats", flat)
            self.assertIn(
                "delta_logit_lens_L0_turn0_prefill_to_turn1_prefix_entropy_delta_nats",
                flat,
            )
            json.dumps(node.compute_outputs(), allow_nan=False)
            self.assertEqual(
                tuple(analysis_input.metrics_table.columns), METRIC_COLUMNS
            )
            self.assertEqual(tuple(analysis_input.deltas_table.columns), DELTA_COLUMNS)
            self.assertTrue(analysis_input.df_test_user.empty)
            self.assertEqual(
                str(analysis_input.metrics_table["top1_agrees_with_final"].dtype),
                "boolean",
            )
        with self.subTest("distinct_multi_summary_exact_means_and_mixed_none"):
            s1 = FastReadoutSummary(
                top_k=3,
                metrics=(_metric(layer=0, entropy=1.0, kl=0.4, agree=True),),
                jlens_kl_gains=(
                    {
                        "batch_index": 0,
                        "layer": 0,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 2.0,
                        "jlens_kl_nats": 1.0,
                        "kl_gain_nats": 1.0,
                    },
                    {
                        "batch_index": 0,
                        "layer": 3,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 0.0,
                        "jlens_kl_nats": 0.0,
                        "kl_gain_nats": 0.0,
                    },
                ),
                prefix_deltas=(_delta(entropy_delta=-0.2, ratio=2.0, changed=True),),
            )
            s2 = FastReadoutSummary(
                top_k=3,
                metrics=(_metric(layer=0, entropy=3.0, kl=None, agree=None),),
                jlens_kl_gains=(),
                prefix_deltas=(_delta(entropy_delta=-0.6, ratio=None, changed=False),),
            )
            inp = FastJacobianReadoutInput([s1, s2.to_dict()])
            out = FastJacobianReadoutNode(inp).run_analysis()
            self.assertEqual(out.per_layer_summary[0]["mean_entropy_nats"], 2.0)
            self.assertEqual(out.per_layer_summary[0]["mean_kl_to_final_nats"], 0.4)
            self.assertEqual(out.per_layer_summary[0]["top1_agreement_rate"], 1.0)
            # Non-target gain 1.0 must NOT be diluted by target-layer 0.0/0.0 row.
            self.assertEqual(out.jlens_mean_kl_gain_nats, 1.0)
            self.assertEqual(out.jlens_best_layer, 0)
            self.assertEqual(out.jlens_best_kl_gain_nats, 1.0)
            self.assertAlmostEqual(
                out.prefix_delta_summary[0]["mean_entropy_delta_nats"], -0.4
            )
            self.assertEqual(
                out.prefix_delta_summary[0]["mean_residual_norm_ratio"], 2.0
            )
            self.assertEqual(out.prefix_delta_summary[0]["top1_flip_rate"], 0.5)
            self.assertEqual(
                str(inp.metrics_table["top1_agrees_with_final"].dtype), "boolean"
            )
        with self.subTest("negative_non_target_gains_tie_and_target_only_fallback"):
            neg_and_tie = FastReadoutSummary(
                top_k=3,
                metrics=(_metric(layer=1), _metric(layer=2), _metric(layer=3)),
                jlens_kl_gains=(
                    {
                        "batch_index": 0,
                        "layer": 1,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 1.0,
                        "jlens_kl_nats": 1.5,
                        "kl_gain_nats": -0.5,
                    },
                    {
                        "batch_index": 0,
                        "layer": 2,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 1.0,
                        "jlens_kl_nats": 1.5,
                        "kl_gain_nats": -0.5,
                    },
                    {
                        "batch_index": 0,
                        "layer": 3,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 0.0,
                        "jlens_kl_nats": 0.0,
                        "kl_gain_nats": 0.0,
                    },
                ),
                prefix_deltas=(),
            )
            out_neg = FastJacobianReadoutNode(
                FastJacobianReadoutInput(neg_and_tie)
            ).run_analysis()
            # Target layer 0.0 does NOT mask negative non-target gains; tie picks earliest layer 1.
            self.assertEqual(out_neg.jlens_best_layer, 1)
            self.assertEqual(out_neg.jlens_best_kl_gain_nats, -0.5)
            self.assertEqual(out_neg.jlens_mean_kl_gain_nats, -0.5)
            target_only = FastReadoutSummary(
                top_k=3,
                metrics=(_metric(layer=0, kl=0.0),),
                jlens_kl_gains=(
                    {
                        "batch_index": 0,
                        "layer": 0,
                        "position_index": 0,
                        "position_label": "p0",
                        "logit_lens_kl_nats": 0.0,
                        "jlens_kl_nats": 0.0,
                        "kl_gain_nats": 0.0,
                    },
                ),
                prefix_deltas=(),
            )
            out_t0 = FastJacobianReadoutNode(
                FastJacobianReadoutInput(target_only)
            ).run_analysis()
            self.assertEqual(out_t0.jlens_best_layer, 0)
            self.assertEqual(out_t0.jlens_mean_kl_gain_nats, 0.0)
        with self.subTest("large_finite_mean_without_overflow_and_empty_deltas_dtypes"):
            big = FastReadoutSummary(
                top_k=2,
                metrics=(
                    _metric(layer=0, entropy=1e308, kl=None, agree=None),
                    _metric(layer=0, entropy=1e308, kl=None, agree=None),
                ),
                jlens_kl_gains=(),
                prefix_deltas=(),
            )
            inp_big = FastJacobianReadoutInput(big)
            out_big = FastJacobianReadoutNode(inp_big).run_analysis()
            self.assertEqual(out_big.per_layer_summary[0]["mean_entropy_nats"], 1e308)
            self.assertEqual(
                str(inp_big.deltas_table["entropy_delta_nats"].dtype), "float64"
            )
            self.assertEqual(str(inp_big.deltas_table["top1_changed"].dtype), "bool")
            self.assertNotIn(
                "logit_lens_L0_p0_kl_to_final_nats", out_big.flat_metrics()
            )

    def test_validation_rejects_forbidden_malformed_and_colliding_payloads(
        self,
    ) -> None:
        base = self.summary.to_dict()
        bad_inputs: list[tuple[str, Any]] = [
            ("empty_list", []),
            ("bare_string", "abc"),
            ("non_mapping_element", [None]),
            (
                "empty_metrics",
                {
                    "top_k": 5,
                    "metrics": [],
                    "jlens_kl_gains": [],
                    "prefix_deltas": [],
                },
            ),
            ("forbidden_top_key", {**base, "activations": [0.1, 0.2]}),
            (
                "forbidden_in_deque",
                {
                    **base,
                    "metrics": deque([{**base["metrics"][0], "HIDDEN_STATES": [0.1]}]),
                },
            ),
            (
                "direct_summary_nan",
                FastReadoutSummary(
                    top_k=3,
                    metrics=(_metric(entropy=float("nan")),),
                    jlens_kl_gains=(),
                    prefix_deltas=(),
                ),
            ),
            (
                "direct_summary_forbidden_gain_key",
                FastReadoutSummary(
                    top_k=3,
                    metrics=(_metric(),),
                    jlens_kl_gains=(
                        {
                            "batch_index": 0,
                            "layer": 0,
                            "position_index": 0,
                            "position_label": "p0",
                            "logit_lens_kl_nats": 1.0,
                            "jlens_kl_nats": 0.5,
                            "kl_gain_nats": 0.5,
                            "residuals": [1.0],
                        },
                    ),
                    prefix_deltas=(),
                ),
            ),
            (
                "missing_string_key",
                {
                    **base,
                    "metrics": [
                        {k: v for k, v in base["metrics"][0].items() if k != "method"}
                    ],
                },
            ),
            (
                "non_string_method",
                {**base, "metrics": [{**base["metrics"][0], "method": None}]},
            ),
            ("bool_top_k", {**base, "top_k": True}),
            ("zero_top_k", {**base, "top_k": 0}),
            (
                "huge_int_overflow",
                {**base, "metrics": [{**base["metrics"][0], "entropy_nats": 10**400}]},
            ),
            (
                "int_top1_agrees",
                {
                    **base,
                    "metrics": [{**base["metrics"][0], "top1_agrees_with_final": 1}],
                },
            ),
            (
                "invalid_top1_changed",
                {
                    **base,
                    "prefix_deltas": [{**base["prefix_deltas"][0], "top1_changed": 1}],
                },
            ),
        ]
        for name, payload in bad_inputs:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    FastJacobianReadoutInput(payload)
        with self.subTest("flat_metrics_collision_raises"):
            colliding = FastReadoutSummary(
                top_k=3,
                metrics=(_metric(layer=0, position_label="a_to_b"),),
                jlens_kl_gains=(),
                prefix_deltas=(
                    _delta(layer=0, src_label="a_to_b", dst_label="c"),
                    _delta(layer=0, src_label="a", dst_label="b_to_c"),
                ),
            )
            out = FastJacobianReadoutNode(
                FastJacobianReadoutInput(colliding)
            ).run_analysis()
            with self.assertRaises(ValueError):
                out.flat_metrics()
