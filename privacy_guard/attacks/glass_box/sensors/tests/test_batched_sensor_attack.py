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
from collections.abc import Sequence

import torch
import transformers
from privacy_guard.analysis.glass_box.sensors.sensor_node import (
    ForwardSensorAnalysisNode,
)
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import GlimmerAdapter
from privacy_guard.attacks.glass_box.sensors.batched_sensor_attack import (
    batched_checkpoint_residuals,
    BatchedForwardSensorAttack,
    benchmark_batched_prefill,
    left_pad_batch,
    SensorPrompt,
)


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, text: str, **kwargs: object) -> dict[str, torch.Tensor]:
        prefix = [1] if kwargs.get("add_special_tokens", True) else []
        return {"input_ids": torch.tensor([prefix + [3 + (ord(c) % 80) for c in text]])}

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(i) for i in token_ids)


def _tiny_adapter() -> GlimmerAdapter:
    torch.manual_seed(0)
    config = transformers.MuseGlimmerConfig(
        text_config={
            "vocab_size": 128,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "sliding_window": 4,
            "final_logit_softcapping": 2.0,
            "output_multiplier": 1.5,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "max_position_embeddings": 16,
        },
        image_token_id=120,
        video_token_id=121,
        out_hidden_size=64,
        projector_hidden_size=32,
    )
    model = transformers.MuseGlimmerForConditionalGeneration(config).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.2 * torch.randn_like(parameter))
    return GlimmerAdapter(model, _FakeTokenizer())


class BatchedForwardSensorAttackTest(unittest.TestCase):
    def test_left_pad_batch_and_single_pass_prefix_parity(self) -> None:
        adapter = _tiny_adapter()
        seqs = [
            [1, 10, 20, 30],
            [1, 11, 21, 31, 41, 51, 61],
            [1, 12, 22, 32, 42, 52, 62, 72, 82, 92],
        ]
        with self.subTest("left-padded batched forward matches unpadded B=1"):
            b_ids, b_mask, b_pos = left_pad_batch(seqs, pad_id=0, device=adapter.device)
            last_cols = torch.full((3,), b_ids.shape[1] - 1, dtype=torch.long)
            batched = batched_checkpoint_residuals(
                adapter, b_ids, b_mask, b_pos, [0, 2, 4], {0: last_cols}
            )
            for i, seq in enumerate(seqs):
                ids_1 = torch.tensor([seq], dtype=torch.long)
                ref = adapter.forward_capture(
                    ids_1, layers=[0, 2, 4], compute_logits=True
                )
                assert ref.logits is not None
                for lyr in (0, 2, 4):
                    diff = float(
                        (batched[0][lyr][i] - ref.residuals[lyr][0, -1]).abs().max()
                    )
                    self.assertLess(diff, 1e-10, msg=f"seq={i} layer={lyr}")
                logit_diff = float(
                    (adapter.head(batched[0][4][i]) - ref.logits[0, -1]).abs().max()
                )
                self.assertLess(logit_diff, 1e-10, msg=f"seq={i} logits")

        with self.subTest(
            "B>1 left-padded multi-checkpoint matches separate prefix forwards"
        ):
            bases = [[1, 15, 25], [1, 16, 26, 36, 46, 56]]
            conts = [[60, 70, 80, 90], [61, 71, 81, 91]]
            fulls = [b + c for b, c in zip(bases, conts, strict=True)]
            b_ids, b_mask, b_pos = left_pad_batch(
                fulls, pad_id=0, device=adapter.device
            )
            max_len = b_ids.shape[1]
            ckpt_cols = {
                offset: torch.tensor(
                    [
                        (max_len - len(fulls[i])) + len(bases[i]) - 1 + offset
                        for i in range(2)
                    ],
                    dtype=torch.long,
                )
                for offset in (0, 2, 4)
            }
            multi = batched_checkpoint_residuals(
                adapter, b_ids, b_mask, b_pos, [2, 4], ckpt_cols
            )
            for i in range(2):
                for offset in (0, 2, 4):
                    prefix_ids = torch.tensor(
                        [bases[i] + conts[i][:offset]], dtype=torch.long
                    )
                    ref = adapter.forward_capture(
                        prefix_ids, layers=[2, 4], compute_logits=False
                    )
                    for lyr in (2, 4):
                        diff = float(
                            (multi[offset][lyr][i] - ref.residuals[lyr][0, -1])
                            .abs()
                            .max()
                        )
                        self.assertLess(
                            diff, 1e-10, msg=f"i={i} offset={offset} l={lyr}"
                        )

    def test_end_to_end_attack_to_analysis_node_and_benchmark(self) -> None:
        adapter = _tiny_adapter()
        prompts = [
            SensorPrompt(
                example_id=f"ex_{i}",
                text=f"Solve problem {i} with distinct tokens {'x' * (i % 5 + 1)}",
                continuation_text="step one result",
                metadata_features={"group_id": float(i % 2)},
            )
            for i in range(8)
        ]
        attack_b3 = BatchedForwardSensorAttack(
            adapter,
            prompts,
            probe_layers=[0, 2, 4],
            prefix_offsets=(0, 3),
            batch_size=3,
            top_k=3,
            use_fp32_head=True,
        )
        sensor_input = attack_b3.run_attack()
        with self.subTest(
            "boundary contract & batch_size-invariant canonical ordering"
        ):
            self.assertEqual(len(sensor_input.rows), 16)
            self.assertEqual(sensor_input.layer_ids, (0, 2, 4))
            attack_b1 = BatchedForwardSensorAttack(
                adapter,
                prompts,
                probe_layers=[0, 2, 4],
                prefix_offsets=(0, 3),
                batch_size=1,
                top_k=3,
                use_fp32_head=True,
            ).run_attack()
            self.assertEqual(
                [(r.example_id, r.turn_index) for r in sensor_input.rows],
                [(r.example_id, r.turn_index) for r in attack_b1.rows],
            )
            self.assertNotEqual(
                sensor_input.rows[0].prompt_sha256, sensor_input.rows[1].prompt_sha256
            )
            self.assertNotEqual(
                sensor_input.rows[0].prompt_text, sensor_input.rows[1].prompt_text
            )
            self.assertTrue(
                sensor_input.rows[1].prompt_text.startswith(
                    sensor_input.rows[0].prompt_text
                )
            )
            row_labels = [i % 2 for i in range(8) for _ in range(2)]
            out = ForwardSensorAnalysisNode(
                sensor_input,
                binary_targets={"solvable": row_labels},
                n_folds=2,
                cv_seed=0,
            ).run_analysis()
            self.assertEqual(out.turns_present, [0, 1])
            self.assertEqual(out.prefix_shift_pairs, 8)
            self.assertIn("solvable", out.baseline_gates)
            self.assertIn("delta_entropy_nats", out.prefix_shift_distributions)
        with self.subTest("short or empty continuations skip unreached prefix turns"):
            short_prompts = [
                SensorPrompt("s0", "hello", continuation_text=""),
                SensorPrompt("s1", "world", continuation_text="ab"),
            ]
            short_in = BatchedForwardSensorAttack(
                adapter,
                short_prompts,
                probe_layers=[2, 4],
                prefix_offsets=(0, 2, 5),
                batch_size=2,
            ).run_attack()
            self.assertEqual(
                [(r.example_id, r.turn_index) for r in short_in.rows],
                [("s0", 0), ("s1", 0), ("s1", 1)],
            )
        with self.subTest("prefill benchmark checks deterministic contract fields"):
            row_ro = benchmark_batched_prefill(
                adapter,
                batch_size=2,
                seq_len=6,
                capture_layers=[2, 4],
                readout_only=True,
                warmup_iters=1,
                timed_iters=1,
            )
            row_full = benchmark_batched_prefill(
                adapter,
                batch_size=2,
                seq_len=6,
                capture_layers=[2, 4],
                readout_only=False,
                warmup_iters=1,
                timed_iters=1,
            )
            self.assertEqual(
                (row_ro.batch_size, row_ro.seq_len, row_ro.num_captured_layers),
                (2, 6, 2),
            )
            self.assertTrue(row_ro.readout_only)
            self.assertFalse(row_full.readout_only)
            self.assertAlmostEqual(
                row_ro.ms_per_prompt, row_ro.batch_latency_ms / 2.0, places=9
            )
            self.assertIsNone(row_ro.peak_memory_allocated_gib)
        with self.subTest("invalid attack arguments and duplicates are refused"):
            with self.assertRaises(ValueError):
                BatchedForwardSensorAttack(adapter, [])
            with self.assertRaises(ValueError):
                BatchedForwardSensorAttack(adapter, [prompts[0], prompts[0]])
            with self.assertRaises(ValueError):
                BatchedForwardSensorAttack(adapter, prompts, prefix_offsets=(0, 4, 0))
            with self.assertRaises(ValueError):
                BatchedForwardSensorAttack(adapter, prompts, probe_layers=[99])
            with self.assertRaises(ValueError):
                batched_checkpoint_residuals(
                    adapter,
                    torch.tensor([[1, 2, 3]]),
                    None,
                    None,
                    [-1],
                    {0: torch.tensor([2])},
                )
