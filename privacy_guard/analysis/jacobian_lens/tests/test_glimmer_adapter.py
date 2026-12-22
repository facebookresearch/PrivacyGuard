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

import argparse
import hashlib
import os
import tempfile
import unittest
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any

import torch
import transformers
from privacy_guard.analysis.jacobian_lens.glimmer_adapter import (
    build_identity,
    cache_argument_name,
    gather_positions,
    GlimmerAdapter,
    hash_checkpoint_dir,
    position_ids_from_attention_mask,
    sha256_file,
)
from privacy_guard.analysis.jacobian_lens.model_numerics import (
    compare_vjp_sketches,
    compute_profile,
    gradient_checks,
    head_parity,
    resume_parity,
)
from transformers.masking_utils import create_causal_mask

try:
    from privacy_guard.analysis.jacobian_lens import glimmer_loading, glimmer_numerics
except ImportError:  # transformers < 5.15 has no Muse Glimmer
    glimmer_loading = None
    glimmer_numerics = None


SEQ_LEN = 9


class _FakeTokenizer:
    def __call__(self, text: str, **kwargs: object) -> dict[str, torch.Tensor]:
        return {"input_ids": torch.tensor([[1] + [3 + ord(c) % 90 for c in text]])}

    def decode(self, token_ids: Sequence[int]) -> str:
        return " ".join(str(i) for i in token_ids)


def _tiny_adapter() -> GlimmerAdapter:
    """Five-layer float64 Muse Glimmer with sliding window shorter than input."""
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
            "sliding_window": 3,
            "final_logit_softcapping": 2.0,
            "output_multiplier": 1.5,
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


def _ids() -> torch.Tensor:
    return torch.randint(
        3, 110, (1, SEQ_LEN), generator=torch.Generator().manual_seed(1)
    )


@unittest.skipIf(glimmer_loading is None, "transformers without muse_glimmer")
class GlimmerAdapterTest(unittest.TestCase):
    def test_head_and_resume_match_native_forward(self) -> None:
        adapter = _tiny_adapter()
        ids = _ids()
        with self.subTest("head_parity"):
            parity = head_parity(adapter, ids)
            self.assertTrue(parity["adapter_vs_native_bitwise_equal"])
            self.assertLess(parity["formula_fp32_vs_native_max_abs"], 1e-5)
            self.assertLessEqual(parity["native_logit_max_abs"], 2.0)
            self.assertGreater(parity["raw_unembed_max_abs"] * 1.5, 2.0)
        with self.subTest("hidden_states_layout"):
            self.assertEqual(parity["hidden_states_count"], adapter.num_layers + 1)
            self.assertEqual(parity["hidden_states_inner_vs_hooked_max_abs"], 0.0)
            self.assertEqual(parity["hidden_states_last_vs_final_norm_max_abs"], 0.0)
            self.assertGreater(
                parity["hidden_states_last_vs_prenorm_final_max_abs"], 0.0
            )
        with self.subTest("resume_parity"):
            layers = list(range(-1, adapter.num_layers))
            for layer, diff in resume_parity(adapter, ids, layers).items():
                self.assertEqual(diff, 0.0, msg=f"layer {layer}")
        with self.subTest("lens_model_protocol"):
            self.assertEqual(len(adapter.layers), adapter.n_layers)
            final = adapter(ids.repeat(2, 1))
            self.assertEqual(tuple(final.shape), (2, SEQ_LEN, adapter.d_model))
            self.assertTrue(
                torch.equal(adapter.unembed(final[:1]), adapter.native_logits(ids))
            )
            self.assertEqual(adapter.encode("ab").shape[0], 1)
        with self.subTest("cache_argument_name"):
            self.assertIn(
                cache_argument_name(create_causal_mask), ("past_key_values", "cache")
            )

            def renamed(config: object, cache: object = None) -> None:
                return None

            self.assertEqual(cache_argument_name(renamed), "cache")
            self.assertIsNone(cache_argument_name(lambda config: None))
        with self.subTest("rejects_multimodal_tokens"):
            with self.assertRaises(ValueError):
                adapter.embed(torch.tensor([[5, 120]]))
        with self.subTest("batched_left_padded_attention_mask_parity"):
            short_ids = ids[:, :5]
            long_ids = torch.randint(
                3, 110, (1, SEQ_LEN), generator=torch.Generator().manual_seed(2)
            )
            pad_len = SEQ_LEN - short_ids.shape[1]
            pad_id = 0
            padded_short = torch.cat(
                [torch.full((1, pad_len), pad_id, dtype=short_ids.dtype), short_ids],
                dim=1,
            )
            batch_ids = torch.cat([padded_short, long_ids], dim=0)
            attention_mask = torch.tensor(
                [[0] * pad_len + [1] * short_ids.shape[1], [1] * SEQ_LEN],
                dtype=torch.long,
            )
            pos_ids = position_ids_from_attention_mask(attention_mask)
            self.assertEqual(pos_ids[0].tolist(), [0, 0, 0, 0, 0, 1, 2, 3, 4])
            self.assertEqual(pos_ids[1].tolist(), list(range(SEQ_LEN)))
            batched = adapter.forward_capture(
                batch_ids, layers=[0, 2, 4], attention_mask=attention_mask
            )
            native_batched = adapter.native_logits(
                batch_ids, attention_mask=attention_mask
            )
            assert batched.logits is not None
            self.assertTrue(torch.equal(batched.logits, native_batched))
            unpadded_short = adapter.forward_capture(short_ids, layers=[0, 2, 4])
            unpadded_long = adapter.forward_capture(long_ids, layers=[0, 2, 4])
            assert unpadded_short.logits is not None
            assert unpadded_long.logits is not None
            torch.testing.assert_close(
                batched.logits[0, pad_len:],
                unpadded_short.logits[0],
                atol=1e-11,
                rtol=1e-11,
            )
            torch.testing.assert_close(
                batched.logits[1], unpadded_long.logits[0], atol=1e-11, rtol=1e-11
            )
            for layer in (0, 2, 4):
                torch.testing.assert_close(
                    batched.residuals[layer][0, pad_len:],
                    unpadded_short.residuals[layer][0],
                    atol=1e-11,
                    rtol=1e-11,
                )
            _, resumed = adapter.resume_from(
                2, batched.residuals[2], attention_mask=attention_mask
            )
            assert resumed is not None
            torch.testing.assert_close(resumed, native_batched, atol=1e-11, rtol=1e-11)
            # Bool attention mask and explicit [1, T] / [B, T] position_ids parity.
            bool_mask = attention_mask.bool()
            self.assertTrue(
                torch.equal(
                    position_ids_from_attention_mask(bool_mask),
                    pos_ids,
                )
            )
            pos_1t = torch.arange(SEQ_LEN, dtype=torch.long).unsqueeze(0) + 3
            cap_pos1 = adapter.forward_capture(
                batch_ids, layers=[4], position_ids=pos_1t
            )
            nat_pos1 = adapter.native_logits(batch_ids, position_ids=pos_1t)
            assert cap_pos1.logits is not None
            self.assertTrue(torch.equal(cap_pos1.logits, nat_pos1))
            # All-zeros attention_mask stays valid without negative positions.
            zero_mask = torch.zeros((1, SEQ_LEN), dtype=torch.long)
            self.assertEqual(
                position_ids_from_attention_mask(zero_mask)[0].tolist(), [0] * SEQ_LEN
            )
            # Validation guards on attention_mask and position_ids.
            for bad_mask in (
                torch.tensor([[1.0, float("nan")] + [1.0] * (SEQ_LEN - 2)]),
                torch.tensor([[0.0, -1e9] + [0.0] * (SEQ_LEN - 2)]),
                torch.ones((1, SEQ_LEN - 1), dtype=torch.long),
            ):
                with self.assertRaises(ValueError):
                    adapter.forward_capture(
                        ids, layers=[4], attention_mask=bad_mask, position_ids=pos_1t
                    )
            for bad_pos in (
                torch.arange(SEQ_LEN, dtype=torch.float32).unsqueeze(0),
                torch.ones((1, SEQ_LEN), dtype=torch.bool),
                torch.tensor([[-1, *range(SEQ_LEN - 1)]], dtype=torch.long),
                torch.zeros((3, SEQ_LEN), dtype=torch.long),
            ):
                with self.assertRaises(ValueError):
                    adapter.forward_capture(batch_ids, layers=[4], position_ids=bad_pos)
        with self.subTest("readout_and_capture_positions"):
            batch_ids = torch.cat([ids, ids.flip(1)], dim=0)
            full = adapter.forward_capture(batch_ids, layers=[-1, 1, 4])
            assert full.logits is not None
            # 1D shared readout & capture positions (with negative index).
            sliced_1d = adapter.forward_capture(
                batch_ids,
                layers=[-1, 1, 4],
                readout_positions=[2, -1],
                capture_positions=[2, -1],
            )
            assert sliced_1d.logits is not None
            self.assertEqual(tuple(sliced_1d.logits.shape), (2, 2, adapter.vocab_size))
            torch.testing.assert_close(
                sliced_1d.logits,
                full.logits[:, [2, SEQ_LEN - 1], :],
                atol=1e-12,
                rtol=1e-12,
            )
            for layer in (-1, 1, 4):
                self.assertEqual(
                    tuple(sliced_1d.residuals[layer].shape), (2, 2, adapter.d_model)
                )
                self.assertTrue(
                    torch.equal(
                        sliced_1d.residuals[layer],
                        full.residuals[layer][:, [2, SEQ_LEN - 1], :],
                    )
                )
            # 2D per-example readout positions (e.g. Turn-0 prompt end & Turn-1 prefix end).
            pos_2d = torch.tensor([[1, -1], [3, 6]])
            sliced_2d = adapter.forward_capture(
                batch_ids,
                layers=[4],
                readout_positions=pos_2d,
                capture_positions=pos_2d,
            )
            assert sliced_2d.logits is not None
            expected_2d = gather_positions(full.logits, pos_2d)
            torch.testing.assert_close(
                sliced_2d.logits, expected_2d, atol=1e-12, rtol=1e-12
            )
            # Direct head_at_positions, readout_positions with requires_grad, and overrides with capture_positions.
            direct_pos = adapter.head_at_positions(full.final_residual, pos_2d)
            torch.testing.assert_close(direct_pos, expected_2d, atol=1e-12, rtol=1e-12)
            grad_pos = adapter.forward_capture(
                ids, layers=[2], requires_grad=True, readout_positions=[-1]
            )
            assert grad_pos.logits is not None
            (g_emb,) = torch.autograd.grad(
                grad_pos.logits[0, 0, 0], [grad_pos.residuals[2]]
            )
            self.assertGreater(float(g_emb.abs().max()), 0.0)
            ov_cap = adapter.forward_capture(
                ids,
                layers=[-1, 1],
                overrides={-1: lambda h: h * 0.5, 1: lambda h: h + 1.0},
                capture_positions=[-1],
            )
            self.assertEqual(tuple(ov_cap.residuals[-1].shape), (1, 1, adapter.d_model))
            self.assertEqual(tuple(ov_cap.residuals[1].shape), (1, 1, adapter.d_model))
            fp32_pos = adapter.head_fp32_at_positions(full.final_residual, pos_2d)
            self.assertEqual(tuple(fp32_pos.shape), (2, 2, adapter.vocab_size))
            torch.testing.assert_close(
                fp32_pos,
                gather_positions(adapter.head_fp32(full.final_residual), pos_2d),
                atol=1e-11,
                rtol=1e-11,
            )
            _, resumed_pos = adapter.resume_from(
                1, full.residuals[1], readout_positions=pos_2d
            )
            assert resumed_pos is not None
            torch.testing.assert_close(resumed_pos, expected_2d, atol=1e-12, rtol=1e-12)
            # Validation guards.
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids, layers=[1], requires_grad=True, capture_positions=[-1]
                )
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids, layers=[1], compute_logits=False, readout_positions=[-1]
                )
            with self.assertRaises(ValueError):
                adapter.resume_from(
                    1, full.residuals[1], compute_logits=False, readout_positions=[-1]
                )
            bad_positions_list: list[Any] = [
                [SEQ_LEN],
                [-SEQ_LEN - 1],
                [],
                [True, False],
                [1.5],
                torch.tensor([1 + 0j]),
                torch.tensor([[0], [1], [2]]),
                torch.zeros((2, 1, 1), dtype=torch.long),
            ]
            for bad_positions in bad_positions_list:
                with self.assertRaises(ValueError, msg=str(bad_positions)):
                    gather_positions(full.final_residual, bad_positions)
            with self.assertRaises(ValueError):
                position_ids_from_attention_mask(torch.tensor([[1, -1]]))
        with self.subTest("early_exit_stop_after_layer"):
            full_all = adapter.forward_capture(
                batch_ids, layers=[-1, 0, 1, 2], compute_logits=False
            )
            # Track which blocks actually execute to prove later blocks are skipped.
            executed: list[int] = []
            handles = [
                adapter._layers[i].register_forward_hook(
                    lambda _m, _inp, _out, idx=i: executed.append(idx)
                )
                for i in range(adapter.num_layers)
            ]
            try:
                early = adapter.forward_capture(
                    batch_ids,
                    layers=[-1, 0, 2],
                    compute_logits=False,
                    stop_after_layer=2,
                )
                self.assertEqual(executed, [0, 1, 2])
                self.assertIsNone(early.logits)
                self.assertTrue(
                    torch.equal(early.final_residual, full_all.residuals[2])
                )
                for layer in (-1, 0, 2):
                    self.assertTrue(
                        torch.equal(early.residuals[layer], full_all.residuals[layer])
                    )
                # Batched left-padded attention_mask + capture_positions + early exit.
                pad_mask = torch.tensor(
                    [[1] * SEQ_LEN, [0, 0, 0] + [1] * (SEQ_LEN - 3)], dtype=torch.long
                )
                full_pad = adapter.forward_capture(
                    batch_ids,
                    layers=[2],
                    compute_logits=False,
                    attention_mask=pad_mask,
                    capture_positions=[-1],
                )
                executed.clear()
                early_pad = adapter.forward_capture(
                    batch_ids,
                    layers=[2],
                    compute_logits=False,
                    attention_mask=pad_mask,
                    capture_positions=[-1],
                    stop_after_layer=2,
                )
                self.assertEqual(executed, [0, 1, 2])
                self.assertTrue(
                    torch.equal(early_pad.residuals[2], full_pad.residuals[2])
                )
                # Embedding-only early exit (-1) runs zero decoder blocks, supports
                # overrides, capture_positions, requires_grad, and default layers=None.
                executed.clear()
                emb_only = adapter.forward_capture(
                    batch_ids,
                    layers=[-1],
                    compute_logits=False,
                    overrides={-1: lambda h: h * 0.5},
                    capture_positions=[-1],
                    stop_after_layer=-1,
                )
                self.assertEqual(executed, [])
                self.assertTrue(
                    torch.equal(emb_only.final_residual, full_all.residuals[-1] * 0.5)
                )
                self.assertTrue(
                    torch.equal(
                        emb_only.residuals[-1],
                        full_all.residuals[-1][:, [-1], :] * 0.5,
                    )
                )
                emb_default = adapter.forward_capture(
                    batch_ids, compute_logits=False, stop_after_layer=-1
                )
                self.assertEqual(executed, [])
                self.assertEqual(emb_default.residuals, {})
                self.assertTrue(
                    torch.equal(emb_default.final_residual, full_all.residuals[-1])
                )
                grad_emb = adapter.forward_capture(
                    ids,
                    layers=[-1],
                    requires_grad=True,
                    compute_logits=False,
                    stop_after_layer=-1,
                )
                (g_e,) = torch.autograd.grad(
                    grad_emb.final_residual.sum(), [grad_emb.residuals[-1]]
                )
                self.assertGreater(float(g_e.abs().max()), 0.0)
                # Boundary values 0 and num_layers - 1, plus split-pass resume_from parity.
                executed.clear()
                stop0 = adapter.forward_capture(
                    batch_ids, layers=[0], compute_logits=False, stop_after_layer=0
                )
                self.assertEqual(executed, [0])
                self.assertTrue(torch.equal(stop0.residuals[0], full_all.residuals[0]))
                executed.clear()
                stop_last = adapter.forward_capture(
                    batch_ids,
                    layers=[adapter.num_layers - 1],
                    compute_logits=False,
                    stop_after_layer=adapter.num_layers - 1,
                )
                self.assertEqual(executed, list(range(adapter.num_layers)))
                self.assertTrue(
                    torch.equal(stop_last.final_residual, full.final_residual)
                )
                for split_k, early_res in (
                    (-1, emb_default.final_residual),
                    (2, early.final_residual),
                ):
                    _, resumed_logits = adapter.resume_from(split_k, early_res)
                    assert resumed_logits is not None
                    self.assertTrue(torch.equal(resumed_logits, full.logits))
                # Default layers=None with stop_after_layer captures 0..stop_after_layer.
                executed.clear()
                default_layers = adapter.forward_capture(
                    batch_ids, compute_logits=False, stop_after_layer=1
                )
                self.assertEqual(executed, [0, 1])
                self.assertEqual(sorted(default_layers.residuals.keys()), [0, 1])
                # requires_grad=True works cleanly with stop_after_layer.
                grad_early = adapter.forward_capture(
                    ids,
                    layers=[0],
                    requires_grad=True,
                    compute_logits=False,
                    stop_after_layer=2,
                )
                (g0,) = torch.autograd.grad(
                    grad_early.final_residual.sum(), [grad_early.residuals[0]]
                )
                self.assertGreater(float(g0.abs().max()), 0.0)
            finally:
                for handle in handles:
                    handle.remove()
            # Validation guards for stop_after_layer, layers, overrides, and mask/pos at -1.
            for stop_val in (2, adapter.num_layers - 1):
                with self.assertRaises(ValueError):
                    adapter.forward_capture(
                        batch_ids,
                        layers=[stop_val],
                        compute_logits=True,
                        stop_after_layer=stop_val,
                    )
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids, layers=[3], compute_logits=False, stop_after_layer=2
                )
            bad_layer_vals: list[Any] = [-2, adapter.num_layers, True, 1.5, "0"]
            for bad_val in bad_layer_vals:
                with self.assertRaises(ValueError, msg=f"stop={bad_val}"):
                    adapter.forward_capture(
                        batch_ids,
                        layers=[-1],
                        compute_logits=False,
                        stop_after_layer=bad_val,
                    )
                with self.assertRaises(ValueError, msg=f"layer={bad_val}"):
                    adapter.forward_capture(
                        batch_ids,
                        layers=[bad_val],
                        compute_logits=False,
                    )
                with self.assertRaises(ValueError, msg=f"override={bad_val}"):
                    adapter.forward_capture(
                        batch_ids,
                        layers=[0],
                        compute_logits=False,
                        overrides={bad_val: lambda h: h},
                    )
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids,
                    layers=[1],
                    compute_logits=False,
                    overrides={3: lambda h: h},
                    stop_after_layer=2,
                )
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids,
                    layers=[-1],
                    compute_logits=False,
                    attention_mask=torch.full((2, SEQ_LEN), -1, dtype=torch.long),
                    stop_after_layer=-1,
                )
            with self.assertRaises(ValueError):
                adapter.forward_capture(
                    batch_ids,
                    layers=[-1],
                    compute_logits=False,
                    position_ids=torch.full((2, SEQ_LEN), -1, dtype=torch.long),
                    stop_after_layer=-1,
                )

    def test_gradients_match_finite_differences(self) -> None:
        adapter = _tiny_adapter()
        ids = _ids()
        # Muse Glimmer RMSNorms compute in float32 even in a float64 model, so
        # finite differences need steps well above float32 resolution; a wrong
        # gradient misses by O(1), a correct one by the float32 noise floor.
        for layer in (0, 2, 3):
            with self.subTest(layer=layer):
                result = gradient_checks(
                    adapter,
                    ids,
                    layer,
                    2,
                    SEQ_LEN - 2,
                    eps_relative=[1e-4, 1e-3, 1e-2],
                    causal_target_position=3,
                )
                with self.subTest("causality"):
                    causality = result["causality"]
                    self.assertEqual(causality["later_positions_tested"], SEQ_LEN - 4)
                    self.assertEqual(causality["later_positions_grad_max_abs"], 0.0)
                    self.assertEqual(causality["earlier_positions_tested"], 3)
                    self.assertGreater(causality["earlier_positions_grad_norm"], 0.0)
                    self.assertGreater(causality["target_position_grad_norm"], 0.0)
                with self.subTest("sketch_self_comparison"):
                    receipt = {"gradient_checks": [result]}
                    rows = compare_vjp_sketches(receipt, receipt)
                    self.assertEqual(len(rows), 2)
                    for row in rows:
                        self.assertAlmostEqual(row["sketch_cosine"], 1.0, places=12)
                for name in ("residual_projection", "native_logit"):
                    check = result[name]
                    self.assertEqual(len(check["vjp_sketch"]), 16)
                    self.assertLess(check["best_relative_error"], 1e-2, msg=str(check))
                    self.assertEqual(check["future_positions_tested"], 1)
                    self.assertEqual(check["future_positions_grad_max_abs"], 0.0)
                    self.assertLess(check["full_graph_vs_cut_graph_max_abs"], 1e-12)
                    self.assertGreater(check["grad_norm_at_source"], 0.0)

    def test_identity_and_profile(self) -> None:
        adapter = _tiny_adapter()
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in (
                ("model-00001-of-00001.safetensors", b"weights"),
                ("tokenizer.json", b"{}"),
                ("config.json", b"{}"),
            ):
                with open(os.path.join(tmp, name), "wb") as handle:
                    handle.write(payload)
            identity = build_identity(adapter.model, tmp, "repo/name", "abc123")
            with self.subTest("hashes"):
                self.assertEqual(
                    identity.safetensors_sha256_index,
                    {
                        "model-00001-of-00001.safetensors": hashlib.sha256(
                            b"weights"
                        ).hexdigest()
                    },
                )
                self.assertEqual(
                    sha256_file(os.path.join(tmp, "config.json")),
                    hashlib.sha256(b"{}").hexdigest(),
                )
        with self.subTest("fields"):
            fields = identity.to_dict()
            self.assertEqual(
                fields["model_class"], "MuseGlimmerForConditionalGeneration"
            )
            self.assertEqual(fields["num_layers"], 5)
            self.assertEqual(fields["dtype"], "float64")
            self.assertTrue(fields["lm_head_separate_from_embedding"])
        with self.subTest("text_only_float32_cast"):
            assert glimmer_loading is not None
            ids = _ids()
            before = adapter.native_logits(ids)
            dropped = glimmer_loading._drop_vision_modules(adapter.model)
            self.assertEqual(len(dropped), 3)
            glimmer_loading._cast_parameters_in_place(adapter.model, torch.float32)
            self.assertEqual(adapter.dtype, torch.float32)
            after = adapter.native_logits(ids)
            self.assertLess(float((after.double() - before).abs().max()), 1e-4)
            self.assertEqual(
                glimmer_loading.checked_weight_names(5)[-1],
                "model.language_model.layers.4.post_feedforward_layernorm.weight",
            )
        with self.subTest("last_token_target_reports_untested_future"):
            result = gradient_checks(
                adapter, _ids(), 1, 2, SEQ_LEN - 1, eps_relative=[1e-3]
            )
            check = result["residual_projection"]
            self.assertEqual(check["future_positions_tested"], 0)
            self.assertIsNone(check["future_positions_grad_max_abs"])
            with self.assertRaises(ValueError):
                gradient_checks(
                    adapter,
                    _ids(),
                    1,
                    2,
                    SEQ_LEN - 1,
                    eps_relative=[1e-3],
                    causal_target_position=SEQ_LEN - 1,
                )
        with self.subTest("recorded_arguments"):
            assert glimmer_numerics is not None
            args = argparse.Namespace(
                checkpoint_dir="/Users/Jane Doe/ckpt",
                output="-vo/srv/out.json",
                expected_sha256_json=None,
                reference_receipt="~/ref.json",
                device="cpu",
                grad_layers="12,25",
            )
            self.assertEqual(
                glimmer_numerics.recorded_arguments(args),
                {
                    "checkpoint_dir": "<path>",
                    "device": "cpu",
                    "expected_sha256_json": None,
                    "grad_layers": "12,25",
                    "output": "<path>",
                    "reference_receipt": "<path>",
                },
            )
        with self.subTest("profile"):
            rows = compute_profile(adapter, seq_len=6, batch_sizes=[1, 3])
            self.assertEqual([row["status"] for row in rows], ["ok", "ok"])
            self.assertTrue(all(row["vjp_grads_finite"] for row in rows))
        with self.subTest("glimmer_checkpoint_registry"):
            assert glimmer_loading is not None
            assert glimmer_numerics is not None
            v1 = glimmer_loading.resolve_glimmer_checkpoint("muse_glimmer_30b")
            v15 = glimmer_loading.resolve_glimmer_checkpoint("muse_glimmer_1_5_30b")
            self.assertEqual(
                glimmer_loading.resolve_glimmer_checkpoint(v15.repo_id), v15
            )
            self.assertEqual(v1.repo_id, glimmer_loading.GLIMMER_REPO_ID)
            self.assertEqual(v15.repo_id, glimmer_loading.GLIMMER_1_5_REPO_ID)
            self.assertEqual(v15.revision_sha, glimmer_loading.GLIMMER_1_5_REVISION_SHA)
            self.assertEqual(len(v15.shard_sha256), 12)
            self.assertTrue(all(len(h) == 64 for h in v15.shard_sha256.values()))
            with self.assertRaises(ValueError):
                glimmer_loading.resolve_glimmer_checkpoint("unknown_model")
            # Default (all None) resolves to Glimmer 1.0.
            s_def, r_def, repo_def = glimmer_loading._resolve_load_identity(
                None, None, None, None
            )
            self.assertEqual(
                (dict(s_def), r_def, repo_def),
                (dict(v1.shard_sha256), v1.revision_sha, v1.repo_id),
            )
            # Preset by name or registered repo_id resolves cleanly.
            shards, rev, repo = glimmer_loading._resolve_load_identity(
                None, None, None, "muse_glimmer_1_5_30b"
            )
            self.assertEqual(
                (dict(shards), rev, repo),
                (dict(v15.shard_sha256), v15.revision_sha, v15.repo_id),
            )
            shards_by_repo, rev_by_repo, repo_by_repo = (
                glimmer_loading._resolve_load_identity(None, None, v15.repo_id, None)
            )
            self.assertEqual(
                (dict(shards_by_repo), rev_by_repo, repo_by_repo),
                (dict(v15.shard_sha256), v15.revision_sha, v15.repo_id),
            )
            # Passing registered shard hashes or revision alone also resolves cleanly.
            for expected_spec, call_args in (
                (v1, (glimmer_loading.GLIMMER_SHARD_SHA256, None, None, None)),
                (v15, (glimmer_loading.GLIMMER_1_5_SHARD_SHA256, None, None, None)),
                (v15, (None, v15.revision_sha, None, None)),
                (
                    v15,
                    (glimmer_loading.GLIMMER_1_5_SHARD_SHA256, None, v15.repo_id, None),
                ),
            ):
                s_got, r_got, repo_got = glimmer_loading._resolve_load_identity(
                    *call_args
                )
                self.assertEqual(
                    (dict(s_got), r_got, repo_got),
                    (
                        dict(expected_spec.shard_sha256),
                        expected_spec.revision_sha,
                        expected_spec.repo_id,
                    ),
                )
            # Complete custom 3-tuple override succeeds.
            custom_shards = {"model.safetensors": "a" * 64}
            self.assertEqual(
                glimmer_loading._resolve_load_identity(
                    custom_shards, "b" * 40, "org/custom", None
                ),
                (custom_shards, "b" * 40, "org/custom"),
            )
            # Partial unknown overrides and conflicting pairs raise ValueError.
            bad_identity_cases = [
                (custom_shards, None, None, None),
                (None, "b" * 40, None, None),
                (None, None, "org/unregistered", None),
                (custom_shards, None, v15.repo_id, None),
                (glimmer_loading.GLIMMER_1_5_SHARD_SHA256, None, v1.repo_id, None),
                (None, None, v1.repo_id, "muse_glimmer_1_5_30b"),
                (None, v1.revision_sha, None, "muse_glimmer_1_5_30b"),
                (custom_shards, None, None, "muse_glimmer_1_5_30b"),
            ]
            for bad_args in bad_identity_cases:
                with self.assertRaises(ValueError, msg=str(bad_args)):
                    glimmer_loading._resolve_load_identity(*bad_args)
            parsed_default = glimmer_numerics._parse_args(
                ["--checkpoint_dir=/tmp/c", "--output=/tmp/o.json"]
            )
            self.assertIsNone(parsed_default.model)
            self.assertIsNone(parsed_default.repo_id)
            self.assertIsNone(parsed_default.revision_sha)
            parsed_15 = glimmer_numerics._parse_args(
                [
                    "--checkpoint_dir=/tmp/c",
                    "--output=/tmp/o.json",
                    "--model=muse_glimmer_1_5_30b",
                ]
            )
            self.assertEqual(parsed_15.model, "muse_glimmer_1_5_30b")
            self.assertIsNone(parsed_15.repo_id)
            self.assertIsNone(parsed_15.revision_sha)
        with self.subTest("parallel_shard_hashing_and_verify"):
            assert glimmer_loading is not None
            with tempfile.TemporaryDirectory() as tmp:
                expected = {}
                for i in range(1, 5):
                    name = f"model-0000{i}-of-00004.safetensors"
                    payload = f"shard-{i}".encode()
                    with open(os.path.join(tmp, name), "wb") as handle:
                        handle.write(payload)
                    expected[name] = hashlib.sha256(payload).hexdigest()
                serial = hash_checkpoint_dir(tmp, max_workers=1)
                default_parallel = hash_checkpoint_dir(tmp)
                parallel = hash_checkpoint_dir(tmp, max_workers=4)
                self.assertEqual(serial, expected)
                self.assertEqual(default_parallel, expected)
                self.assertEqual(parallel, expected)
                self.assertEqual(list(parallel.keys()), sorted(expected.keys()))
                self.assertEqual(
                    glimmer_loading.verify_shards(
                        tmp, MappingProxyType(expected), max_hash_workers=2
                    ),
                    expected,
                )
                with self.assertRaises(ValueError):
                    glimmer_loading.verify_shards(
                        tmp, {**expected, "model-00001-of-00004.safetensors": "0" * 64}
                    )
                with self.assertRaises(ValueError):
                    hash_checkpoint_dir(tmp, max_workers=0)
                os.mkdir(os.path.join(tmp, "model-00005-of-00005.safetensors"))
                with self.assertRaises(IsADirectoryError):
                    hash_checkpoint_dir(tmp, max_workers=4)
