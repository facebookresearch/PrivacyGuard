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
import unittest
from typing import Any

import torch
import torch.nn.functional as F
from privacy_guard.analysis.jacobian_lens.residual_pooling import pool_masked_residuals


class ResidualPoolingTest(unittest.TestCase):
    def test_masked_pooling_and_geometry_exactness(self) -> None:
        torch.manual_seed(0)
        seq0_l0 = torch.randn(1, 5, 6)
        seq0_l2 = torch.randn(1, 5, 6)
        seq1_l0 = torch.randn(1, 3, 6)
        seq1_l2 = torch.randn(1, 3, 6)

        with self.subTest("independent_numeric_reference_and_geometry_names"):
            ref = pool_masked_residuals({2: seq0_l2, 0: seq0_l0}, tail_fraction=0.25)
            self.assertEqual(ref.layers, (0, 2))
            self.assertEqual(
                ref.geometry_names,
                (
                    "L0_log_norm_last",
                    "L0_log_norm_mean",
                    "L0_token_rms_std",
                    "L0_cos_last_mean",
                    "L0_cos_last_tail",
                    "L2_log_norm_last",
                    "L2_log_norm_mean",
                    "L2_token_rms_std",
                    "L2_cos_last_mean",
                    "L2_cos_last_tail",
                    "L0_to_L2_cos_last",
                    "L0_to_L2_rel_step_last",
                    "L0_to_L2_cos_mean",
                ),
            )
            for layer, seq in ((0, seq0_l0), (2, seq0_l2)):
                torch.testing.assert_close(ref.last[layer], seq[:, -1, :])
                torch.testing.assert_close(ref.mean[layer], seq.mean(dim=1))
                torch.testing.assert_close(
                    ref.tail_mean[layer], seq[:, 3:, :].mean(dim=1)
                )
                torch.testing.assert_close(
                    ref.token_std[layer], seq.std(dim=1, correction=0)
                )
            # Independent check of all 13 geometry scalars.
            g = dict(zip(ref.geometry_names, ref.geometry[0].tolist()))
            l0_last = seq0_l0[0, -1]
            l0_mean = seq0_l0[0].mean(dim=0)
            l0_tail = seq0_l0[0, 3:].mean(dim=0)
            l2_last = seq0_l2[0, -1]
            l2_mean = seq0_l2[0].mean(dim=0)
            self.assertAlmostEqual(
                g["L0_log_norm_last"], math.log(l0_last.norm().item()), places=5
            )
            self.assertAlmostEqual(
                g["L0_log_norm_mean"], math.log(l0_mean.norm().item()), places=5
            )
            expected_rms = math.sqrt(
                (seq0_l0[0].std(dim=0, correction=0) ** 2).mean().item()
            )
            self.assertAlmostEqual(g["L0_token_rms_std"], expected_rms, places=5)
            self.assertAlmostEqual(
                g["L0_cos_last_mean"],
                F.cosine_similarity(l0_last, l0_mean, dim=0).item(),
                places=5,
            )
            self.assertAlmostEqual(
                g["L0_cos_last_tail"],
                F.cosine_similarity(l0_last, l0_tail, dim=0).item(),
                places=5,
            )
            self.assertAlmostEqual(
                g["L0_to_L2_cos_last"],
                F.cosine_similarity(l0_last, l2_last, dim=0).item(),
                places=5,
            )
            self.assertAlmostEqual(
                g["L0_to_L2_rel_step_last"],
                ((l2_last - l0_last).norm() / l0_last.norm()).item(),
                places=5,
            )
            self.assertAlmostEqual(
                g["L0_to_L2_cos_mean"],
                F.cosine_similarity(l0_mean, l2_mean, dim=0).item(),
                places=5,
            )

        with self.subTest("left_right_and_holed_masks_match_unpadded"):
            ref0 = pool_masked_residuals({2: seq0_l2, 0: seq0_l0}, tail_fraction=0.25)
            ref1 = pool_masked_residuals({0: seq1_l0, 2: seq1_l2}, tail_fraction=0.25)

            pad_junk = torch.full((1, 6, 6), 999.0)
            lp_l0 = pad_junk.repeat(2, 1, 1)
            lp_l2 = pad_junk.repeat(2, 1, 1)
            lp_l0[0, 1:, :] = seq0_l0[0]
            lp_l2[0, 1:, :] = seq0_l2[0]
            lp_l0[1, 3:, :] = seq1_l0[0]
            lp_l2[1, 3:, :] = seq1_l2[0]
            lp = pool_masked_residuals(
                {2: lp_l2, 0: lp_l0},
                attention_mask=torch.tensor(
                    [[0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]], dtype=torch.long
                ),
                tail_fraction=0.25,
            )

            rp_l0 = pad_junk.repeat(2, 1, 1)
            rp_l2 = pad_junk.repeat(2, 1, 1)
            rp_l0[0, :5, :] = seq0_l0[0]
            rp_l2[0, :5, :] = seq0_l2[0]
            rp_l0[1, :3, :] = seq1_l0[0]
            rp_l2[1, :3, :] = seq1_l2[0]
            rp = pool_masked_residuals(
                {0: rp_l0, 2: rp_l2},
                attention_mask=torch.tensor(
                    [
                        [True, True, True, True, True, False],
                        [True, True, True, False, False, False],
                    ],
                    dtype=torch.bool,
                ),
                tail_fraction=0.25,
            )

            for pooled in (lp, rp):
                for layer in (0, 2):
                    for attr in ("last", "mean", "tail_mean", "token_std"):
                        got = getattr(pooled, attr)[layer]
                        exp = torch.cat(
                            [getattr(ref0, attr)[layer], getattr(ref1, attr)[layer]],
                            dim=0,
                        )
                        torch.testing.assert_close(got, exp, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(
                    pooled.geometry,
                    torch.cat([ref0.geometry, ref1.geometry], dim=0),
                    atol=1e-5,
                    rtol=1e-5,
                )

            # Non-contiguous mask with holes [1, 0, 1, 0, 1] matches packed 3-token ref1.
            hole_l0 = torch.full((1, 5, 6), 1e20)
            hole_l0[0, 0] = seq1_l0[0, 0]
            hole_l0[0, 2] = seq1_l0[0, 1]
            hole_l0[0, 4] = seq1_l0[0, 2]
            hole_pooled = pool_masked_residuals(
                {0: hole_l0},
                attention_mask=torch.tensor([[1, 0, 1, 0, 1]], dtype=torch.long),
                tail_fraction=0.25,
            )
            single_ref1 = pool_masked_residuals({0: seq1_l0}, tail_fraction=0.25)
            for attr in ("last", "mean", "tail_mean", "token_std"):
                torch.testing.assert_close(
                    getattr(hole_pooled, attr)[0],
                    getattr(single_ref1, attr)[0],
                    atol=1e-5,
                    rtol=1e-5,
                )

        with self.subTest("tail_fraction_float64_precision_and_concat_layers"):
            # Float32-sensitive boundaries: n=25, tf=0.6 -> exact 15; n=50, tf=0.3 -> exact 15.
            seq25 = torch.arange(25, dtype=torch.float32).view(1, 25, 1)
            p25 = pool_masked_residuals({0: seq25}, tail_fraction=0.6)
            self.assertAlmostEqual(p25.tail_mean[0].item(), 17.0, places=5)
            seq50 = torch.arange(50, dtype=torch.float32).view(1, 50, 1)
            p50 = pool_masked_residuals({0: seq50}, tail_fraction=0.3)
            self.assertAlmostEqual(p50.tail_mean[0].item(), 42.0, places=5)

            # Single-token sequence and negative layer key (-1 embedding layer).
            one = torch.tensor([[[3.0, 4.0]]])
            p_one = pool_masked_residuals({-1: one}, tail_fraction=0.25)
            self.assertEqual(p_one.layers, (-1,))
            self.assertTrue(torch.equal(p_one.token_std[-1], torch.zeros((1, 2))))
            self.assertTrue(torch.equal(p_one.tail_mean[-1], one[:, 0, :]))

            # tail_fraction=1.0 equals mean; tiny tail_fraction equals last.
            p100 = pool_masked_residuals({0: seq0_l0}, tail_fraction=1.0)
            torch.testing.assert_close(p100.tail_mean[0], p100.mean[0])
            p01 = pool_masked_residuals({0: seq0_l0}, tail_fraction=0.01)
            torch.testing.assert_close(p01.tail_mean[0], p01.last[0])

            # concat_layers supports lists, default layers=None, and all 4 pools.
            multi = pool_masked_residuals({0: seq0_l0, 2: seq0_l2})
            cat_custom = multi.concat_layers(pools=["last", "mean"], layers=[2, 0])
            expected = torch.cat(
                [multi.last[2], multi.last[0], multi.mean[2], multi.mean[0]], dim=-1
            )
            self.assertTrue(torch.equal(cat_custom, expected))
            cat_default = multi.concat_layers(pools=("tail_mean", "token_std"))
            self.assertEqual(tuple(cat_default.shape), (1, 4 * 6))

        with self.subTest("numerical_stress_bf16_extremes_and_detached_contract"):
            # Huge finite or NaN/Inf padding does not poison pools or geometry.
            huge_pad = torch.tensor(
                [[[float("nan"), float("inf")], [1.0, 2.0], [3.0, 4.0]]]
            )
            out_hp = pool_masked_residuals(
                {0: huge_pad}, attention_mask=torch.tensor([[0, 1, 1]])
            )
            self.assertTrue(torch.isfinite(out_hp.mean[0]).all())
            self.assertTrue(torch.isfinite(out_hp.token_std[0]).all())
            self.assertTrue(torch.isfinite(out_hp.geometry).all())
            torch.testing.assert_close(out_hp.token_std[0], torch.ones((1, 2)))

            # Large finite real tokens (1e20 and 2e38) remain finite across pools & geometry.
            large_l0 = torch.tensor([[[1e20, 1e20], [1.1e20, 0.9e20]]])
            large_l1 = torch.tensor([[[1.2e20, 0.8e20], [1.3e20, 0.7e20]]])
            out_large = pool_masked_residuals({0: large_l0, 1: large_l1})
            self.assertTrue(torch.isfinite(out_large.geometry).all())
            self.assertTrue(torch.isfinite(out_large.token_std[0]).all())

            near_max = torch.full((1, 3, 2), 2e38, dtype=torch.float32)
            out_nm = pool_masked_residuals({0: near_max})
            self.assertTrue(torch.isfinite(out_nm.mean[0]).all())
            self.assertTrue(torch.isfinite(out_nm.tail_mean[0]).all())
            self.assertTrue(torch.isfinite(out_nm.token_std[0]).all())
            self.assertTrue(torch.isfinite(out_nm.geometry).all())

            # Opposite-sign near-max values and zero->1e31 layer jump remain finite in float32.
            opp_sign = torch.tensor([[[3e38], [-3e38], [-3e38]]], dtype=torch.float32)
            out_opp = pool_masked_residuals({0: opp_sign})
            self.assertTrue(torch.isfinite(out_opp.token_std[0]).all())
            self.assertTrue(torch.isfinite(out_opp.geometry).all())

            zero_to_huge = {
                0: torch.zeros((1, 2, 2), dtype=torch.float32),
                1: torch.full((1, 2, 2), 1e31, dtype=torch.float32),
            }
            out_z2h = pool_masked_residuals(zero_to_huge)
            self.assertTrue(torch.isfinite(out_z2h.geometry).all())

            # Small-norm vectors (1e-5, 1e-6) keep exact cosine = 1.0.
            for val in (1e-5, 1e-6):
                small = torch.full((1, 4, 4), val, dtype=torch.float32)
                out_s = pool_masked_residuals({0: small, 1: small})
                g = dict(zip(out_s.geometry_names, out_s.geometry[0].tolist()))
                self.assertAlmostEqual(g["L0_cos_last_mean"], 1.0, places=5)
                self.assertAlmostEqual(g["L0_to_L1_cos_last"], 1.0, places=5)

            # bfloat16, zeros, and requires_grad=True return detached float32 outputs.
            req = seq0_l0.clone().requires_grad_(True)
            out_req = pool_masked_residuals({0: req})
            self.assertFalse(out_req.last[0].requires_grad)
            self.assertFalse(out_req.geometry.requires_grad)

            p_bf = pool_masked_residuals({0: seq0_l0.to(torch.bfloat16)})
            self.assertEqual(p_bf.mean[0].dtype, torch.float32)
            self.assertTrue(torch.isfinite(p_bf.geometry).all())

            zeros = torch.zeros((2, 4, 5), dtype=torch.float32)
            p_zero = pool_masked_residuals({0: zeros, 1: zeros})
            self.assertTrue(torch.isfinite(p_zero.geometry).all())
            self.assertTrue(torch.equal(p_zero.token_std[0], torch.zeros((2, 5))))

    def test_validation_guards(self) -> None:
        valid = {0: torch.ones((2, 4, 3)), 1: torch.ones((2, 4, 3))}
        with self.subTest("empty_and_bad_residuals"):
            with self.assertRaises(ValueError):
                pool_masked_residuals({})
            bad_res: list[dict[Any, torch.Tensor]] = [
                {True: torch.ones((2, 4, 3))},
                {"0": torch.ones((2, 4, 3))},
                {0: torch.ones((4, 3))},
                {0: torch.ones((2, 4, 3)), 1: torch.ones((2, 5, 3))},
                {0: torch.tensor([[[float("nan"), 1.0, 2.0]]])},
                {0: torch.tensor([[[float("inf"), 1.0, 2.0]]])},
                {0: torch.tensor([[[float("-inf"), 1.0, 2.0]]])},
                {0: torch.zeros((0, 4, 3))},
                {0: torch.zeros((2, 0, 3))},
                {0: torch.zeros((2, 4, 0))},
                {0: torch.ones((2, 4, 3), dtype=torch.int64)},
                {0: torch.ones((2, 4, 3), dtype=torch.complex64)},
                {0: torch.full((1, 2, 2), 1e40, dtype=torch.float64)},
            ]
            for item in bad_res:
                with self.assertRaises(ValueError):
                    pool_masked_residuals(item)

        with self.subTest("bad_mask_and_hyperparams"):
            bad_masks = [
                torch.ones((4,), dtype=torch.long),
                torch.ones((2, 4, 1), dtype=torch.long),
                torch.ones((2, 5), dtype=torch.long),
                torch.tensor([[1, 1, 1, 1], [0, 0, 0, 0]], dtype=torch.long),
                torch.tensor([[1, -1, 1, 1], [1, 1, 1, 1]], dtype=torch.long),
                torch.tensor([[0, 2, 1, 1], [1, 1, 1, 1]], dtype=torch.long),
                torch.ones((2, 4), dtype=torch.float32),
            ]
            for mask in bad_masks:
                with self.assertRaises(ValueError):
                    pool_masked_residuals(valid, attention_mask=mask)
            for bad_tf in (0.0, -0.5, 1.5, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    pool_masked_residuals(
                        valid,
                        tail_fraction=bad_tf,  # pyrefly: ignore[bad-argument-type]
                    )
            for bad_eps in (0.0, -1e-6, float("nan"), float("inf"), True):
                with self.assertRaises(ValueError):
                    pool_masked_residuals(
                        valid,
                        eps=bad_eps,  # pyrefly: ignore[bad-argument-type]
                    )

        with self.subTest("concat_layers_validation"):
            pooled = pool_masked_residuals(valid)
            for bad_pools in ((), "last", ("unknown",)):
                with self.assertRaises(ValueError):
                    pooled.concat_layers(pools=bad_pools)
            with self.assertRaises(ValueError):
                pooled.concat_layers(
                    pools=(p for p in ()),  # pyrefly: ignore[bad-argument-type]
                )
            for bad_layers in ((), (99,), (False,), (True,), (0.0,)):
                with self.assertRaises(ValueError):
                    pooled.concat_layers(
                        layers=bad_layers,  # pyrefly: ignore[bad-argument-type]
                    )
