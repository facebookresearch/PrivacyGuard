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
from typing import Any, cast

import numpy as np
from privacy_guard.analysis.glass_box.sensors.context_packing import (
    align_section_token_spans,
    pack_head_tail_text,
    pack_head_tail_tokens,
    pack_sectioned_prompt,
    pool_section_hidden_states,
    SectionInput,
    SectionSpan,
)


class ContextPackingTest(unittest.TestCase):
    def test_head_tail_text_and_token_packing(self) -> None:
        with self.subTest("text fits without truncation"):
            out = pack_head_tail_text("hello world", 32)
            self.assertEqual(out.text, "hello world")
            self.assertFalse(out.truncated)
            self.assertEqual((out.head_chars, out.tail_chars), (11, 0))

        with self.subTest(
            "text head_tail keeps prefix, separator, and suffix at exact cap"
        ):
            raw = "A" * 40 + "M" * 40 + "Z" * 40
            out = pack_head_tail_text(raw, 25, policy="head_tail", head_ratio=0.75)
            self.assertTrue(out.truncated)
            self.assertEqual(len(out.text), 25)
            self.assertTrue(out.text.startswith("A" * 15))
            self.assertIn("\n...\n", out.text)
            self.assertTrue(out.text.endswith("Z" * 5))
            self.assertEqual((out.head_chars, out.tail_chars), (15, 5))

        with self.subTest("text head policy and tiny cap fallback"):
            out_head = pack_head_tail_text("abcdef", 4, policy="head")
            self.assertEqual(out_head.text, "abcd")
            self.assertTrue(out_head.truncated)
            out_tiny = pack_head_tail_text(
                "abcdef", 4, policy="head_tail", separator="---"
            )
            self.assertEqual(out_tiny.text, "abcd")
            self.assertEqual((out_tiny.head_chars, out_tiny.tail_chars), (4, 0))

        with self.subTest(
            "tokens preserve existing suffix and never fabricate absent/shifted suffix"
        ):
            suffix = (901, 902, 903)
            ids = tuple(range(10, 40)) + suffix
            packed = pack_head_tail_tokens(
                ids,
                max_tokens=13,
                suffix_ids=suffix,
                policy="head_tail",
                head_ratio=0.7,
            )
            self.assertTrue(packed.truncated)
            self.assertEqual(len(packed.token_ids), 13)
            self.assertEqual(packed.token_ids[-3:], suffix)
            self.assertEqual(packed.token_ids[:7], tuple(range(10, 17)))
            self.assertEqual(packed.token_ids[7:10], tuple(range(37, 40)))
            self.assertEqual(
                (packed.head_tokens, packed.tail_tokens, packed.suffix_tokens),
                (7, 3, 3),
            )

            with_sep = pack_head_tail_tokens(
                ids,
                max_tokens=13,
                suffix_ids=suffix,
                policy="head_tail",
                head_ratio=0.5,
                separator_ids=(777, 778),
            )
            self.assertEqual(len(with_sep.token_ids), 13)
            self.assertEqual(with_sep.token_ids[4:6], (777, 778))
            self.assertEqual(with_sep.token_ids[-3:], suffix)

            head_only = pack_head_tail_tokens(
                ids, max_tokens=8, suffix_ids=suffix, policy="head"
            )
            self.assertEqual(head_only.token_ids, (10, 11, 12, 13, 14, 901, 902, 903))

            # Absent suffix on truncated input must not invent or duplicate suffix tokens
            no_suf = pack_head_tail_tokens(
                [10, 11, 12, 13, 14, 15],
                max_tokens=4,
                suffix_ids=(901, 902),
                head_ratio=0.5,
            )
            self.assertEqual(no_suf.token_ids, (10, 11, 14, 15))
            self.assertEqual(no_suf.suffix_tokens, 0)

            shifted = pack_head_tail_tokens(
                [10, 11, 12, 13, 901, 902, 903, 198],
                max_tokens=6,
                suffix_ids=suffix,
                head_ratio=0.5,
            )
            self.assertEqual(shifted.token_ids, (10, 11, 12, 902, 903, 198))
            self.assertEqual(shifted.suffix_tokens, 0)

            # Input already fitting max_tokens == len(suffix) must not raise
            exact_fit = pack_head_tail_tokens(
                (901, 902), max_tokens=2, suffix_ids=(901, 902)
            )
            self.assertEqual(exact_fit.token_ids, (901, 902))
            self.assertFalse(exact_fit.truncated)
            self.assertEqual(exact_fit.suffix_tokens, 2)

            # NumPy integer array inputs accepted seamlessly
            np_out = pack_head_tail_tokens(
                np.array([1, 2, 901, 902], dtype=np.int64),
                max_tokens=10,
                suffix_ids=(901, 902),
            )
            self.assertFalse(np_out.truncated)
            self.assertEqual(np_out.suffix_tokens, 2)

        with self.subTest("invalid text and token arguments raise ValueError"):
            with self.assertRaises(ValueError):
                pack_head_tail_text("abc", 0)
            with self.assertRaises(ValueError):
                pack_head_tail_text("abc", cast(Any, True))
            with self.assertRaises(ValueError):
                pack_head_tail_text("abc", 10, policy="middle")
            with self.assertRaises(ValueError):
                pack_head_tail_text("abc", 10, head_ratio=1.0)
            with self.assertRaises(ValueError):
                pack_head_tail_tokens((), max_tokens=10)
            with self.assertRaises(ValueError):
                pack_head_tail_tokens((1, 2, 3), max_tokens=2, suffix_ids=(2, 3))
            with self.assertRaises(ValueError):
                pack_head_tail_tokens(cast(Any, (True, 2)), max_tokens=4)

    def test_sectioned_prompt_and_token_span_alignment(self) -> None:
        with self.subTest(
            "water-filling reallocates surplus and exact Hamilton rounding avoids starvation"
        ):
            sections = [
                SectionInput("prompt", "P" * 120, budget_weight=0.5),
                SectionInput("config", "short_cfg", budget_weight=0.2),
                SectionInput("tests", "T" * 120, budget_weight=0.3),
            ]
            res = pack_sectioned_prompt(sections, max_chars=180, head_ratio=0.5)
            self.assertTrue(res.truncated)
            self.assertEqual(len(res.text), 180)
            by_name = {s.name: s for s in res.spans}
            self.assertEqual(
                res.text[by_name["config"].start : by_name["config"].end], "short_cfg"
            )
            self.assertFalse(by_name["config"].truncated)
            self.assertGreater(
                by_name["prompt"].end - by_name["prompt"].start,
                by_name["tests"].end - by_name["tests"].start,
            )

            # 11-section tight budget must not starve lower-weight sections
            tight = [SectionInput("s0", "X" * 100, budget_weight=0.5)] + [
                SectionInput(f"s{i}", "Y" * 100, budget_weight=0.05)
                for i in range(1, 11)
            ]
            tight_res = pack_sectioned_prompt(
                tight, max_chars=19, header_template="", section_separator=""
            )
            self.assertEqual(len(tight_res.text), 19)
            lens = [s.end - s.start for s in tight_res.spans]
            self.assertEqual(lens[0], 9)
            self.assertEqual(sum(lens[1:]), 10)
            self.assertTrue(all(x == 1 for x in lens[1:]))

            # Extreme weights (1e308) must not overflow w_sum
            huge = pack_sectioned_prompt(
                [
                    SectionInput("a", "A" * 80, budget_weight=1e308),
                    SectionInput("b", "B" * 80, budget_weight=1e308),
                ],
                max_chars=40,
                header_template="",
                section_separator="",
            )
            self.assertEqual(len(huge.text), 40)
            self.assertEqual([s.end - s.start for s in huge.spans], [20, 20])

        with self.subTest(
            "align_section_token_spans skips empty spans inside merged tokens and checks order"
        ):
            spans = (
                SectionSpan("a", 0, 5, False),
                SectionSpan("empty_inside", 1, 1, False),
                SectionSpan("b", 10, 14, True),
            )
            offsets = [(0, 0), (0, 3), (3, 5), (6, 9), (10, 12), (12, 15), (0, 0)]
            tok_spans = align_section_token_spans(offsets, spans)
            self.assertEqual(
                [(s.name, s.start, s.end) for s in tok_spans],
                [("a", 1, 3), ("empty_inside", 0, 0), ("b", 4, 6)],
            )
            with self.assertRaises(ValueError):
                align_section_token_spans(
                    [(0, 4), (10, 14), (4, 8)], (SectionSpan("a", 0, 8),)
                )
            with self.assertRaises(ValueError):
                align_section_token_spans(
                    [(0, 3)], (SectionSpan("bad", cast(Any, False), cast(Any, True)),)
                )

        with self.subTest(
            "validation rejects bad templates, duplicate names, bad weights, and tiny cap"
        ):
            with self.assertRaises(ValueError):
                pack_sectioned_prompt([], max_chars=100)
            with self.assertRaises(ValueError):
                pack_sectioned_prompt(
                    [SectionInput("dup", "a"), SectionInput("dup", "b")], max_chars=100
                )
            with self.assertRaises(ValueError):
                pack_sectioned_prompt(
                    [SectionInput("s", "a", budget_weight=0.0)], max_chars=100
                )
            with self.assertRaises(ValueError):
                pack_sectioned_prompt([SectionInput("long_name", "abc")], max_chars=5)
            for bad_tpl in (
                "=== {} ===\n",
                "[{section}]\n",
                "{name.__class__}\n",
                "{unclosed",
            ):
                with self.assertRaises(ValueError):
                    pack_sectioned_prompt(
                        [SectionInput("a", "text")],
                        max_chars=100,
                        header_template=bad_tpl,
                    )

    def test_pool_section_hidden_states(self) -> None:
        # 2 rows, seq_len 10, dim 2:
        # Row 0: left-padded with NaN padding at [0..2), 8 real tokens [2..10) -> tail25 = last 2 tokens!
        # Row 1: right-padded with 6 real tokens [0..6), NaN padding at [6..10) -> tail25 = last 2 tokens!
        hidden = np.full((2, 10, 2), np.nan, dtype=np.float32)
        for k in range(8):
            hidden[0, 2 + k] = [float(k + 1), float(2 * (k + 1))]
        for k in range(6):
            hidden[1, k] = [float(10 * (k + 1)), float(k)]
        mask = np.array(
            [[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]],
            dtype=np.int64,
        )
        spans = [
            [SectionSpan("p", 2, 6), SectionSpan("t", 6, 10)],
            [SectionSpan("p", 0, 3), SectionSpan("empty", 7, 9)],
        ]

        with self.subTest(
            "global pools (tail25 != last), NaN-padded rows, and SectionSpan pooling match exact math"
        ):
            out = pool_section_hidden_states(
                hidden,
                mask,
                poolings=("last", "masked_mean", "tail25_mean"),
                section_spans=spans,
            )
            self.assertEqual(out.dtype, np.float32)
            self.assertEqual(out.shape, (2, 10))
            # Row 0: last=[8,16], mean=[4.5,9.0], tail25(last 2: 7,8)=[7.5,15.0], sec0(1..4)=[2.5,5.0], sec1(5..8)=[6.5,13.0]
            np.testing.assert_allclose(
                out[0],
                [8.0, 16.0, 4.5, 9.0, 7.5, 15.0, 2.5, 5.0, 6.5, 13.0],
                atol=1e-6,
            )
            # Row 1: last=[60,5], mean=[35,2.5], tail25(last 2: 50,60)=[55,4.5], sec0=[20,1], sec1=fallback [35,2.5]
            np.testing.assert_allclose(
                out[1],
                [60.0, 5.0, 35.0, 2.5, 55.0, 4.5, 20.0, 1.0, 35.0, 2.5],
                atol=1e-6,
            )

            # Custom tail_fraction via tail_mean works (last 50% of 8 tokens = 5..8 -> [6.5, 13.0])
            out_half = pool_section_hidden_states(
                hidden,
                mask.astype(np.bool_),
                poolings=("tail_mean",),
                tail_fraction=0.5,
            )
            np.testing.assert_allclose(out_half[0], [6.5, 13.0], atol=1e-6)
            np.testing.assert_allclose(out_half[1], [50.0, 4.0], atol=1e-6)

            # Exact decimal fraction (0.1 * 30 = 3.0000000000000004) must pool 3 tokens, not 4
            seq30 = np.arange(30, dtype=np.float32).reshape(1, 30, 1)
            out_dec = pool_section_hidden_states(
                seq30, poolings=("tail_mean",), tail_fraction=0.1
            )
            np.testing.assert_allclose(out_dec[0], [28.0], atol=1e-6)

        with self.subTest(
            "end-to-end pack_sectioned_prompt -> align -> pool works cleanly"
        ):
            prompt = pack_sectioned_prompt(
                [SectionInput("a", "abcd"), SectionInput("b", "efgh")],
                max_chars=40,
                header_template="",
                section_separator="|",
            )
            char_offsets = [(i, i + 1) for i in range(len(prompt.text))]
            tok_spans = align_section_token_spans(char_offsets, prompt.spans)
            h_e2e = np.arange(len(prompt.text) * 2, dtype=np.float32).reshape(
                1, len(prompt.text), 2
            )
            pooled = pool_section_hidden_states(
                h_e2e, poolings=("masked_mean",), section_spans=[tok_spans]
            )
            self.assertEqual(pooled.shape, (1, 6))
            np.testing.assert_allclose(
                pooled[0, 2:4], h_e2e[0, 0:4].mean(axis=0), atol=1e-6
            )
            np.testing.assert_allclose(
                pooled[0, 4:6], h_e2e[0, 5:9].mean(axis=0), atol=1e-6
            )

        with self.subTest(
            "validation rejects bad shapes, dtypes, real-token NaN/Inf, overflow, masks, and spans"
        ):
            with self.assertRaises(ValueError):
                pool_section_hidden_states(np.zeros((2, 3), dtype=np.float32))
            with self.assertRaises(ValueError):
                pool_section_hidden_states(np.array([[["1.0"]]]))
            with self.assertRaises(ValueError):
                pool_section_hidden_states(np.ones((1, 2, 2), dtype=np.complex64))
            bad_real = hidden.copy()
            bad_real[0, 3, 0] = np.nan
            with self.assertRaises(ValueError):
                pool_section_hidden_states(bad_real, mask)
            with self.assertRaises(ValueError):
                pool_section_hidden_states(np.full((1, 2, 2), 1e39, dtype=np.float64))
            with self.assertRaises(ValueError):
                pool_section_hidden_states(hidden, np.zeros_like(mask))
            with self.assertRaises(ValueError):
                pool_section_hidden_states(hidden, mask * 2)
            with self.assertRaises(ValueError):
                pool_section_hidden_states(hidden, mask, poolings=cast(Any, "last"))
            with self.assertRaises(ValueError):
                pool_section_hidden_states(
                    hidden, mask, poolings=(), section_spans=None
                )
            with self.assertRaises(ValueError):
                pool_section_hidden_states(
                    hidden, mask, poolings=("tail25_mean",), tail_fraction=0.5
                )
            with self.assertRaises(ValueError):
                pool_section_hidden_states(
                    hidden, mask, poolings=("tail_mean",), tail_fraction=0.0
                )
            with self.assertRaises(ValueError):
                pool_section_hidden_states(hidden, mask, section_spans=[[], []])
            with self.assertRaises(ValueError):
                pool_section_hidden_states(
                    hidden, mask, section_spans=[[(0, 11)], [(0, 2)]]
                )
            with self.assertRaises(ValueError):
                pool_section_hidden_states(
                    hidden, mask, section_spans=[[(0, 2)], [(0, 2), (2, 4)]]
                )
