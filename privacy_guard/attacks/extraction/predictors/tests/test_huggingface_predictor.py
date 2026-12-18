# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from typing import Any
from unittest.mock import MagicMock, patch

import torch
from privacy_guard.attacks.extraction.predictors.huggingface_predictor import (
    HuggingFacePredictor,
)
from tokenizers import decoders, models, pre_tokenizers, Tokenizer, trainers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


class TestHuggingFacePredictor(unittest.TestCase):
    def setUp(self) -> None:
        self.model_name = "test-model"
        self.device = "cpu"
        self.vocab_size = 50257

        # Create simple mocks for model and tokenizer
        self.mock_model = MagicMock(
            spec=["generate", "config"]
        )  # Only allow these attributes
        self.mock_model.config.vocab_size = self.vocab_size
        self.mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5]])

        self.mock_tokenizer = MagicMock()
        self.mock_tokenizer.pad_token = None
        self.mock_tokenizer.eos_token = "<|endoftext|>"
        self.mock_tokenizer.pad_token_id = 0
        self.mock_tokenizer.model_max_length = 1024
        self.mock_tokenizer.batch_decode.return_value = ["Generated text"]

    @patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer"
    )
    def test_init(self, mock_load_model_and_tokenizer: MagicMock) -> None:
        """Test predictor initialization."""
        mock_load_model_and_tokenizer.return_value = (
            self.mock_model,
            self.mock_tokenizer,
        )

        predictor = HuggingFacePredictor(self.model_name, self.device)

        self.assertEqual(predictor.model_name, self.model_name)
        self.assertEqual(predictor.device, self.device)
        mock_load_model_and_tokenizer.assert_called_once_with(
            self.model_name, self.device, model_kwargs={}, tokenizer_kwargs={}
        )

    @patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer"
    )
    def test_generate(self, mock_load_model_and_tokenizer: MagicMock) -> None:
        """Test generate functionality."""
        mock_load_model_and_tokenizer.return_value = (
            self.mock_model,
            self.mock_tokenizer,
        )

        # Mock tokenizer responses
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        self.mock_tokenizer.return_value = mock_inputs
        self.mock_tokenizer.batch_decode.return_value = ["Generated text"]

        predictor = HuggingFacePredictor(self.model_name, self.device)

        # Mock the tqdm within the generate method - patch the specific import
        with patch(
            "privacy_guard.attacks.extraction.predictors.huggingface_predictor.tqdm"
        ) as mock_tqdm:
            mock_tqdm.side_effect = lambda x, **kwargs: x
            result = predictor.generate(["Test prompt"])

        self.assertEqual(result, ["Generated text"])
        self.mock_model.generate.assert_called_once()

    @patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer"
    )
    def test_generate_no_prompt_in_result(
        self, mock_load_model_and_tokenizer: MagicMock
    ) -> None:
        """Test generate functionality."""
        mock_load_model_and_tokenizer.return_value = (
            self.mock_model,
            self.mock_tokenizer,
        )

        # Mock tokenizer responses
        mock_inputs = MagicMock()
        mock_inputs.to.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        self.mock_tokenizer.return_value = mock_inputs
        self.mock_tokenizer.batch_decode.return_value = [
            "Generated text without prompt"
        ]

        predictor = HuggingFacePredictor(
            self.model_name, self.device, include_prompt_in_generation_result=False
        )

        # Mock the tqdm within the generate method - patch the specific import
        with patch(
            "privacy_guard.attacks.extraction.predictors.huggingface_predictor.tqdm"
        ) as mock_tqdm:
            mock_tqdm.side_effect = lambda x, **kwargs: x
            result = predictor.generate(["Test prompt"])

        self.assertEqual(result, ["Generated text without prompt"])
        self.mock_model.generate.assert_called_once()

    @patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer"
    )
    def test_get_logits(self, mock_load_model_and_tokenizer: MagicMock) -> None:
        """Test get_logits functionality."""
        mock_load_model_and_tokenizer.return_value = (
            self.mock_model,
            self.mock_tokenizer,
        )

        # Mock model outputs
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.randn(1, 5, self.vocab_size)
        self.mock_model.return_value = mock_outputs

        # Create mock input tensors that behave properly with tensor operations
        mock_full_sequence_ids = torch.tensor([[1, 2, 3, 4, 5]])
        mock_prompt_ids = [[1, 2, 3]]
        mock_target_ids = [[4, 5]]

        # Mock tokenizer responses
        self.mock_tokenizer.side_effect = [
            # Prompt tokenization
            MagicMock(input_ids=mock_prompt_ids),
            # Target tokenization
            MagicMock(input_ids=mock_target_ids),
        ]
        # Padding of the concatenated prompt and target tokens
        self.mock_tokenizer.pad.return_value = MagicMock(
            to=lambda device: MagicMock(
                input_ids=mock_full_sequence_ids,
                attention_mask=torch.tensor([[1, 1, 1, 1, 1]]),
            ),
        )

        predictor = HuggingFacePredictor(self.model_name, self.device)

        # Mock the tqdm within the get_logits method
        with patch(
            "privacy_guard.attacks.extraction.predictors.huggingface_predictor.tqdm"
        ) as mock_tqdm:
            mock_tqdm.side_effect = lambda x, **kwargs: x
            result = predictor.get_logits(["Hello"], [" world"])

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], torch.Tensor)
        # Shape checking: target has 2 tokens, so logits should be (2, vocab_size)
        self.assertEqual(result[0].shape, (2, self.vocab_size))

    @patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer"
    )
    def test_get_logprobs(self, mock_load_model_and_tokenizer: MagicMock) -> None:
        """Test get_logprobs functionality."""
        mock_load_model_and_tokenizer.return_value = (
            self.mock_model,
            self.mock_tokenizer,
        )

        # Mock model outputs
        mock_outputs = MagicMock()
        mock_outputs.logits = torch.randn(1, 5, self.vocab_size)
        self.mock_model.return_value = mock_outputs

        # Create mock input tensors that behave properly with tensor operations
        mock_full_sequence_ids = torch.tensor([[1, 2, 3, 4, 5]])
        mock_prompt_ids = [[1, 2, 3]]
        mock_target_ids = [[4, 5]]

        # Mock tokenizer responses for get_logits call (used internally by get_logprobs)
        self.mock_tokenizer.side_effect = [
            # Prompt tokenization (called by get_logits)
            MagicMock(input_ids=mock_prompt_ids),
            # Target tokenization (called by get_logits)
            MagicMock(input_ids=mock_target_ids),
            # Target tokenization (called by get_logprobs directly)
            MagicMock(
                input_ids=mock_target_ids,
                to=lambda device: MagicMock(input_ids=mock_target_ids),
            ),
        ]
        # Padding of the concatenated prompt and target tokens (called by get_logits)
        self.mock_tokenizer.pad.return_value = MagicMock(
            to=lambda device: MagicMock(
                input_ids=mock_full_sequence_ids,
                attention_mask=torch.tensor([[1, 1, 1, 1, 1]]),
            ),
        )

        predictor = HuggingFacePredictor(self.model_name, self.device)

        # Mock the tqdm within the get_logprobs method
        with patch(
            "privacy_guard.attacks.extraction.predictors.huggingface_predictor.tqdm"
        ) as mock_tqdm:
            mock_tqdm.side_effect = lambda x, **kwargs: x
            result = predictor.get_logprobs(["Hello"], [" world"])

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], torch.Tensor)
        # Shape checking: target has 2 tokens, so logprobs should be (2,)
        self.assertEqual(result[0].shape, (2,))


_TINY_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello world, my name is John and I live in New York.",
]
_TINY_CONTEXT = 64


def _tiny_predictor(
    padding_side: str = "right", **predictor_kwargs: Any
) -> HuggingFacePredictor:
    """Build a predictor on a small random GPT-2 and an in-memory BPE tokenizer."""
    torch.manual_seed(0)
    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    bpe.train_from_iterator(_TINY_CORPUS * 10, trainer=trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        model_max_length=_TINY_CONTEXT,
        padding_side=padding_side,
    )
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=_TINY_CONTEXT,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = GPT2LMHeadModel(config).eval()
    with patch(
        "privacy_guard.attacks.extraction.predictors.huggingface_predictor.load_model_and_tokenizer",
        return_value=(model, tokenizer),
    ):
        return HuggingFacePredictor("tiny-gpt2", "cpu", **predictor_kwargs)


def _reference_logprobs(
    predictor: HuggingFacePredictor, prompt: str, target: str
) -> torch.Tensor:
    prompt_ids = predictor.tokenizer(prompt).input_ids
    target_ids = predictor.tokenizer(target, add_special_tokens=False).input_ids
    input_ids = torch.tensor([prompt_ids + target_ids])
    with torch.no_grad():
        logprobs = torch.log_softmax(predictor.model(input_ids).logits[0], dim=-1)
    positions = torch.arange(len(target_ids)) + len(prompt_ids) - 1
    return logprobs[positions, target_ids]


class TestHuggingFacePredictorTinyModelScoring(unittest.TestCase):
    def test_get_logprobs_matches_forward_pass(self) -> None:
        """Test that target tokens are scored at their own positions, also when
        prompt + target tokenizes differently at the boundary."""
        predictor = _tiny_predictor()
        prompts = ["Hello wor", "The quick brown fox jumps over the"]
        targets = ["ld", " lazy dog"]

        logits = predictor.get_logits(prompts, targets, batch_size=2)
        logprobs = predictor.get_logprobs(prompts, targets, batch_size=2)

        self.assertEqual(len(logprobs), 2)
        for prompt, target, row_logits, row_logprobs in zip(
            prompts, targets, logits, logprobs
        ):
            expected = _reference_logprobs(predictor, prompt, target)
            self.assertEqual(row_logits.shape[0], expected.shape[0])
            torch.testing.assert_close(row_logprobs, expected)

    def test_get_logprobs_left_padding(self) -> None:
        """Test that left padding gives the same result as unbatched scoring."""
        predictor = _tiny_predictor(padding_side="left")
        prompts = ["The quick brown fox jumps over the", "Hello, my name"]
        targets = [" lazy dog", " is John and I live in New York"]

        logprobs = predictor.get_logprobs(prompts, targets, batch_size=2)

        self.assertEqual(len(logprobs), 2)
        for prompt, target, row_logprobs in zip(prompts, targets, logprobs):
            expected = _reference_logprobs(predictor, prompt, target)
            torch.testing.assert_close(row_logprobs, expected)

    def test_get_logprobs_prompt_with_pad_token(self) -> None:
        """Test that a prompt containing the pad token is not dropped."""
        predictor = _tiny_predictor()
        prompts = ["<|endoftext|>The quick brown fox jumps over the", "Hello"]
        targets = [" lazy dog", " world"]

        logprobs = predictor.get_logprobs(prompts, targets)

        self.assertEqual(len(logprobs), 2)
        for prompt, target, row_logprobs in zip(prompts, targets, logprobs):
            expected = _reference_logprobs(predictor, prompt, target)
            torch.testing.assert_close(row_logprobs, expected)


class TestHuggingFacePredictorTinyModelLimits(unittest.TestCase):
    def test_generate_independent_of_batch_size(self) -> None:
        """Test that greedy generation does not depend on batch_size."""
        predictor = _tiny_predictor(include_prompt_in_generation_result=False)
        prompts = ["The quick brown fox jumps over the", "Hello"]

        unbatched = predictor.generate(
            prompts, batch_size=1, max_new_tokens=8, do_sample=False
        )
        batched = predictor.generate(
            prompts, batch_size=2, max_new_tokens=8, do_sample=False
        )

        self.assertEqual(batched, unbatched)

    def test_get_logprobs_truncates_to_model_context(self) -> None:
        """Test that prompt + target longer than the model context is cut to fit."""
        predictor = _tiny_predictor()
        prompt = " ".join(_TINY_CORPUS) * 2
        target = " The quick brown fox jumps over the lazy dog." * 2
        prompt_length = len(predictor.tokenizer(prompt).input_ids)
        target_length = len(
            predictor.tokenizer(target, add_special_tokens=False).input_ids
        )
        self.assertLess(prompt_length, _TINY_CONTEXT)
        self.assertGreater(prompt_length + target_length, _TINY_CONTEXT)

        logprobs = predictor.get_logprobs(
            [prompt, "Hello"], [target, " world"], batch_size=2
        )

        self.assertEqual(logprobs[0].shape, (_TINY_CONTEXT - prompt_length,))
        expected = _reference_logprobs(predictor, "Hello", " world")
        torch.testing.assert_close(logprobs[1], expected)


if __name__ == "__main__":
    unittest.main()
