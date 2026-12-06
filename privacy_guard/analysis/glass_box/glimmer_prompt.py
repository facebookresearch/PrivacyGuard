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

"""``glassbox.prompt/v1`` for Muse Glimmer 30B and the pinned checkpoint it reads.

The rendered string is the model's default chat template for one user turn plus
the generation prompt, without its "Current date" line, so the token ids do not
change from day to day. Tokenize it without adding special tokens; the readout
is the final token (``assistant``).
"""

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass

from privacy_guard.analysis.glass_box.activation_input import ModelRef

PROMPT_CONTRACT = "glassbox.prompt/v1"
MAX_PROMPT_CHARS = 32000

GLIMMER_V1_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n"
    "Knowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n"
    '# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>'
)
GLIMMER_V1_SUFFIX = "<|eot|><|start|>assistant"

GLIMMER_MODEL = ModelRef(
    model_id="meta-models/Muse-Glimmer-30B",
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    num_layers=52,
    hidden_size=6656,
    tokenizer_sha256="c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
)
GLIMMER_BOS_ID = 200000

_STEP_INSTRUCTION: re.Pattern[str] = re.compile(r"^steps/([^/]+)/instruction\.md$")
_LEADING_INTEGER: re.Pattern[str] = re.compile(r"^(\d+)")


@dataclass(frozen=True)
class GlassBoxPrompt:
    """One task's prompt text, already selected and cut to ``MAX_PROMPT_CHARS``."""

    task_id: str
    commit_sha: str
    text: str


@dataclass(frozen=True)
class TaskPrompt:
    path: str
    text: str
    truncated: bool


def _step_order(step_dir: str) -> tuple[int, int, str]:
    match = _LEADING_INTEGER.match(step_dir)
    return (0, int(match.group(1)), step_dir) if match else (1, 0, step_dir)


def select_prompt_path(files: Mapping[str, str]) -> str | None:
    """``instruction.md``, else the first step instruction by leading integer, else ``prompt.txt``."""
    if "instruction.md" in files:
        return "instruction.md"
    steps = [
        (_step_order(match.group(1)), path)
        for path in files
        if (match := _STEP_INSTRUCTION.match(path)) is not None
    ]
    if steps:
        return min(steps)[1]
    return "prompt.txt" if "prompt.txt" in files else None


def task_prompt(
    files: Mapping[str, str], max_prompt_chars: int = MAX_PROMPT_CHARS
) -> TaskPrompt | None:
    """The selected file verbatim, cut to ``max_prompt_chars`` code points; None if absent or empty."""
    path = select_prompt_path(files)
    if path is None or not files[path]:
        return None
    text = files[path]
    return TaskPrompt(
        path=path, text=text[:max_prompt_chars], truncated=len(text) > max_prompt_chars
    )


def render_glimmer_v1(text: str) -> str:
    """The v1 string, tokenized in one call with special tokens parsed.

    Task text is spliced in unescaped: a literal ``<|eot|>`` in it becomes a control
    token, exactly as a served raw prompt is tokenized (that path has no escaping), so
    local and served runs read the same ids. Comparability checks the token id hash.
    """
    return GLIMMER_V1_PREFIX + text + GLIMMER_V1_SUFFIX


def rendered_sha256(rendered: str) -> str:
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()
