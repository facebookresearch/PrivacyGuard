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

"""Prompt contracts (``glassbox.prompt/v1``, ``glassbox.prompt/v1.5``) and pinned Muse Glimmer checkpoints.

Each rendered string matches the checkpoint's default chat template for one
user turn plus the generation prompt, without its "Current date" line, so the
token ids do not change from day to day. Tokenize without adding special
tokens; the default readout is the final token (``assistant``).
"""

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from privacy_guard.analysis.glass_box.activation_input import ModelRef

PROMPT_CONTRACT = "glassbox.prompt/v1"
PROMPT_CONTRACT_V1_5 = "glassbox.prompt/v1.5"
PROMPT_CONTRACT_V1_5_PREFIX = "glassbox.prompt/v1.5-prefix"
MAX_PROMPT_CHARS = 32000

GLIMMER_V1_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n"
    "Knowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n"
    '# Valid recipients: "self", "user".<|eot|><|start|>user<|message|>'
)
GLIMMER_V1_SUFFIX = "<|eot|><|start|>assistant"

GLIMMER_1_5_REASONING_EFFORT: dict[str, int] = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}
_GLIMMER_V1_5_PREFIX_TEMPLATE = (
    "<|begin_of_text|><|start|>system<|message|>"
    "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
    "Knowledge cutoff: 2026-02-28.\n\n"
    "Reasoning strength: {strength}.\n\n"
    "Use the appropriate recipient for each message:\n\n"
    '- "self": private reasoning and tool planning.\n'
    '- "commentary": user-visible intermediate updates while the assistant will continue '
    "working, including messages sent to the user before or between tool calls.\n"
    '- "user": messages that end the assistant turn, such as a completed response or '
    "clarification question that waits for the user's reply; do not use for pre-tool "
    "updates or partial responses.\n\n"
    '# Valid recipients: "self", "commentary", "user".'
    "<|eot|><|start|>user<|message|>"
)
GLIMMER_V1_5_PREFIX = _GLIMMER_V1_5_PREFIX_TEMPLATE.format(
    strength=GLIMMER_1_5_REASONING_EFFORT["xhigh"]
)
GLIMMER_V1_5_SUFFIX = "<|eot|><|start|>assistant"

GLIMMER_MODEL = ModelRef(
    model_id="meta-models/Muse-Glimmer-30B",
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    num_layers=52,
    hidden_size=6656,
    tokenizer_sha256="c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
)
GLIMMER_1_5_MODEL = ModelRef(
    model_id="meta-models/Muse-Glimmer-1.5-30B",
    revision="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
    num_layers=52,
    hidden_size=6656,
    tokenizer_sha256="c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
)
SUPPORTED_GLIMMER_MODELS: tuple[ModelRef, ...] = (
    GLIMMER_MODEL,
    GLIMMER_1_5_MODEL,
)
GLIMMER_BOS_ID = 200000
GLIMMER_EOM_ID = 200007
GLIMMER_EOT_ID = 200008
GLIMMER_START_ID = 200022
GLIMMER_MESSAGE_ID = 200023

_STEP_INSTRUCTION: re.Pattern[str] = re.compile(r"^steps/([^/]+)/instruction\.md$")
_LEADING_INTEGER: re.Pattern[str] = re.compile(r"^(\d+)")


@dataclass(frozen=True)
class ConversationTurn:
    """One turn in a multi-turn early-rollout prefix (``user``, ``assistant``, or ``tool``)."""

    role: str
    content: str
    tool_name: str = ""
    recipient: str = "user"
    reasoning: str = ""
    end_turn: bool | None = None


@dataclass(frozen=True)
class GlassBoxPrompt:
    """One task's single-turn prompt ``text`` OR self-contained multi-turn ``turns``."""

    task_id: str
    commit_sha: str
    text: str
    turns: tuple[ConversationTurn, ...] = ()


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


def escape_glimmer_v1_5_text(text: str) -> str:
    """Neutralize control and media placeholders as Glimmer 1.5's chat template does."""
    return (
        text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _escape_header(value: str) -> str:
    return escape_glimmer_v1_5_text(value).replace("\r", " ").replace("\n", " ")


def _escape_attr(value: str) -> str:
    return (
        _escape_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _glimmer_v1_5_system_block(reasoning_effort: str) -> str:
    if reasoning_effort not in GLIMMER_1_5_REASONING_EFFORT:
        valid = ", ".join(sorted(GLIMMER_1_5_REASONING_EFFORT))
        raise ValueError(
            f"unsupported reasoning_effort {reasoning_effort!r}; expected one of: {valid}"
        )
    prefix = _GLIMMER_V1_5_PREFIX_TEMPLATE.format(
        strength=GLIMMER_1_5_REASONING_EFFORT[reasoning_effort]
    )
    return prefix.removesuffix("<|start|>user<|message|>")


def render_glimmer_v1_5(
    text: str,
    *,
    reasoning_effort: str = "xhigh",
    escape_special: bool = True,
) -> str:
    """The v1.5 string matching ``Muse-Glimmer-1.5-30B``'s chat template without ``Current date``."""
    system_block = _glimmer_v1_5_system_block(reasoning_effort)
    body = escape_glimmer_v1_5_text(text) if escape_special else text
    return f"{system_block}<|start|>user<|message|>{body}{GLIMMER_V1_5_SUFFIX}"


def _render_v1_5_turn(
    turn: ConversationTurn, next_role: str | None, *, escape_special: bool
) -> str:
    body = escape_glimmer_v1_5_text(turn.content) if escape_special else turn.content
    if turn.role == "user":
        return f"<|start|>user<|message|>{body}<|eot|>"
    if turn.role == "assistant":
        reasoning = (
            escape_glimmer_v1_5_text(turn.reasoning)
            if escape_special
            else turn.reasoning
        )
        if not body and not reasoning:
            raise ValueError("assistant turn requires non-empty content or reasoning")
        chunks: list[str] = []
        if reasoning:
            chunks.append(f"<|start|>assistant to=self<|message|>{reasoning}<|eom|>")
        if body:
            recipient = _escape_header(turn.recipient or "user")
            if recipient == "user":
                end_tok = "<|eot|>"
            elif recipient in {"self", "commentary"}:
                end_tok = "<|eom|>"
            elif turn.end_turn is not None:
                end_tok = "<|eot|>" if turn.end_turn else "<|eom|>"
            else:
                end_tok = "<|eom|>" if next_role == "assistant" else "<|eot|>"
            chunks.append(
                f"<|start|>assistant to={recipient}<|message|>{body}{end_tok}"
            )
        return "".join(chunks)
    if turn.role == "tool":
        if not turn.tool_name:
            raise ValueError("tool turn requires a non-empty tool_name")
        tname = _escape_header(turn.tool_name)
        tattr = _escape_attr(turn.tool_name)
        return (
            f'<|start|>tool {tname}<|message|><tool_output name="{tattr}">\n'
            f"{body}\n</tool_output><|eot|>"
        )
    raise ValueError(
        f"unsupported turn role {turn.role!r}; expected 'user', 'assistant', or 'tool'"
    )


def render_glimmer_v1_5_prefix(
    turns: Sequence[ConversationTurn],
    *,
    reasoning_effort: str = "xhigh",
    escape_special: bool = True,
    add_generation_prompt: bool = True,
) -> str:
    """Render an early-turn rollout prefix (e.g. turn 1-2) matching Glimmer 1.5's chat template."""
    if not turns:
        raise ValueError("turns must be non-empty")
    parts = [_glimmer_v1_5_system_block(reasoning_effort)]
    for idx, turn in enumerate(turns):
        next_role = turns[idx + 1].role if idx + 1 < len(turns) else None
        parts.append(_render_v1_5_turn(turn, next_role, escape_special=escape_special))
    if add_generation_prompt:
        parts.append("<|start|>assistant")
    return "".join(parts)


def turn_boundary_positions(
    token_ids: Sequence[int],
    boundary_token_ids: Sequence[int] = (GLIMMER_EOT_ID, GLIMMER_EOM_ID),
    *,
    skip_system_eot: bool = True,
) -> list[int]:
    """Negative offsets of turn-ending boundary tokens.

    When ``skip_system_eot`` is True and ``token_ids`` starts with the system
    header (``<|begin_of_text|><|start|>``), the system block's closing
    ``<|eot|>`` index is excluded without dropping non-system boundaries.
    """
    boundaries = set(boundary_token_ids)
    total = len(token_ids)
    skip_idx: int | None = None
    if (
        skip_system_eot
        and total >= 2
        and token_ids[0] == GLIMMER_BOS_ID
        and token_ids[1] == GLIMMER_START_ID
    ):
        for idx, tok in enumerate(token_ids):
            if tok == GLIMMER_EOT_ID:
                skip_idx = idx
                break
    return [
        idx - total
        for idx, tok in enumerate(token_ids)
        if tok in boundaries and idx != skip_idx
    ]


def prompt_contract_id(base_contract: str, reasoning_effort: str = "xhigh") -> str:
    """Canonical contract identifier pinning non-default Glimmer 1.5 reasoning effort."""
    if base_contract == PROMPT_CONTRACT or reasoning_effort == "xhigh":
        return base_contract
    return f"{base_contract};effort={reasoning_effort}"


def match_glimmer_model(
    model_id: str, revision: str, tokenizer_sha256: str
) -> ModelRef:
    """Return the pinned ``ModelRef`` matching ``(model_id, revision, tokenizer_sha256)``."""
    key = (model_id, revision, tokenizer_sha256)
    for model in SUPPORTED_GLIMMER_MODELS:
        if (model.model_id, model.revision, model.tokenizer_sha256) == key:
            return model
    raise ValueError(
        f"unsupported Glimmer model {model_id}@{revision} (tokenizer {tokenizer_sha256})"
    )


def default_prompt_contract(model: ModelRef) -> str:
    """Default prompt contract for a pinned Glimmer ``ModelRef``."""
    return PROMPT_CONTRACT_V1_5 if model == GLIMMER_1_5_MODEL else PROMPT_CONTRACT


def render_for_model(
    model: ModelRef,
    text: str,
    *,
    prompt_contract: str | None = None,
    reasoning_effort: str = "xhigh",
    turns: Sequence[ConversationTurn] = (),
) -> tuple[str, str]:
    """Render single-turn ``text`` or self-contained multi-turn ``turns`` under ``prompt_contract``."""
    if turns:
        if text:
            raise ValueError("pass either text or turns, not both")
        if prompt_contract is None:
            if model != GLIMMER_1_5_MODEL:
                raise ValueError(
                    f"multi-turn prefix default requires {GLIMMER_1_5_MODEL.model_id!r}; "
                    f"pass prompt_contract={PROMPT_CONTRACT_V1_5_PREFIX!r} explicitly to override"
                )
            contract = PROMPT_CONTRACT_V1_5_PREFIX
        else:
            contract = prompt_contract
        if contract != PROMPT_CONTRACT_V1_5_PREFIX:
            raise ValueError(
                f"multi-turn prefixes require {PROMPT_CONTRACT_V1_5_PREFIX!r}, got {contract!r}"
            )
        return (
            render_glimmer_v1_5_prefix(turns, reasoning_effort=reasoning_effort),
            prompt_contract_id(PROMPT_CONTRACT_V1_5_PREFIX, reasoning_effort),
        )
    contract = (
        default_prompt_contract(model) if prompt_contract is None else prompt_contract
    )
    if contract == PROMPT_CONTRACT:
        return render_glimmer_v1(text), PROMPT_CONTRACT
    if contract == PROMPT_CONTRACT_V1_5:
        return (
            render_glimmer_v1_5(text, reasoning_effort=reasoning_effort),
            prompt_contract_id(PROMPT_CONTRACT_V1_5, reasoning_effort),
        )
    raise ValueError(
        f"unsupported prompt_contract {contract!r}; expected "
        f"{PROMPT_CONTRACT!r} or {PROMPT_CONTRACT_V1_5!r}"
    )


def rendered_sha256(rendered: str) -> str:
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()
