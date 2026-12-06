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

"""Scores glass-box activations and compares two activation sources.

``GlassBoxScoreNode`` takes one ``GlassBoxActivationInput`` from any attack and
returns each scorer's per-prompt scores. Given a ``reference`` input for the
same prompts (another activation source of the same model), it also reports
per-layer parity: cosine similarity, relative L2 error, the score difference,
and an off-by-one control that compares each layer id with its neighbours in
the reference, which must agree far less than the matching id does.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.activation_input import (
    check_comparable,
    cosine_and_rel_l2,
    GlassBoxActivationInput,
)

PROBE_SCHEMA = "glassbox.probe/v1"
SCORED = "scored"
SHA_KEY = "sha256_of_body_without_sha"


class Scorer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def layer_id(self) -> int: ...

    def score(self, vectors: np.ndarray) -> np.ndarray:
        """One score per row of ``[prompt, hidden]``."""
        ...


def scorer_statuses(scorer: Scorer, source: GlassBoxActivationInput) -> list[str]:
    """Per-prompt statuses; a scorer without a ``statuses`` method scores every prompt."""
    statuses = getattr(scorer, "statuses", None)
    if statuses is None:
        return [SCORED] * len(source.rows)
    return list(statuses(source))


def _json_value(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def probe_sha256(manifest: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON (sorted keys, compact) of a manifest without its own sha key.

    numpy arrays and scalars hash like the lists and numbers a JSON file loads as.
    """
    body = {k: v for k, v in manifest.items() if k != SHA_KEY}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), default=_json_value
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass(frozen=True, eq=False)
class LinearProbeScorer:
    """``sigmoid(w . ((h - mean) / scale) + b)`` from a ``glassbox.probe/v1`` manifest.

    The manifest must pin its model (id, revision), prompt contract and readout position;
    those, its layer and width must match the activations, and an embedded
    sha must match the manifest. ``statuses`` names the prompts it cannot score and
    why. ``gate_passed`` is True only for a literal JSON ``true``.
    """

    name: str
    layer_id: int
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float
    probe_sha256: str = ""
    model_id: str | None = None
    model_revision: str | None = None
    tokenizer_sha256: str | None = None
    prompt_contract: str | None = None
    token_index: int | None = None
    gate_passed: bool = False
    research_only: bool = True
    sha_matches: bool = True

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> "LinearProbeScorer":
        if manifest.get("schema") != PROBE_SCHEMA:
            raise ValueError(f"not a {PROBE_SCHEMA} manifest")
        scorer = manifest["scorer"]
        readout = manifest["readout"]
        model = manifest.get("model") or {}
        sha = probe_sha256(manifest)
        probe = cls(
            name=str(manifest["probe_version"]),
            layer_id=int(readout["layer_id"]),
            mean=np.asarray(scorer["mean"], np.float64),
            scale=np.asarray(scorer["scale"], np.float64),
            w=np.asarray(scorer["w"], np.float64),
            b=float(scorer["b"]),
            probe_sha256=sha,
            model_id=model.get("id"),
            model_revision=model.get("revision"),
            tokenizer_sha256=model.get("tokenizer_sha256"),
            prompt_contract=readout.get("prompt_template"),
            token_index=None
            if readout.get("token_index") is None
            else int(readout["token_index"]),
            gate_passed=manifest.get("gate_passed") is True,
            research_only=manifest.get("research_only") is not False,
            sha_matches=manifest.get(SHA_KEY) in (None, sha),
        )
        if not (
            probe.w.ndim == 1 and probe.mean.shape == probe.scale.shape == probe.w.shape
        ):
            raise ValueError("probe mean, scale and w must be vectors of one length")
        finite = bool(np.isfinite(probe.w).all() and np.isfinite(probe.mean).all())
        if not (finite and np.isfinite(probe.b) and (probe.scale > 0).all()):
            raise ValueError("probe w, mean and b must be finite and scale positive")
        return probe

    def score(self, vectors: np.ndarray) -> np.ndarray:
        if vectors.shape[1] != self.w.shape[0]:
            raise ValueError(
                f"probe width {self.w.shape[0]} != hidden size {vectors.shape[1]}"
            )
        z = (vectors.astype(np.float64) - self.mean) / self.scale
        logit = z @ self.w + self.b
        return np.exp(-np.logaddexp(0.0, -logit))

    def _source_status(self, source: GlassBoxActivationInput) -> str:
        if not self.sha_matches:
            return "probe_sha_mismatch"
        pins = (
            self.model_id,
            self.model_revision,
            self.prompt_contract,
            self.token_index,
        )
        if None in pins:
            return "probe_unpinned"
        model = source.model
        expected = (
            (self.model_id, model.model_id),
            (self.model_revision, model.revision),
            (self.tokenizer_sha256 or None, model.tokenizer_sha256 or None),
        )
        if any(want is not None and want != got for want, got in expected):
            return "model_mismatch"
        if source.position != self.token_index:
            return "position_mismatch"
        if self.layer_id not in source.layer_ids:
            return "layer_missing"
        if model.hidden_size != self.w.shape[0]:
            return "dim_mismatch"
        return SCORED

    def statuses(self, source: GlassBoxActivationInput) -> list[str]:
        status = self._source_status(source)
        return [
            "prompt_contract_mismatch"
            if status == SCORED and row.prompt_contract != self.prompt_contract
            else status
            for row in source.rows
        ]

    def describe(self) -> dict[str, Any]:
        return {
            "probe_version": self.name,
            "probe_sha256": self.probe_sha256,
            "layer_id": self.layer_id,
            "token_index": self.token_index,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "tokenizer_sha256": self.tokenizer_sha256,
            "prompt_contract": self.prompt_contract,
            "gate_passed": self.gate_passed,
            "research_only": self.research_only,
        }


def concept_direction_probe(
    concept: np.ndarray,
    baseline: np.ndarray,
    calibration: np.ndarray,
    *,
    probe_version: str,
    layer_id: int,
    model: Mapping[str, Any],
    readout: Mapping[str, Any],
) -> dict[str, Any]:
    """Training-free probe: the unit difference of mean concept and baseline activations.

    The projection is z-scored on ``calibration`` (unlabeled task prompts), so 0.5 is an
    average task; the sign comes from the concept words, never from labels.
    """
    pinned = (
        model.get("id") and model.get("revision") and readout.get("prompt_template")
    )
    if not pinned or readout.get("token_index") is None:
        raise ValueError(
            "model id, revision, readout prompt_template and token_index are required"
        )
    arrays = (concept, baseline, calibration)
    if any(a.ndim != 2 or a.shape[0] == 0 for a in arrays):
        raise ValueError(
            "concept, baseline and calibration must be non-empty [n, d] arrays"
        )
    if len({a.shape[1] for a in arrays}) != 1:
        raise ValueError("concept, baseline and calibration must share one width")
    direction = concept.astype(np.float64).mean(0) - baseline.astype(np.float64).mean(0)
    norm = float(np.linalg.norm(direction))
    if not norm > 0:
        raise ValueError("concept and baseline activations have the same mean")
    unit = direction / norm
    projection = calibration.astype(np.float64) @ unit
    mu, sd = float(projection.mean()), float(projection.std())
    if not sd > 0:
        raise ValueError("calibration prompts give a constant projection")
    return {
        "schema": PROBE_SCHEMA,
        "probe_version": probe_version,
        "model": dict(model),
        "readout": {**dict(readout), "layer_id": layer_id},
        "scorer": {
            "kind": "projection",
            "mean": [0.0] * unit.shape[0],
            "scale": [1.0] * unit.shape[0],
            "w": (unit / sd).tolist(),
            "b": -mu / sd,
        },
        "gate_passed": False,
        "research_only": True,
    }


@dataclass
class LayerParity:
    layer_id: int
    cosine_min: float
    cosine_mean: float
    rel_l2_mean: float
    rel_l2_max: float
    # Same statistics against the reference's neighbouring ids (layer_id - 1, layer_id + 1).
    neighbour_cosine_mean: dict[int, float] = field(default_factory=dict)
    neighbour_rel_l2_mean: dict[int, float] = field(default_factory=dict)


@dataclass
class GlassBoxScoreOutput(BaseAnalysisOutput):
    task_ids: list[str]
    source_kind: str
    # None where the scorer could not read the prompt; ``statuses`` says why.
    scores: dict[str, list[float | None]]
    statuses: dict[str, list[str]] = field(default_factory=dict)
    probes: dict[str, dict[str, Any]] = field(default_factory=dict)
    parity: list[LayerParity] = field(default_factory=list)
    reference_source_kind: str | None = None
    # Largest |score - reference score| over prompts both sides score; None when there are none.
    score_abs_diff_max: dict[str, float | None] = field(default_factory=dict)


def layer_parity(
    candidate: GlassBoxActivationInput, reference: GlassBoxActivationInput
) -> list[LayerParity]:
    shared = check_comparable(candidate, reference)
    result = []
    for layer_id in shared:
        cosine, rel = cosine_and_rel_l2(
            candidate.layer(layer_id), reference.layer(layer_id)
        )
        parity = LayerParity(
            layer_id=layer_id,
            cosine_min=float(cosine.min()),
            cosine_mean=float(cosine.mean()),
            rel_l2_mean=float(rel.mean()),
            rel_l2_max=float(rel.max()),
        )
        for neighbour in (layer_id - 1, layer_id + 1):
            if neighbour in reference.layer_ids:
                n_cos, n_rel = cosine_and_rel_l2(
                    candidate.layer(layer_id), reference.layer(neighbour)
                )
                parity.neighbour_cosine_mean[neighbour] = float(n_cos.mean())
                parity.neighbour_rel_l2_mean[neighbour] = float(n_rel.mean())
        result.append(parity)
    return result


class GlassBoxScoreNode(BaseAnalysisNode):
    def __init__(
        self,
        analysis_input: GlassBoxActivationInput,
        scorers: Sequence[Scorer] = (),
        reference: GlassBoxActivationInput | None = None,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        names = [s.name for s in scorers]
        if len(set(names)) != len(names):
            raise ValueError(f"scorer names must be unique, got {names}")
        self._input = analysis_input
        self._scorers: tuple[Scorer, ...] = tuple(scorers)
        self._reference = reference

    def run_analysis(self) -> GlassBoxScoreOutput:
        scores: dict[str, list[float | None]] = {}
        statuses: dict[str, list[str]] = {}
        for s in self._scorers:
            statuses[s.name] = scorer_statuses(s, self._input)
            if SCORED in statuses[s.name]:
                values = self._scores(self._input, s).tolist()
                scores[s.name] = [
                    v if st == SCORED else None
                    for v, st in zip(values, statuses[s.name])
                ]
            else:
                scores[s.name] = [None] * len(self._input.rows)
        output = GlassBoxScoreOutput(
            task_ids=[row.task_id for row in self._input.rows],
            source_kind=self._input.source_kind,
            scores=scores,
            statuses=statuses,
            probes={
                s.name: s.describe()
                for s in self._scorers
                if isinstance(s, LinearProbeScorer)
            },
        )
        reference = self._reference
        if reference is None:
            return output
        output.parity = layer_parity(self._input, reference)
        output.reference_source_kind = reference.source_kind
        for s in self._scorers:
            theirs = scorer_statuses(s, reference)
            scored = [
                i
                for i, (a, b) in enumerate(zip(statuses[s.name], theirs, strict=True))
                if a == SCORED and b == SCORED
            ]
            if s.layer_id in reference.layer_ids and scored:
                ours = np.asarray([scores[s.name][i] for i in scored], np.float64)
                diff = np.abs(ours - self._scores(reference, s)[scored])
                output.score_abs_diff_max[s.name] = float(diff.max(initial=0.0))
            else:
                output.score_abs_diff_max[s.name] = None
        return output

    @staticmethod
    def _scores(source: GlassBoxActivationInput, scorer: Scorer) -> np.ndarray:
        return np.asarray(scorer.score(source.layer(scorer.layer_id)), np.float64)
