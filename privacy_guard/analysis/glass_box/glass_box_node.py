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


class Scorer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def layer_id(self) -> int: ...

    def score(self, vectors: np.ndarray) -> np.ndarray:
        """One score per row of ``[prompt, hidden]``."""
        ...


@dataclass(frozen=True, eq=False)
class LinearProbeScorer:
    """``sigmoid(w . ((h - mean) / scale) + b)`` from a ``glassbox.probe/v1`` manifest."""

    name: str
    layer_id: int
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any]) -> "LinearProbeScorer":
        if manifest.get("schema") != PROBE_SCHEMA:
            raise ValueError(f"not a {PROBE_SCHEMA} manifest")
        scorer = manifest["scorer"]
        probe = cls(
            name=str(manifest["probe_version"]),
            layer_id=int(manifest["readout"]["layer_id"]),
            mean=np.asarray(scorer["mean"], np.float64),
            scale=np.asarray(scorer["scale"], np.float64),
            w=np.asarray(scorer["w"], np.float64),
            b=float(scorer["b"]),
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
    scores: dict[str, list[float]]
    parity: list[LayerParity] = field(default_factory=list)
    reference_source_kind: str | None = None
    # Largest |score - reference score| per scorer; None when the reference lacks its layer.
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
        scores = {s.name: self._scores(self._input, s).tolist() for s in self._scorers}
        output = GlassBoxScoreOutput(
            task_ids=[row.task_id for row in self._input.rows],
            source_kind=self._input.source_kind,
            scores=scores,
        )
        reference = self._reference
        if reference is None:
            return output
        output.parity = layer_parity(self._input, reference)
        output.reference_source_kind = reference.source_kind
        for s in self._scorers:
            if s.layer_id in reference.layer_ids:
                diff = np.abs(np.asarray(scores[s.name]) - self._scores(reference, s))
                output.score_abs_diff_max[s.name] = float(diff.max(initial=0.0))
            else:
                output.score_abs_diff_max[s.name] = None
        return output

    @staticmethod
    def _scores(source: GlassBoxActivationInput, scorer: Scorer) -> np.ndarray:
        return np.asarray(scorer.score(source.layer(scorer.layer_id)), np.float64)
