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

"""Multi-layer linear activation probes with strict text/metadata baseline gating.

Focuses on predicting pass@k rollout outcomes (``too_easy`` at k/k,
``unsolvable`` at 0/k, and ``solvable`` at >=1/k) from fast forward-pass
activations (pre-rollout and early-turn prefixes). Every activation probe is
benchmarked on identical stratified cross-validation folds against a cheap
TF-IDF + prompt-metadata baseline so GPU budget is allocated only where hidden
states deliver statistically supported lift over text.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.activation_input import GlassBoxActivationInput
from privacy_guard.analysis.glass_box.glass_box_node import (
    PROBE_SCHEMA,
    probe_sha256,
    SHA_KEY,
)

logger: logging.Logger = logging.getLogger(__name__)

PROBE_EVAL_SCHEMA = "privacyguard.solvability_probe/v1"
POOL_MODES: frozenset[str] = frozenset(
    {"single_layer", "band_mean", "band_max", "band_concat"}
)
_WORD_RE: re.Pattern[str] = re.compile(r"[a-z0-9_]+")
FoldFeaturesFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class PoolConfig:
    """Pooling configuration over decoder layer activations (Ax-tunable vector)."""

    mode: str = "single_layer"
    layer_ids: tuple[int, ...] = (52,)
    l2_reg: float = 10.0
    pca_components: int | None = None

    def validate(self, available_layers: Sequence[int]) -> None:
        if self.mode not in POOL_MODES:
            raise ValueError(f"unsupported pool mode {self.mode!r}")
        if not self.layer_ids:
            raise ValueError("layer_ids must be non-empty")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError(f"layer_ids must be unique, got {self.layer_ids}")
        if self.mode == "single_layer" and len(self.layer_ids) != 1:
            raise ValueError("single_layer mode requires exactly one layer_id")
        avail = set(available_layers)
        missing = [lid for lid in self.layer_ids if lid not in avail]
        if missing:
            raise ValueError(f"layer_ids {missing} not in input layers {sorted(avail)}")
        if not np.isfinite(self.l2_reg) or self.l2_reg <= 0.0:
            raise ValueError(f"l2_reg must be positive and finite, got {self.l2_reg}")
        if self.pca_components is not None and self.pca_components < 1:
            raise ValueError("pca_components must be >= 1 when specified")


@dataclass(frozen=True)
class PassKTargets:
    """Canonical binary targets derived from pass@k rollout counts."""

    k: int
    n_pass: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.k < 1 or not self.n_pass:
            raise ValueError("k must be >= 1 and n_pass must be non-empty")
        if any(not 0 <= c <= self.k for c in self.n_pass):
            raise ValueError(f"every pass count must lie in 0..{self.k}")

    def binary_target(self, name: str) -> np.ndarray:
        counts = np.asarray(self.n_pass, dtype=np.int64)
        if name == "too_easy":
            return (counts == self.k).astype(np.int64)
        if name == "unsolvable":
            return (counts == 0).astype(np.int64)
        if name == "solvable":
            return (counts >= 1).astype(np.int64)
        raise ValueError(
            f"unknown target {name!r}; expected 'too_easy', 'unsolvable', or 'solvable'"
        )

    @property
    def pass_rates(self) -> np.ndarray:
        return np.asarray(self.n_pass, dtype=np.float64) / float(self.k)


@dataclass(frozen=True)
class FittedLinearProbe:
    """Trained standardized logistic linear probe ``sigmoid(w . ((x - mean)/scale) + b)``."""

    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray
    b: float

    def decision_logits(self, x: np.ndarray) -> np.ndarray:
        z = (x.astype(np.float64, copy=False) - self.mean) / self.scale
        return z @ self.w + self.b

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self.decision_logits(x)
        return np.exp(-np.logaddexp(0.0, -logits))


def pool_activations(source: GlassBoxActivationInput, config: PoolConfig) -> np.ndarray:
    """Pool ``[N, L, D]`` residuals into a ``[N, F]`` feature matrix."""
    config.validate(source.layer_ids)
    stacked = np.stack([source.layer(lid) for lid in config.layer_ids], axis=1).astype(
        np.float64
    )
    if config.mode == "single_layer":
        return stacked[:, 0, :]
    if config.mode == "band_mean":
        return stacked.mean(axis=1)
    if config.mode == "band_max":
        return stacked.max(axis=1)
    return stacked.reshape(stacked.shape[0], -1)


def _logistic_objective(
    z: np.ndarray, yf: np.ndarray, w: np.ndarray, b: float, l2_reg: float
) -> float:
    eta = z @ w + b
    loss = float(np.sum(np.logaddexp(0.0, eta) - yf * eta))
    return loss + 0.5 * l2_reg * float(np.dot(w, w))


def _fit_logistic_lowdim(
    z: np.ndarray, y: np.ndarray, l2_reg: float, max_iter: int = 60
) -> tuple[np.ndarray, float]:
    """Backtracking-damped Newton-IRLS for L2-regularized binary logistic regression."""
    _, r = z.shape
    yf = y.astype(np.float64)
    p0 = float(np.clip(yf.mean(), 1e-4, 1.0 - 1e-4))
    w = np.zeros(r, dtype=np.float64)
    b = math.log(p0 / (1.0 - p0))
    eye_r = np.eye(r, dtype=np.float64)

    for _ in range(max_iter):
        eta = z @ w + b
        p = np.exp(-np.logaddexp(0.0, -eta))
        q = np.exp(-np.logaddexp(0.0, eta))
        wt = p * q
        diff = p - yf
        grad_w = z.T @ diff + l2_reg * w
        grad_b = float(diff.sum())
        grad = np.concatenate([grad_w, [grad_b]])
        if float(np.max(np.abs(grad))) < 1e-8:
            break

        zw = z * wt[:, None]
        hess = np.empty((r + 1, r + 1), dtype=np.float64)
        hess[:r, :r] = z.T @ zw + l2_reg * eye_r
        h_wb = zw.sum(axis=0)
        hess[:r, r] = h_wb
        hess[r, :r] = h_wb
        hess[r, r] = float(wt.sum()) + 1e-12
        try:
            direction = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            direction = -grad
        slope = float(np.dot(grad, direction))
        if not np.isfinite(slope) or slope >= 0.0:
            direction = -grad
            slope = float(np.dot(grad, direction))

        cur_obj = _logistic_objective(z, yf, w, b, l2_reg)
        alpha = 1.0
        for _ in range(30):
            cand_w = w + alpha * direction[:r]
            cand_b = b + alpha * float(direction[r])
            cand_obj = _logistic_objective(z, yf, cand_w, cand_b, l2_reg)
            if cand_obj <= cur_obj + 1e-4 * alpha * slope:
                w, b = cand_w, cand_b
                break
            alpha *= 0.5
        else:
            logger.warning(
                "logistic backtracking line search exhausted (max_grad=%.2e)",
                float(np.max(np.abs(grad))),
            )
            break
        if alpha * float(np.linalg.norm(direction)) < 1e-9:
            break
    return w, b


def fit_linear_probe(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 10.0,
    pca_components: int | None = None,
) -> FittedLinearProbe:
    """Fit L2-regularized logistic probe using exact thin-SVD coordinate reduction.

    Because the Euclidean penalty ``||w||_2^2`` is rotationally invariant, solving
    in the ``r <= min(N, D)`` SVD subspace produces the exact primal global
    optimum when ``pca_components is None`` in ``O(N^2 D)`` time instead of ``O(D^3)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    labels = np.asarray(y, dtype=np.int64)
    if (
        arr.ndim != 2
        or labels.ndim != 1
        or arr.shape[0] != labels.shape[0]
        or arr.shape[0] < 2
    ):
        raise ValueError("x must be [N, D] with N >= 2 matching 1-D y")
    if not np.isfinite(arr).all():
        raise ValueError("x must contain only finite values")
    if not np.isfinite(l2_reg) or l2_reg <= 0.0:
        raise ValueError(f"l2_reg must be positive and finite, got {l2_reg}")
    if pca_components is not None and pca_components < 1:
        raise ValueError(f"pca_components must be >= 1, got {pca_components}")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("y must contain both 0 and 1 classes")

    mean = arr.mean(axis=0)
    scale = arr.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z = (arr - mean) / scale

    u, s, vt = np.linalg.svd(z, full_matrices=False)
    rank = int(np.sum(s > 1e-10))
    if pca_components is not None:
        rank = min(rank, int(pca_components))
    if rank == 0:
        p0 = float(np.clip(labels.mean(), 1e-4, 1.0 - 1e-4))
        return FittedLinearProbe(
            mean=mean,
            scale=scale,
            w=np.zeros(arr.shape[1], dtype=np.float64),
            b=math.log(p0 / (1.0 - p0)),
        )
    coords = u[:, :rank] * s[:rank]
    w_sub, b = _fit_logistic_lowdim(coords, labels, l2_reg=l2_reg)
    w_primal = vt[:rank].T @ w_sub
    return FittedLinearProbe(mean=mean, scale=scale, w=w_primal, b=b)


def export_probe_manifest(
    probe: FittedLinearProbe,
    *,
    probe_version: str,
    layer_id: int,
    model: Mapping[str, Any],
    prompt_template: str,
    token_index: int = -1,
) -> dict[str, Any]:
    """Serialize a trained single-layer linear probe to ``glassbox.probe/v1`` with SHA-256."""
    if not probe_version or not prompt_template:
        raise ValueError("probe_version and prompt_template must be non-empty")
    if token_index >= 0:
        raise ValueError(f"token_index must be negative, got {token_index}")
    if not (model.get("id") and model.get("revision")):
        raise ValueError("model must include non-empty 'id' and 'revision' keys")
    if not (
        np.isfinite(probe.w).all()
        and np.isfinite(probe.mean).all()
        and np.isfinite(probe.b)
        and np.isfinite(probe.scale).all()
        and bool((probe.scale > 0.0).all())
    ):
        raise ValueError("probe parameters must be finite with positive scale")
    manifest: dict[str, Any] = {
        "schema": PROBE_SCHEMA,
        "probe_version": probe_version,
        "model": dict(model),
        "readout": {
            "layer_id": int(layer_id),
            "prompt_template": prompt_template,
            "token_index": int(token_index),
        },
        "scorer": {
            "kind": "logistic_linear",
            "mean": probe.mean.tolist(),
            "scale": probe.scale.tolist(),
            "w": probe.w.tolist(),
            "b": float(probe.b),
        },
        "gate_passed": False,
        "research_only": True,
    }
    manifest[SHA_KEY] = probe_sha256(manifest)
    return manifest


def _extract_metadata_features(texts: Sequence[str]) -> np.ndarray:
    rows = []
    for text in texts:
        n_chars = max(len(text), 1)
        words = _WORD_RE.findall(text.lower())
        n_words = len(words)
        n_lines = text.count("\n") + 1
        n_digits = sum(ch.isdigit() for ch in text)
        n_upper = sum(ch.isupper() for ch in text)
        n_punct = sum(not (ch.isalnum() or ch.isspace()) for ch in text)
        n_fences = text.count("```") // 2
        rows.append(
            [
                math.log1p(len(text)),
                math.log1p(n_words),
                math.log1p(n_lines),
                n_digits / n_chars,
                n_upper / n_chars,
                n_punct / n_chars,
                float(n_fences),
                float(len(set(words))) / max(n_words, 1),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _tokenize_ngrams(text: str) -> list[str]:
    words = _WORD_RE.findall(text.lower())
    bigrams = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
    return words + bigrams


def _fit_transform_tfidf(
    train_texts: Sequence[str],
    eval_texts: Sequence[str],
    *,
    max_features: int = 256,
    max_df_ratio: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit deterministic TF-IDF vocabulary strictly on ``train_texts`` and transform both splits."""
    train_tokens = [_tokenize_ngrams(t) for t in train_texts]
    df: Counter[str] = Counter()
    for toks in train_tokens:
        df.update(set(toks))
    n_docs = len(train_texts)
    if n_docs >= 4:
        max_df = max(1, int(math.floor(max_df_ratio * n_docs)))
        candidates = [(term, cnt) for term, cnt in df.items() if cnt <= max_df]
    else:
        candidates = list(df.items())
    if not candidates:
        return (
            np.zeros((len(train_texts), 0), dtype=np.float64),
            np.zeros((len(eval_texts), 0), dtype=np.float64),
        )
    # Deterministic tie-breaking across PYTHONHASHSEED via (-df, term).
    candidates.sort(key=lambda kv: (-kv[1], kv[0]))
    vocab_terms = [term for term, _ in candidates[:max_features]]
    index = {term: i for i, term in enumerate(vocab_terms)}
    idf = np.asarray(
        [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in vocab_terms],
        dtype=np.float64,
    )

    def encode(token_lists: Sequence[list[str]]) -> np.ndarray:
        mat = np.zeros((len(token_lists), len(vocab_terms)), dtype=np.float64)
        for row_idx, toks in enumerate(token_lists):
            if not toks:
                continue
            counts = Counter(toks)
            for term, cnt in counts.items():
                col = index.get(term)
                if col is not None:
                    mat[row_idx, col] = (1.0 + math.log(cnt)) * idf[col]
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        return mat

    eval_tokens = [_tokenize_ngrams(t) for t in eval_texts]
    return encode(train_tokens), encode(eval_tokens)


def _validate_binary_scores(
    y_true: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape or len(y) == 0:
        raise ValueError(
            "y_true and scores must be non-empty 1-D arrays of equal length"
        )
    if not set(y.tolist()) <= {0, 1}:
        raise ValueError("y_true must contain only binary labels 0 and 1")
    if not np.isfinite(s).all():
        raise ValueError("scores must contain only finite values")
    return y, s


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware AUROC via average ranks."""
    y, s = _validate_binary_scores(y_true, scores)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("auroc requires both positive and negative examples")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def auprc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Tie-grouped Average Precision (order-invariant on equal scores)."""
    y, s = _validate_binary_scores(y_true, scores)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        raise ValueError("auprc requires at least one positive example")
    order = np.argsort(-s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    tp = 0.0
    total = 0.0
    ap = 0.0
    prev_recall = 0.0
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        tp += float(np.sum(sorted_y[i:j] == 1))
        total += float(j - i)
        recall = tp / n_pos
        precision = tp / total
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return ap


def brier_and_ece(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, float]:
    y_bin, p_raw = _validate_binary_scores(y_true, probs)
    y = y_bin.astype(np.float64)
    p = np.clip(p_raw, 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(p[mask])) - float(np.mean(y[mask]))
            )
    return brier, float(ece)


def _grouped_stratified_folds(
    labels: np.ndarray,
    groups: Sequence[str],
    n_folds: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if len(groups) != len(labels):
        raise ValueError("groups length must match y")
    by_group: dict[str, list[int]] = {}
    for idx, grp in enumerate(groups):
        by_group.setdefault(str(grp), []).append(idx)
    unique_groups = sorted(by_group)
    if len(unique_groups) < 2:
        raise ValueError("need at least 2 distinct groups for grouped CV")
    eff_folds = min(int(n_folds), len(unique_groups))
    perm = rng.permutation(len(unique_groups))
    ordered_groups = [unique_groups[i] for i in perm]
    ordered_groups.sort(key=lambda g: -len(by_group[g]))
    buckets: list[list[int]] = [[] for _ in range(eff_folds)]
    pos_counts = [0] * eff_folds
    for grp in ordered_groups:
        members = by_group[grp]
        g_pos = sum(int(labels[m] == 1) for m in members)
        target_f = min(
            range(eff_folds),
            key=lambda f: (pos_counts[f], len(buckets[f]), f),
        )
        buckets[target_f].extend(members)
        pos_counts[target_f] += g_pos
    all_idx = np.arange(len(labels))
    splits = []
    for f in range(eff_folds):
        val = np.sort(np.asarray(buckets[f], dtype=np.int64))
        train = np.setdiff1d(all_idx, val, assume_unique=True)
        if len(set(labels[train].tolist())) < 2:
            raise ValueError(
                "grouped split produced a training fold missing a class; reduce n_folds"
            )
        splits.append((train, val))
    return splits


def stratified_folds(
    y: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified (and optionally group-isolated) CV splits."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    labels = np.asarray(y, dtype=np.int64)
    if labels.ndim != 1 or not set(labels.tolist()) <= {0, 1}:
        raise ValueError("y must be a 1-D binary label array")
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError("need at least 2 positives and 2 negatives for stratified CV")
    rng = np.random.default_rng(seed)
    if groups is not None:
        return _grouped_stratified_folds(labels, groups, n_folds, rng)

    eff_folds = min(int(n_folds), len(pos), len(neg))
    pos_perm = rng.permutation(pos)
    neg_perm = rng.permutation(neg)
    buckets: list[list[int]] = [[] for _ in range(eff_folds)]
    for idx, item in enumerate(pos_perm):
        buckets[idx % eff_folds].append(int(item))
    for idx, item in enumerate(neg_perm):
        buckets[idx % eff_folds].append(int(item))
    all_idx = np.arange(len(labels))
    splits = []
    for f in range(eff_folds):
        val = np.sort(np.asarray(buckets[f], dtype=np.int64))
        train = np.setdiff1d(all_idx, val, assume_unique=True)
        splits.append((train, val))
    return splits


def paired_bootstrap_auroc_diff(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    n_resamples: int = 400,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> tuple[float, float]:
    """95% paired bootstrap CI for ``auroc(a) - auroc(b)`` (cluster bootstrap when grouped)."""
    y, sa = _validate_binary_scores(y_true, scores_a)
    _, sb = _validate_binary_scores(y_true, scores_b)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("y_true must contain both positive and negative examples")
    rng = np.random.default_rng(seed)
    if groups is not None:
        if len(groups) != len(y):
            raise ValueError("groups length must match y_true")
        grouped_lists: dict[str, list[int]] = {}
        for idx, grp in enumerate(groups):
            grouped_lists.setdefault(str(grp), []).append(idx)
        clusters = [
            np.asarray(grouped_lists[g], dtype=np.int64) for g in sorted(grouped_lists)
        ]
        n_clusters = len(clusters)
        diffs_list: list[float] = []
        attempts = 0
        max_attempts = max(n_resamples * 10, 100)
        while len(diffs_list) < n_resamples and attempts < max_attempts:
            attempts += 1
            chosen = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([clusters[int(c)] for c in chosen])
            y_draw = y[idx]
            if np.any(y_draw == 1) and np.any(y_draw == 0):
                diffs_list.append(auroc(y_draw, sa[idx]) - auroc(y_draw, sb[idx]))
        if not diffs_list:
            raise ValueError("cluster bootstrap could not draw both classes")
        lo, hi = np.percentile(np.asarray(diffs_list, dtype=np.float64), [2.5, 97.5])
        return float(lo), float(hi)

    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = np.concatenate(
            [
                rng.choice(pos, size=len(pos), replace=True),
                rng.choice(neg, size=len(neg), replace=True),
            ]
        )
        diffs[i] = auroc(y[idx], sa[idx]) - auroc(y[idx], sb[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def _select_precision_threshold(
    y_gate: np.ndarray,
    scores: np.ndarray,
    precision_floor: float,
    min_support: int = 2,
) -> float:
    """Select the lowest score threshold achieving ``precision >= precision_floor`` in O(N log N)."""
    order = np.argsort(-scores, kind="mergesort")
    sorted_s = scores[order]
    sorted_y = y_gate[order]
    tp = 0
    total = 0
    best_thresh = math.inf
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        tp += int(np.sum(sorted_y[i:j] == 1))
        total += j - i
        if total >= min_support and (tp / total) >= precision_floor:
            best_thresh = float(sorted_s[i])
        i = j
    return best_thresh


def _try_inner_folds(
    y_tr: np.ndarray,
    groups_tr: Sequence[str] | None,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]] | None:
    min_cls = min(int(np.sum(y_tr == 1)), int(np.sum(y_tr == 0)))
    if min_cls < 2:
        return None
    for k in range(min(3, min_cls), 1, -1):
        try:
            return stratified_folds(y_tr, n_folds=k, seed=seed, groups=groups_tr)
        except ValueError:
            continue
    return None


def _fit_text_and_act_logits(
    prompt_texts: Sequence[str],
    meta: np.ndarray,
    acts: np.ndarray,
    y: np.ndarray,
    g_tr: np.ndarray,
    g_va: np.ndarray,
    *,
    text_l2_reg: float,
    act_l2_reg: float,
    pca_components: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    tf_tr, tf_va = _fit_transform_tfidf(
        [prompt_texts[i] for i in g_tr], [prompt_texts[i] for i in g_va]
    )
    p_tx = fit_linear_probe(
        np.concatenate([meta[g_tr], tf_tr], axis=1), y[g_tr], l2_reg=text_l2_reg
    )
    p_ac = fit_linear_probe(
        acts[g_tr], y[g_tr], l2_reg=act_l2_reg, pca_components=pca_components
    )
    return (
        p_tx.decision_logits(np.concatenate([meta[g_va], tf_va], axis=1)),
        p_ac.decision_logits(acts[g_va]),
    )


def _calibrate_fused_inner_fold(
    prompt_texts: Sequence[str],
    meta: np.ndarray,
    acts: np.ndarray,
    y: np.ndarray,
    g_itr: np.ndarray,
    g_iva: np.ndarray,
    *,
    text_l2_reg: float,
    act_l2_reg: float,
    pca_components: int | None,
    groups: Sequence[str] | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Score g_iva strictly out-of-sample using a stacker fitted only inside g_itr."""
    groups_itr = [groups[i] for i in g_itr] if groups is not None else None
    sub_folds = _try_inner_folds(y[g_itr], groups_itr, seed=seed)
    if sub_folds is None:
        return None
    sub_tx = np.empty(len(g_itr), dtype=np.float64)
    sub_ac = np.empty(len(g_itr), dtype=np.float64)
    for str_i, sva_i in sub_folds:
        tx_l, ac_l = _fit_text_and_act_logits(
            prompt_texts,
            meta,
            acts,
            y,
            g_itr[str_i],
            g_itr[sva_i],
            text_l2_reg=text_l2_reg,
            act_l2_reg=act_l2_reg,
            pca_components=pca_components,
        )
        sub_tx[sva_i] = tx_l
        sub_ac[sva_i] = ac_l
    stacker = fit_linear_probe(np.column_stack([sub_tx, sub_ac]), y[g_itr], l2_reg=1.0)
    iva_tx, iva_ac = _fit_text_and_act_logits(
        prompt_texts,
        meta,
        acts,
        y,
        g_itr,
        g_iva,
        text_l2_reg=text_l2_reg,
        act_l2_reg=act_l2_reg,
        pca_components=pca_components,
    )
    return (
        stacker.predict_proba(np.column_stack([iva_tx, iva_ac])),
        iva_tx,
        iva_ac,
    )


def _calibrate_fold_probs(
    prompt_texts: Sequence[str],
    meta: np.ndarray,
    acts: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    inner: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    arm: str,
    text_l2_reg: float,
    act_l2_reg: float,
    pca_components: int | None,
    groups: Sequence[str] | None,
    seed: int,
) -> tuple[np.ndarray | None, np.ndarray]:
    y_tr = y[tr]
    inner_probs = np.empty(len(tr), dtype=np.float64)
    if arm == "use_fused_text_plus_activation":
        inner_tx = np.empty(len(tr), dtype=np.float64)
        inner_ac = np.empty(len(tr), dtype=np.float64)
        for sub_idx, (itr, iva) in enumerate(inner):
            cal_out = _calibrate_fused_inner_fold(
                prompt_texts,
                meta,
                acts,
                y,
                tr[itr],
                tr[iva],
                text_l2_reg=text_l2_reg,
                act_l2_reg=act_l2_reg,
                pca_components=pca_components,
                groups=groups,
                seed=seed + 50 + sub_idx,
            )
            if cal_out is None:
                return None, np.empty(0, dtype=np.float64)
            cal_probs, tx_l, ac_l = cal_out
            inner_probs[iva] = cal_probs
            inner_tx[iva] = tx_l
            inner_ac[iva] = ac_l
        stacker_full = fit_linear_probe(
            np.column_stack([inner_tx, inner_ac]), y_tr, l2_reg=1.0
        )
        va_tx, va_ac = _fit_text_and_act_logits(
            prompt_texts,
            meta,
            acts,
            y,
            tr,
            va,
            text_l2_reg=text_l2_reg,
            act_l2_reg=act_l2_reg,
            pca_components=pca_components,
        )
        return inner_probs, stacker_full.predict_proba(np.column_stack([va_tx, va_ac]))

    for itr, iva in inner:
        g_tr, g_va = tr[itr], tr[iva]
        if arm == "use_activation_probe":
            p = fit_linear_probe(
                acts[g_tr], y[g_tr], l2_reg=act_l2_reg, pca_components=pca_components
            )
            inner_probs[iva] = p.predict_proba(acts[g_va])
        else:
            tf_tr, tf_va = _fit_transform_tfidf(
                [prompt_texts[i] for i in g_tr], [prompt_texts[i] for i in g_va]
            )
            p_tx = fit_linear_probe(
                np.concatenate([meta[g_tr], tf_tr], axis=1), y[g_tr], l2_reg=text_l2_reg
            )
            inner_probs[iva] = p_tx.predict_proba(
                np.concatenate([meta[g_va], tf_va], axis=1)
            )
    if arm == "use_activation_probe":
        p_full = fit_linear_probe(
            acts[tr], y_tr, l2_reg=act_l2_reg, pca_components=pca_components
        )
        return inner_probs, p_full.predict_proba(acts[va])
    tf_tr, tf_va = _fit_transform_tfidf(
        [prompt_texts[i] for i in tr], [prompt_texts[i] for i in va]
    )
    p_tx_full = fit_linear_probe(
        np.concatenate([meta[tr], tf_tr], axis=1), y_tr, l2_reg=text_l2_reg
    )
    return inner_probs, p_tx_full.predict_proba(
        np.concatenate([meta[va], tf_va], axis=1)
    )


def _nested_calibrated_gated_fraction(
    prompt_texts: Sequence[str],
    meta: np.ndarray,
    acts: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    arm: str,
    target_name: str,
    precision_floor: float,
    text_l2_reg: float,
    act_l2_reg: float,
    pca_components: int | None,
    groups: Sequence[str] | None,
    seed: int,
) -> tuple[float, bool]:
    """Strictly leak-free held-out gated fraction using the exact evaluated arm per fold."""
    gated = 0
    evaluated = 0
    for fold_idx, (tr, va) in enumerate(folds):
        y_tr = y[tr]
        groups_tr = [groups[i] for i in tr] if groups is not None else None
        inner = _try_inner_folds(y_tr, groups_tr, seed=seed + 300 + fold_idx)
        if inner is None:
            continue
        inner_probs, val_probs = _calibrate_fold_probs(
            prompt_texts,
            meta,
            acts,
            y,
            tr,
            va,
            inner,
            arm=arm,
            text_l2_reg=text_l2_reg,
            act_l2_reg=act_l2_reg,
            pca_components=pca_components,
            groups=groups,
            seed=seed + 500 + fold_idx * 10,
        )
        if inner_probs is None:
            continue
        if target_name == "solvable":
            y_cal, cal_scores, val_scores = 1 - y_tr, 1.0 - inner_probs, 1.0 - val_probs
        else:
            y_cal, cal_scores, val_scores = y_tr, inner_probs, val_probs
        thresh = _select_precision_threshold(y_cal, cal_scores, precision_floor)
        if math.isfinite(thresh):
            gated += int(np.sum(val_scores >= thresh))
        evaluated += len(va)

    if evaluated == 0:
        logger.warning(
            "savings calibration skipped for target=%s: insufficient support for inner CV",
            target_name,
        )
        return 0.0, False
    full_coverage = evaluated == len(y)
    if not full_coverage:
        logger.warning(
            "savings calibration covered %d/%d samples for target=%s",
            evaluated,
            len(y),
            target_name,
        )
    return gated / float(evaluated), full_coverage


@dataclass
class ArmMetrics:
    auroc: float
    auprc: float
    brier: float
    ece: float
    oof_probs: list[float]


@dataclass
class ProbeGateResult:
    target_name: str
    n_samples: int
    n_positive: int
    n_folds: int
    text_baseline: ArmMetrics
    activation_probe: ArmMetrics
    fused_probe: ArmMetrics
    delta_auroc_activation_vs_text: float
    delta_auroc_activation_ci95: tuple[float, float]
    delta_auroc_fused_vs_text: float
    delta_auroc_fused_ci95: tuple[float, float]
    recommendation: str
    fused_stacker_fitted: bool = True


@dataclass
class TurnLiftResult:
    target_name: str
    gated_arm: str
    turn0_auroc: float
    turn_prefix_auroc: float
    turn0_fused_auroc: float
    turn_prefix_fused_auroc: float
    delta_auroc_prefix_vs_turn0: float
    delta_auroc_prefix_vs_text: float
    prefix_token_fraction: float
    estimated_rollout_token_savings: float
    savings_calibrated: bool = True


def _evaluate_arm_oof(
    features_fn: FoldFeaturesFn,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    l2_reg: float,
    pca_components: int | None = None,
) -> tuple[ArmMetrics, np.ndarray]:
    oof_logits = np.empty(len(y), dtype=np.float64)
    oof_probs = np.empty(len(y), dtype=np.float64)
    for train_idx, val_idx in folds:
        x_tr, x_va = features_fn(train_idx, val_idx)
        probe = fit_linear_probe(
            x_tr, y[train_idx], l2_reg=l2_reg, pca_components=pca_components
        )
        oof_logits[val_idx] = probe.decision_logits(x_va)
        oof_probs[val_idx] = probe.predict_proba(x_va)
    brier, ece = brier_and_ece(y, oof_probs)
    metrics = ArmMetrics(
        auroc=auroc(y, oof_logits),
        auprc=auprc(y, oof_logits),
        brier=brier,
        ece=ece,
        oof_probs=oof_probs.tolist(),
    )
    return metrics, oof_logits


def _nested_fused_oof(
    prompt_texts: Sequence[str],
    meta: np.ndarray,
    acts: np.ndarray,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    text_oof_logits: np.ndarray,
    act_oof_logits: np.ndarray,
    text_l2_reg: float,
    act_l2_reg: float,
    pca_components: int | None,
    groups: Sequence[str] | None,
    seed: int,
) -> tuple[ArmMetrics, np.ndarray, bool]:
    """Leak-free level-2 stacking: reuses outer-fold arm logits and respects groups in inner CV."""
    oof_logits = np.empty(len(y), dtype=np.float64)
    oof_probs = np.empty(len(y), dtype=np.float64)
    inner_plan: list[list[tuple[np.ndarray, np.ndarray]] | None] = [
        _try_inner_folds(
            y[tr],
            [groups[i] for i in tr] if groups is not None else None,
            seed=seed + 100 + fold_idx,
        )
        for fold_idx, (tr, _) in enumerate(folds)
    ]
    can_stack_all_folds = all(p is not None for p in inner_plan)
    if not can_stack_all_folds:
        logger.warning(
            "fused level-2 stacker unavailable (insufficient minority/group support for inner CV); "
            "using uncalibrated equal-weight logit average and disabling fused recommendation"
        )

    for fold_idx, (tr, va) in enumerate(folds):
        y_tr = y[tr]
        f_va = np.column_stack([text_oof_logits[va], act_oof_logits[va]])
        inner_folds = inner_plan[fold_idx]
        if can_stack_all_folds and inner_folds is not None:
            inner_tx = np.empty(len(tr), dtype=np.float64)
            inner_ac = np.empty(len(tr), dtype=np.float64)
            for itr, iva in inner_folds:
                tx_l, ac_l = _fit_text_and_act_logits(
                    prompt_texts,
                    meta,
                    acts,
                    y,
                    tr[itr],
                    tr[iva],
                    text_l2_reg=text_l2_reg,
                    act_l2_reg=act_l2_reg,
                    pca_components=pca_components,
                )
                inner_tx[iva] = tx_l
                inner_ac[iva] = ac_l
            f_tr = np.column_stack([inner_tx, inner_ac])
            stacker = fit_linear_probe(f_tr, y_tr, l2_reg=1.0)
            oof_logits[va] = stacker.decision_logits(f_va)
            oof_probs[va] = stacker.predict_proba(f_va)
        else:
            # Uniform fallback across all folds when minority class/groups cannot support inner CV.
            tx_full_tr, _ = _fit_transform_tfidf(
                [prompt_texts[i] for i in tr], [prompt_texts[i] for i in va]
            )
            x_tx_tr = np.concatenate([meta[tr], tx_full_tr], axis=1)
            p_tx_full = fit_linear_probe(x_tx_tr, y_tr, l2_reg=text_l2_reg)
            p_ac_full = fit_linear_probe(
                acts[tr], y_tr, l2_reg=act_l2_reg, pca_components=pca_components
            )
            tr_tx = p_tx_full.decision_logits(x_tx_tr)
            tr_ac = p_ac_full.decision_logits(acts[tr])
            sd_tx = float(np.std(tr_tx)) if float(np.std(tr_tx)) > 1e-8 else 1.0
            sd_ac = float(np.std(tr_ac)) if float(np.std(tr_ac)) > 1e-8 else 1.0
            z_avg = 0.5 * (
                (f_va[:, 0] - float(np.mean(tr_tx))) / sd_tx
                + (f_va[:, 1] - float(np.mean(tr_ac))) / sd_ac
            )
            p_base = float(np.clip(np.mean(y_tr), 1e-4, 1.0 - 1e-4))
            calibrated_logit = z_avg + math.log(p_base / (1.0 - p_base))
            oof_logits[va] = calibrated_logit
            oof_probs[va] = np.exp(-np.logaddexp(0.0, -calibrated_logit))

    brier, ece = brier_and_ece(y, oof_probs)
    metrics = ArmMetrics(
        auroc=auroc(y, oof_logits),
        auprc=auprc(y, oof_logits),
        brier=brier,
        ece=ece,
        oof_probs=oof_probs.tolist(),
    )
    return metrics, oof_logits, can_stack_all_folds


def evaluate_text_baseline_gate(
    prompt_texts: Sequence[str],
    activation_features: np.ndarray,
    y_true: np.ndarray,
    *,
    target_name: str,
    n_folds: int = 5,
    seed: int = 0,
    l2_reg: float = 10.0,
    text_l2_reg: float = 5.0,
    pca_components: int | None = None,
    min_lift: float = 0.02,
    extra_metadata: np.ndarray | None = None,
    groups: Sequence[str] | None = None,
) -> ProbeGateResult:
    """Compare activation probe against strict Day-1 TF-IDF + metadata on identical CV folds."""
    n = len(prompt_texts)
    y = np.asarray(y_true, dtype=np.int64)
    acts = np.asarray(activation_features, dtype=np.float64)
    if acts.ndim != 2 or acts.shape[0] != n or y.ndim != 1 or y.shape[0] != n:
        raise ValueError("prompt_texts, activation_features, and y_true must align")
    meta = _extract_metadata_features(prompt_texts)
    if extra_metadata is not None:
        extra = np.asarray(extra_metadata, dtype=np.float64)
        if extra.ndim != 2 or extra.shape[0] != n:
            raise ValueError("extra_metadata must be [N, M] aligned with prompt_texts")
        meta = np.concatenate([meta, extra], axis=1)

    folds = stratified_folds(y, n_folds=n_folds, seed=seed, groups=groups)

    def text_fn(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tf_tr, tf_va = _fit_transform_tfidf(
            [prompt_texts[i] for i in tr], [prompt_texts[i] for i in va]
        )
        return (
            np.concatenate([meta[tr], tf_tr], axis=1),
            np.concatenate([meta[va], tf_va], axis=1),
        )

    def act_fn(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return acts[tr], acts[va]

    text_m, text_logits = _evaluate_arm_oof(text_fn, y, folds, l2_reg=text_l2_reg)
    act_m, act_logits = _evaluate_arm_oof(
        act_fn, y, folds, l2_reg=l2_reg, pca_components=pca_components
    )
    fused_m, fused_logits, fused_stacker_fitted = _nested_fused_oof(
        prompt_texts,
        meta,
        acts,
        y,
        folds,
        text_oof_logits=text_logits,
        act_oof_logits=act_logits,
        text_l2_reg=text_l2_reg,
        act_l2_reg=l2_reg,
        pca_components=pca_components,
        groups=groups,
        seed=seed,
    )

    d_act = act_m.auroc - text_m.auroc
    ci_act = paired_bootstrap_auroc_diff(
        y, act_logits, text_logits, seed=seed, groups=groups
    )
    d_fus = fused_m.auroc - text_m.auroc
    ci_fus = paired_bootstrap_auroc_diff(
        y, fused_logits, text_logits, seed=seed + 1, groups=groups
    )

    fus_wins = fused_stacker_fitted and (ci_fus[0] > min_lift)
    act_wins = ci_act[0] > min_lift
    if fus_wins and act_wins:
        rec = (
            "use_fused_text_plus_activation"
            if fused_m.auroc >= act_m.auroc
            else "use_activation_probe"
        )
    elif fus_wins:
        rec = "use_fused_text_plus_activation"
    elif act_wins:
        rec = "use_activation_probe"
    else:
        rec = "ship_text_baseline"

    return ProbeGateResult(
        target_name=target_name,
        n_samples=n,
        n_positive=int(np.sum(y == 1)),
        n_folds=len(folds),
        text_baseline=text_m,
        activation_probe=act_m,
        fused_probe=fused_m,
        delta_auroc_activation_vs_text=float(d_act),
        delta_auroc_activation_ci95=ci_act,
        delta_auroc_fused_vs_text=float(d_fus),
        delta_auroc_fused_ci95=ci_fus,
        recommendation=rec,
        fused_stacker_fitted=fused_stacker_fitted,
    )


def evaluate_turn_prefix_lift(
    prompt_texts: Sequence[str],
    turn0_features: np.ndarray,
    prefix_features: np.ndarray,
    y_true: np.ndarray,
    *,
    target_name: str,
    prefix_token_fraction: float,
    precision_floor: float = 0.85,
    n_folds: int = 5,
    seed: int = 0,
    l2_reg: float = 10.0,
    text_l2_reg: float = 5.0,
    pca_components: int | None = None,
    extra_metadata: np.ndarray | None = None,
    groups: Sequence[str] | None = None,
    prefix_gate_result: ProbeGateResult | None = None,
) -> TurnLiftResult:
    """Measure AUROC lift of early-turn prefix activations over Turn-0 and text, plus held-out savings.

    For ``too_easy`` and ``unsolvable``, gating aborts/fast-passes predicted positives
    (``y == 1``); for ``solvable``, gating aborts predicted unsolvable tasks (``y == 0``)
    so solvable prompts are kept running rather than counted as skipped.
    """
    if not 0.0 <= prefix_token_fraction < 1.0:
        raise ValueError("prefix_token_fraction must lie in [0, 1)")
    g0 = evaluate_text_baseline_gate(
        prompt_texts,
        turn0_features,
        y_true,
        target_name=target_name,
        n_folds=n_folds,
        seed=seed,
        l2_reg=l2_reg,
        text_l2_reg=text_l2_reg,
        pca_components=pca_components,
        extra_metadata=extra_metadata,
        groups=groups,
    )
    gp = (
        prefix_gate_result
        if prefix_gate_result is not None
        else evaluate_text_baseline_gate(
            prompt_texts,
            prefix_features,
            y_true,
            target_name=target_name,
            n_folds=n_folds,
            seed=seed,
            l2_reg=l2_reg,
            text_l2_reg=text_l2_reg,
            pca_components=pca_components,
            extra_metadata=extra_metadata,
            groups=groups,
        )
    )
    y = np.asarray(y_true, dtype=np.int64)
    folds = stratified_folds(y, n_folds=n_folds, seed=seed, groups=groups)
    meta = _extract_metadata_features(prompt_texts)
    if extra_metadata is not None:
        meta = np.concatenate(
            [meta, np.asarray(extra_metadata, dtype=np.float64)], axis=1
        )
    eff_prefix_frac = (
        0.0
        if gp.recommendation == "ship_text_baseline"
        else float(prefix_token_fraction)
    )
    gated_frac, savings_calibrated = _nested_calibrated_gated_fraction(
        prompt_texts,
        meta,
        np.asarray(prefix_features, dtype=np.float64),
        y,
        folds,
        arm=gp.recommendation,
        target_name=target_name,
        precision_floor=precision_floor,
        text_l2_reg=text_l2_reg,
        act_l2_reg=l2_reg,
        pca_components=pca_components,
        groups=groups,
        seed=seed,
    )
    savings = gated_frac * (1.0 - eff_prefix_frac)
    return TurnLiftResult(
        target_name=target_name,
        gated_arm=gp.recommendation,
        turn0_auroc=g0.activation_probe.auroc,
        turn_prefix_auroc=gp.activation_probe.auroc,
        turn0_fused_auroc=g0.fused_probe.auroc,
        turn_prefix_fused_auroc=gp.fused_probe.auroc,
        delta_auroc_prefix_vs_turn0=gp.activation_probe.auroc
        - g0.activation_probe.auroc,
        delta_auroc_prefix_vs_text=gp.fused_probe.auroc - gp.text_baseline.auroc,
        prefix_token_fraction=eff_prefix_frac,
        estimated_rollout_token_savings=float(savings),
        savings_calibrated=savings_calibrated,
    )


@dataclass
class SolvabilityProbeOutput(BaseAnalysisOutput):
    schema: str
    pool_config: dict[str, Any]
    activation_source: str = "base"
    gate_results: dict[str, ProbeGateResult] = field(default_factory=dict)
    turn_lift: dict[str, TurnLiftResult] = field(default_factory=dict)

    def to_ax_metrics(self) -> dict[str, float]:
        """Flat numeric metrics keyed for adaptive experimentation sweeps."""
        out: dict[str, float] = {}
        for name, res in self.gate_results.items():
            out[f"{name}_text_auroc"] = res.text_baseline.auroc
            out[f"{name}_act_auroc"] = res.activation_probe.auroc
            out[f"{name}_fused_auroc"] = res.fused_probe.auroc
            out[f"{name}_delta_act_vs_text"] = res.delta_auroc_activation_vs_text
            out[f"{name}_delta_fused_vs_text"] = res.delta_auroc_fused_vs_text
        for name, lift in self.turn_lift.items():
            out[f"{name}_prefix_lift_vs_turn0"] = lift.delta_auroc_prefix_vs_turn0
            out[f"{name}_rollout_token_savings"] = lift.estimated_rollout_token_savings
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "pool_config": self.pool_config,
            "activation_source": self.activation_source,
            "gate_results": {k: asdict(v) for k, v in self.gate_results.items()},
            "turn_lift": {k: asdict(v) for k, v in self.turn_lift.items()},
        }


class SolvabilityProbeNode(BaseAnalysisNode):
    """PrivacyGuard analysis node evaluating pass@k linear probes against Day-1 text baselines."""

    def __init__(
        self,
        analysis_input: GlassBoxActivationInput,
        prompt_texts: Sequence[str],
        targets: PassKTargets,
        *,
        pool_config: PoolConfig | None = None,
        target_names: Sequence[str] = ("too_easy", "unsolvable", "solvable"),
        prefix_input: GlassBoxActivationInput | None = None,
        prefix_token_fraction: float = 0.1,
        extra_metadata: np.ndarray | None = None,
        extra_activation_features: np.ndarray | None = None,
        groups: Sequence[str] | None = None,
        n_folds: int = 5,
        seed: int = 0,
    ) -> None:
        super().__init__(analysis_input=analysis_input)
        n = len(analysis_input.rows)
        if len(prompt_texts) != n or len(targets.n_pass) != n:
            raise ValueError(
                "analysis_input, prompt_texts, and targets must have equal length"
            )
        if n_folds < 2:
            raise ValueError(f"n_folds must be >= 2, got {n_folds}")
        if not 0.0 <= prefix_token_fraction < 1.0:
            raise ValueError("prefix_token_fraction must lie in [0, 1)")
        cfg = pool_config or PoolConfig(
            mode="single_layer", layer_ids=(analysis_input.layer_ids[-1],)
        )
        cfg.validate(analysis_input.layer_ids)
        if prefix_input is not None:
            if prefix_input.model != analysis_input.model:
                raise ValueError("prefix_input model must match analysis_input model")
            if [r.task_id for r in prefix_input.rows] != [
                r.task_id for r in analysis_input.rows
            ]:
                raise ValueError(
                    "prefix_input task_ids must match analysis_input order"
                )
            cfg.validate(prefix_input.layer_ids)
        for label, extra in (
            ("extra_metadata", extra_metadata),
            ("extra_activation_features", extra_activation_features),
        ):
            if extra is not None:
                arr = np.asarray(extra, dtype=np.float64)
                if arr.ndim != 2 or arr.shape[0] != n or not np.isfinite(arr).all():
                    raise ValueError(
                        f"{label} must be finite [N, F] aligned with input"
                    )
        if groups is not None and len(groups) != n:
            raise ValueError("groups length must match analysis_input")
        self._input = analysis_input
        self._prompt_texts = list(prompt_texts)
        self._targets = targets
        self._pool_config = cfg
        self._target_names = tuple(target_names)
        self._prefix_input = prefix_input
        self._prefix_token_fraction = float(prefix_token_fraction)
        self._extra_metadata = extra_metadata
        self._extra_activation_features = extra_activation_features
        self._groups = list(groups) if groups is not None else None
        self._n_folds = int(n_folds)
        self._seed = int(seed)

    def run_analysis(self) -> SolvabilityProbeOutput:
        base_feats = pool_activations(self._input, self._pool_config)
        if self._extra_activation_features is not None:
            base_feats = np.concatenate(
                [
                    base_feats,
                    np.asarray(self._extra_activation_features, dtype=np.float64),
                ],
                axis=1,
            )
        prefix_feats: np.ndarray | None = None
        if self._prefix_input is not None:
            prefix_feats = pool_activations(self._prefix_input, self._pool_config)
            if self._extra_activation_features is not None:
                prefix_feats = np.concatenate(
                    [
                        prefix_feats,
                        np.asarray(self._extra_activation_features, dtype=np.float64),
                    ],
                    axis=1,
                )

        gate_results: dict[str, ProbeGateResult] = {}
        turn_lift: dict[str, TurnLiftResult] = {}
        for name in self._target_names:
            y = self._targets.binary_target(name)
            try:
                stratified_folds(
                    y, n_folds=self._n_folds, seed=self._seed, groups=self._groups
                )
            except ValueError as exc:
                logger.warning(
                    "skipping target=%s: unable to form valid CV splits (%s)",
                    name,
                    exc,
                )
                continue
            eval_feats = prefix_feats if prefix_feats is not None else base_feats
            gate_res = evaluate_text_baseline_gate(
                self._prompt_texts,
                eval_feats,
                y,
                target_name=name,
                n_folds=self._n_folds,
                seed=self._seed,
                l2_reg=self._pool_config.l2_reg,
                pca_components=self._pool_config.pca_components,
                extra_metadata=self._extra_metadata,
                groups=self._groups,
            )
            gate_results[name] = gate_res
            if prefix_feats is not None:
                turn_lift[name] = evaluate_turn_prefix_lift(
                    self._prompt_texts,
                    base_feats,
                    prefix_feats,
                    y,
                    target_name=name,
                    prefix_token_fraction=self._prefix_token_fraction,
                    n_folds=self._n_folds,
                    seed=self._seed,
                    l2_reg=self._pool_config.l2_reg,
                    pca_components=self._pool_config.pca_components,
                    extra_metadata=self._extra_metadata,
                    groups=self._groups,
                    prefix_gate_result=gate_res,
                )

        return SolvabilityProbeOutput(
            schema=PROBE_EVAL_SCHEMA,
            pool_config=asdict(self._pool_config),
            activation_source="prefix" if prefix_feats is not None else "base",
            gate_results=gate_results,
            turn_lift=turn_lift,
        )
