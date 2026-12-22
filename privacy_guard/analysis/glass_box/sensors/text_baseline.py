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

"""Zero-GPU text and metadata baseline gate for white-box forward-pass sensors.

Before allocating accelerator budget to white-box probes or forward-pass sensors,
every target (e.g., all-pass / too-easy, zero-pass / unsolvable, or solvability)
is evaluated on identical group-stratified out-of-fold splits against a
lightweight TF-IDF + surface/metadata linear baseline. Pure NumPy/stdlib so it
runs with no extra third-party dependencies.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


@dataclass(frozen=True)
class BinaryEvalMetrics:
    """Held-out binary prediction quality metrics."""

    auroc: float
    auprc: float
    brier: float
    n_samples: int
    n_positive: int


@dataclass(frozen=True)
class BaselineGateReport:
    """Side-by-side out-of-fold comparison of text/metadata vs white-box sensors."""

    target_name: str
    n_folds: int
    text_metadata_baseline: BinaryEvalMetrics
    forward_sensors_only: BinaryEvalMetrics
    combined_text_plus_sensors: BinaryEvalMetrics
    delta_auroc_sensors_vs_text: float
    delta_auroc_combined_vs_text: float
    beats_text_baseline: bool


def average_ranks(values: np.ndarray) -> np.ndarray:
    """Vectorized 1-based tie-averaged ascending ranks for a finite 1-D float array."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or not bool(np.isfinite(v).all()):
        raise ValueError("average_ranks expects a finite 1-D array")
    if v.size == 0:
        return np.empty(0, dtype=np.float64)
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts, dtype=np.float64)
    return (ends - (counts - 1.0) / 2.0)[inv]


def _as_strict_binary(values: Sequence[int] | np.ndarray) -> np.ndarray:
    """Validate that every label is an integer/bool 0 or 1 (rejecting floats like 0.6)."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.size == 0:
            raise ValueError("labels must be a non-empty 1-D array")
        if not (np.issubdtype(values.dtype, np.integer) or values.dtype == np.bool_):
            raise ValueError("labels must be integer or bool 0/1, not floating-point")
        y = values.astype(np.int64)
    else:
        if len(values) == 0:
            raise ValueError("labels must be non-empty")
        for v in values:
            if not isinstance(v, (bool, int, np.integer)):
                raise ValueError(f"label {v!r} must be integer/bool 0 or 1")
        y = np.asarray(values, dtype=np.int64)
    if set(y.tolist()) - {0, 1}:
        raise ValueError("labels must contain only 0 and 1")
    return y


def _validate_binary_inputs(
    labels: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    y = _as_strict_binary(labels)
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or len(y) != len(s):
        raise ValueError("labels and scores must be non-empty equal-length 1-D arrays")
    if not bool(np.isfinite(s).all()):
        raise ValueError("scores must be finite")
    return y, s


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC handling ties via average rank."""
    y, s = _validate_binary_inputs(labels, scores)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("binary_auroc requires both positive and negative labels")
    ranks = average_ranks(s)
    pos_rank_sum = float(ranks[y == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Order-invariant step-wise average precision (AUPRC) collapsing tied scores."""
    y, s = _validate_binary_inputs(labels, scores)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("binary_auprc requires at least one positive label")
    order = np.argsort(-s, kind="mergesort")
    sorted_s = s[order]
    sorted_y = y[order]
    cum_tp = np.cumsum(sorted_y)
    distinct = np.r_[np.flatnonzero(np.diff(sorted_s) != 0.0), len(sorted_s) - 1]
    tp = cum_tp[distinct]
    delta_recall = np.diff(np.r_[0, tp]) / float(n_pos)
    precision = tp / (distinct + 1).astype(np.float64)
    return float(np.sum(delta_recall * precision))


def evaluate_binary_predictions(
    labels: np.ndarray, probs: np.ndarray
) -> BinaryEvalMetrics:
    y, s = _validate_binary_inputs(labels, probs)
    p = np.clip(s, 0.0, 1.0)
    return BinaryEvalMetrics(
        auroc=binary_auroc(y, p),
        auprc=binary_auprc(y, p),
        brier=float(np.mean((p - y) ** 2)),
        n_samples=int(len(y)),
        n_positive=int((y == 1).sum()),
    )


def surface_text_features(
    texts: Sequence[str], prompt_tokens: Sequence[int]
) -> np.ndarray:
    """Cheap length and structural prompt features (zero accelerator cost)."""
    rows = []
    for text, n_tok in zip(texts, prompt_tokens, strict=True):
        n_char = max(len(text), 1)
        digits = sum(ch.isdigit() for ch in text)
        upper = sum(ch.isupper() for ch in text)
        punct = sum(not ch.isalnum() and not ch.isspace() for ch in text)
        lines = text.count("\n") + 1
        words = len(text.split())
        code_fences = text.count("```")
        inline_ticks = text.replace("```", "").count("`")
        rows.append(
            [
                float(n_tok),
                math.log1p(float(n_tok)),
                float(len(text)),
                float(words),
                float(lines),
                digits / n_char,
                upper / n_char,
                punct / n_char,
                float(code_fences),
                float(inline_ticks),
                float(text.count("?")),
            ]
        )
    return np.asarray(rows, dtype=np.float64)


def _tokenize_ngrams(text: str) -> list[str]:
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    if not tokens:
        return []
    bigrams = [f"{a} {b}" for a, b in zip(tokens[:-1], tokens[1:])]
    return tokens + bigrams


def _fit_tfidf(
    train_texts: Sequence[str], max_features: int = 256
) -> tuple[dict[str, int], np.ndarray]:
    if max_features == 0:
        return {}, np.zeros(0, dtype=np.float64)
    df: Counter[str] = Counter()
    tf_total: Counter[str] = Counter()
    for text in train_texts:
        grams = _tokenize_ngrams(text)
        tf_total.update(grams)
        df.update(set(grams))
    if not df:
        return {}, np.zeros(0, dtype=np.float64)
    ranked = sorted(df, key=lambda t: (-tf_total[t], t))[:max_features]
    vocab = {term: idx for idx, term in enumerate(ranked)}
    n_docs = float(len(train_texts))
    idf = np.asarray(
        [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in ranked],
        dtype=np.float64,
    )
    return vocab, idf


def _transform_tfidf(
    texts: Sequence[str], vocab: dict[str, int], idf: np.ndarray
) -> np.ndarray:
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float64)
    if not vocab:
        return mat
    for i, text in enumerate(texts):
        counts = Counter(_tokenize_ngrams(text))
        for term, cnt in counts.items():
            idx = vocab.get(term)
            if idx is not None:
                mat[i, idx] = (1.0 + math.log(float(cnt))) * idf[idx]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.where(norms > 0.0, mat / np.where(norms > 0.0, norms, 1.0), 0.0)


def _fit_predict_logistic_l2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 40,
) -> np.ndarray:
    """Standardized L2 logistic regression fit on train and evaluated on val."""
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    z_tr = (x_train - mean) / scale
    n, d = z_tr.shape
    if d == 0:
        p0 = float(np.clip(y_train.mean(), 1e-6, 1.0 - 1e-6))
        return np.full(x_val.shape[0], p0, dtype=np.float64)

    design = np.concatenate([z_tr, np.ones((n, 1), dtype=np.float64)], axis=1)
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.diag([l2] * d + [1e-6])
    y = y_train.astype(np.float64)

    for _ in range(max_iter):
        logits = np.clip(design @ theta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = design.T @ (probs - y) + reg @ theta
        weights = np.clip(probs * (1.0 - probs), 1e-6, 0.25)
        hess = (design.T * weights) @ design + reg
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    z_va = (x_val - mean) / scale
    val_logits = np.clip(z_va @ theta[:-1] + float(theta[-1]), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-val_logits))


def stratified_folds(
    labels: np.ndarray,
    n_folds: int,
    seed: int = 0,
    groups: Sequence[str] | None = None,
) -> np.ndarray:
    """Deterministic stratified (optionally group-keyed) fold assignments."""
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0 or set(y.tolist()) - {0, 1}:
        raise ValueError("labels must be a non-empty 1-D binary 0/1 array")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    if groups is None:
        group_keys = [str(i) for i in range(len(y))]
    else:
        if len(groups) != len(y):
            raise ValueError("groups length must match labels length")
        group_keys = [str(g) for g in groups]

    group_to_rows: dict[str, list[int]] = {}
    group_label: dict[str, int] = {}
    for idx, (g, lbl) in enumerate(zip(group_keys, y.tolist(), strict=True)):
        if g in group_label and group_label[g] != lbl:
            raise ValueError(f"inconsistent binary labels within group {g!r}")
        group_label[g] = lbl
        group_to_rows.setdefault(g, []).append(idx)

    pos_groups = sorted(g for g, lbl in group_label.items() if lbl == 1)
    neg_groups = sorted(g for g, lbl in group_label.items() if lbl == 0)
    if len(pos_groups) < n_folds or len(neg_groups) < n_folds:
        raise ValueError(
            f"need >= {n_folds} positive and negative groups; "
            f"got {len(pos_groups)} pos, {len(neg_groups)} neg"
        )
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=np.int64)
    for bucket in (pos_groups, neg_groups):
        order = rng.permutation(len(bucket))
        for rank, gi in enumerate(order):
            for row_idx in group_to_rows[bucket[int(gi)]]:
                folds[row_idx] = rank % n_folds
    return folds


def _run_cv_folds(
    *,
    y: np.ndarray,
    folds: np.ndarray,
    n_folds: int,
    sensor_features: np.ndarray,
    static_base: np.ndarray,
    texts: Sequence[str],
    l2: float,
    max_tfidf_features: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oof_text = np.zeros(len(y), dtype=np.float64)
    oof_sensor = np.zeros(len(y), dtype=np.float64)
    oof_comb = np.zeros(len(y), dtype=np.float64)
    for fold in range(n_folds):
        val_mask = folds == fold
        tr_mask = ~val_mask
        tr_texts = [t for t, keep in zip(texts, tr_mask, strict=True) if keep]
        va_texts = [t for t, keep in zip(texts, val_mask, strict=True) if keep]
        vocab, idf = _fit_tfidf(tr_texts, max_features=max_tfidf_features)
        x_tr_text = np.concatenate(
            [static_base[tr_mask], _transform_tfidf(tr_texts, vocab, idf)], axis=1
        )
        x_va_text = np.concatenate(
            [static_base[val_mask], _transform_tfidf(va_texts, vocab, idf)], axis=1
        )
        oof_text[val_mask] = _fit_predict_logistic_l2(
            x_tr_text, y[tr_mask], x_va_text, l2=l2
        )
        oof_sensor[val_mask] = _fit_predict_logistic_l2(
            sensor_features[tr_mask], y[tr_mask], sensor_features[val_mask], l2=l2
        )
        oof_comb[val_mask] = _fit_predict_logistic_l2(
            np.concatenate([x_tr_text, sensor_features[tr_mask]], axis=1),
            y[tr_mask],
            np.concatenate([x_va_text, sensor_features[val_mask]], axis=1),
            l2=l2,
        )
    return oof_text, oof_sensor, oof_comb


def run_text_baseline_gate(
    *,
    target_name: str,
    labels: Sequence[int],
    sensor_features: np.ndarray,
    texts: Sequence[str],
    prompt_tokens: Sequence[int],
    metadata_features: np.ndarray | None = None,
    groups: Sequence[str] | None = None,
    n_folds: int = 5,
    l2: float = 1.0,
    max_tfidf_features: int = 128,
    min_auroc_lift: float = 0.01,
    seed: int = 0,
) -> BaselineGateReport:
    """Evaluate white-box sensors vs TF-IDF + surface/metadata baseline on identical folds."""
    y = _as_strict_binary(labels)
    sensors = np.asarray(sensor_features, dtype=np.float64)
    if sensors.ndim != 2 or len(y) != sensors.shape[0]:
        raise ValueError("labels must be 1-D binary 0/1 matching 2-D sensor_features")
    if not bool(np.isfinite(sensors).all()):
        raise ValueError("sensor_features must be finite")
    if not (math.isfinite(l2) and l2 > 0.0):
        raise ValueError(f"l2 must be finite and > 0, got {l2}")
    if max_tfidf_features < 0 or n_folds < 2:
        raise ValueError("max_tfidf_features must be >= 0 and n_folds >= 2")
    if metadata_features is not None:
        meta = np.asarray(metadata_features, dtype=np.float64)
        if (
            meta.ndim != 2
            or meta.shape[0] != len(y)
            or not bool(np.isfinite(meta).all())
        ):
            raise ValueError("metadata_features must be finite 2-D matching labels")
    else:
        meta = None

    group_keys = (
        [str(g) for g in groups]
        if groups is not None
        else [str(i) for i in range(len(y))]
    )
    group_labels = {g: int(lbl) for g, lbl in zip(group_keys, y.tolist(), strict=True)}
    n_pos_g = sum(1 for lbl in group_labels.values() if lbl == 1)
    n_neg_g = sum(1 for lbl in group_labels.values() if lbl == 0)
    effective_folds = min(n_folds, n_pos_g, n_neg_g)
    if effective_folds < 2:
        raise ValueError("need at least 2 positive and 2 negative groups for CV")

    folds = stratified_folds(y, effective_folds, seed=seed, groups=group_keys)
    surface = surface_text_features(texts, prompt_tokens)
    static_base = (
        np.concatenate([surface, meta], axis=1)
        if meta is not None and meta.shape[1] > 0
        else surface
    )
    oof_text, oof_sensor, oof_comb = _run_cv_folds(
        y=y,
        folds=folds,
        n_folds=effective_folds,
        sensor_features=sensors,
        static_base=static_base,
        texts=texts,
        l2=l2,
        max_tfidf_features=max_tfidf_features,
    )
    m_text = evaluate_binary_predictions(y, oof_text)
    m_sensor = evaluate_binary_predictions(y, oof_sensor)
    m_comb = evaluate_binary_predictions(y, oof_comb)
    delta_sensors = m_sensor.auroc - m_text.auroc
    delta_comb = m_comb.auroc - m_text.auroc
    return BaselineGateReport(
        target_name=target_name,
        n_folds=effective_folds,
        text_metadata_baseline=m_text,
        forward_sensors_only=m_sensor,
        combined_text_plus_sensors=m_comb,
        delta_auroc_sensors_vs_text=delta_sensors,
        delta_auroc_combined_vs_text=delta_comb,
        beats_text_baseline=max(delta_sensors, delta_comb) >= min_auroc_lift,
    )
