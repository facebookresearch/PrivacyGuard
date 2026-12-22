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

"""Multi-section hidden-state attribution and continuous sensor analysis node.

Bridges ``context_packing.pool_section_hidden_states`` and
``linear_regressor.fit_dual_ridge_regressor`` under PrivacyGuard's
``BaseAnalysisNode`` interface to quantify:

* Joint continuous predictive performance (``R^2``, Spearman, top-tail AUROC)
  across concatenated prompt-section hidden states.
* Per-section solo predictive power, leave-one-section-out ablation drops, and
  scale-normalized standardized weight-energy attribution shares.
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from privacy_guard.analysis.base_analysis_input import BaseAnalysisInput
from privacy_guard.analysis.base_analysis_node import BaseAnalysisNode
from privacy_guard.analysis.base_analysis_output import BaseAnalysisOutput
from privacy_guard.analysis.glass_box.sensors.context_packing import (
    pool_section_hidden_states,
    SectionSpan,
)
from privacy_guard.analysis.glass_box.sensors.linear_regressor import (
    compute_regression_tail_metrics,
    fit_dual_ridge_regressor,
    LinearRegressorManifest,
    LinearRegressorScorer,
    RegressionTailMetrics,
    SUPPORTED_TARGET_TRANSFORMS,
)

_V = TypeVar("_V")


class _ReadOnlyDict(Mapping[str, _V]):
    """Immutable, picklable, deepcopy-safe read-only string-keyed mapping."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, _V]) -> None:
        self._data: dict[str, _V] = dict(data)

    def __getitem__(self, key: str) -> _V:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"_ReadOnlyDict({self._data!r})"

    def __getstate__(self) -> dict[str, _V]:
        return dict(self._data)

    def __setstate__(self, state: dict[str, _V]) -> None:
        self._data = dict(state)
        for v in self._data.values():
            if isinstance(v, np.ndarray):
                v.setflags(write=False)


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflowed float64 range") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _coerce_finite_float_array(values: Any, name: str, ndim: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a numeric array, got dtype={arr.dtype}")
    try:
        out = np.array(arr, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to float64") from exc
    if out.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D, got {out.ndim}D")
    if out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} must be non-empty and contain only finite values")
    out.setflags(write=False)
    return out


def _transform_targets(targets: np.ndarray, target_transform: str) -> np.ndarray:
    if target_transform == "identity":
        out = np.array(targets, dtype=np.float64, copy=True)
    elif target_transform == "log":
        if bool(np.any(targets <= 0.0)):
            raise ValueError("targets must be strictly > 0 for target_transform='log'")
        out = np.log(targets)
    elif target_transform == "log1p":
        if bool(np.any(targets <= -1.0)):
            raise ValueError(
                "targets must be strictly > -1 for target_transform='log1p'"
            )
        out = np.log1p(targets)
    else:
        raise ValueError(
            f"unsupported target_transform {target_transform!r}; "
            f"expected one of {SUPPORTED_TARGET_TRANSFORMS}"
        )
    out.setflags(write=False)
    return out


def _validate_section_map(
    features: Mapping[str, np.ndarray],
    name: str,
    expected_rows: int,
) -> dict[str, np.ndarray]:
    if not isinstance(features, Mapping) or len(features) == 0:
        raise ValueError(
            f"{name} must be a non-empty mapping of section name -> 2D array"
        )
    validated: dict[str, np.ndarray] = {}
    for sec_name, raw_mat in features.items():
        if not isinstance(sec_name, str) or not sec_name.strip():
            raise ValueError(f"{name} section keys must be non-empty strings")
        mat = _coerce_finite_float_array(raw_mat, f"{name}[{sec_name!r}]", ndim=2)
        if mat.shape[0] != expected_rows:
            raise ValueError(
                f"{name}[{sec_name!r}] has {mat.shape[0]} rows, expected {expected_rows}"
            )
        validated[sec_name] = mat
    return validated


def _validate_groups(
    train_groups: Sequence[object] | None,
    expected_rows: int,
) -> tuple[object, ...] | None:
    if train_groups is None:
        return None
    if isinstance(train_groups, (str, bytes, bytearray, memoryview)):
        raise ValueError("train_groups must be a 1D sequence of group labels")
    if isinstance(train_groups, pd.Series):
        items = train_groups.tolist()
    elif isinstance(train_groups, np.ndarray):
        if train_groups.ndim != 1:
            raise ValueError(f"train_groups must be 1D, got {train_groups.ndim}D")
        items = train_groups.tolist()
    elif isinstance(train_groups, Sequence):
        items = list(train_groups)
    else:
        raise ValueError(
            f"train_groups must be a 1D sequence, got {type(train_groups).__name__}"
        )
    if len(items) != expected_rows:
        raise ValueError(
            f"train_groups length ({len(items)}) != train rows ({expected_rows})"
        )
    for idx, grp in enumerate(items):
        try:
            hash(grp)
        except TypeError as exc:
            raise ValueError(f"train_groups[{idx}] is unhashable") from exc
    return tuple(items)


def _validate_coverage(
    coverage: Mapping[str, float] | None,
    section_names: Sequence[str],
) -> dict[str, float]:
    if coverage is None:
        return {}
    if not isinstance(coverage, Mapping):
        raise ValueError("section_coverage_test must be a mapping when provided")
    out: dict[str, float] = {}
    valid_keys = set(section_names)
    for k, v in coverage.items():
        if k not in valid_keys:
            raise ValueError(f"unknown section {k!r} in section_coverage_test")
        fv = _validate_finite_float(v, f"section_coverage_test[{k!r}]")
        if not (0.0 <= fv <= 1.0):
            raise ValueError(f"coverage for {k!r} must be in [0, 1], got {fv}")
        out[k] = fv
    return out


def _validate_unique_str_seq(
    values: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(
        values, Sequence
    ):
        raise ValueError(f"{name} must be a sequence of strings")
    items = list(values)
    if not allow_empty and len(items) == 0:
        raise ValueError(f"{name} must be non-empty")
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(items):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        if item in seen:
            raise ValueError(f"duplicate entry {item!r} in {name}")
        seen.add(item)
        out.append(item)
    return tuple(out)


def _validate_spans_against_names(
    spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
    section_names: tuple[str, ...],
    name: str,
) -> None:
    if isinstance(spans, (str, bytes, bytearray)) or not isinstance(spans, Sequence):
        raise ValueError(f"{name} must be a sequence of per-row span sequences")
    n_sec = len(section_names)
    for row_idx, row in enumerate(spans):
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise ValueError(f"{name}[{row_idx}] must be a sequence of spans")
        if len(row) != n_sec:
            raise ValueError(
                f"{name}[{row_idx}] has {len(row)} spans, expected {n_sec} "
                f"to match section_names"
            )
        for s_idx, sp in enumerate(row):
            if isinstance(sp, SectionSpan) and sp.name != section_names[s_idx]:
                raise ValueError(
                    f"{name}[{row_idx}][{s_idx}] name {sp.name!r} != "
                    f"section_names[{s_idx}] ({section_names[s_idx]!r})"
                )


def _validate_hidden_inputs(
    train_hidden: np.ndarray,
    test_hidden: np.ndarray,
    section_names: Sequence[str],
    global_poolings: Sequence[str],
    train_section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
    test_section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    sec_tuple = _validate_unique_str_seq(
        section_names, "section_names", allow_empty=False
    )
    pool_tuple = _validate_unique_str_seq(
        global_poolings, "global_poolings", allow_empty=True
    )
    if set(pool_tuple) & set(sec_tuple):
        raise ValueError("global_poolings and section_names must be disjoint")
    tr_arr = np.asarray(train_hidden)
    te_arr = np.asarray(test_hidden)
    if tr_arr.ndim != 3 or te_arr.ndim != 3:
        raise ValueError(
            f"train_hidden and test_hidden must be 3D [B, T, D], "
            f"got {tr_arr.ndim}D and {te_arr.ndim}D"
        )
    if tr_arr.shape[2] != te_arr.shape[2]:
        raise ValueError(
            f"hidden size mismatch: train d_model={tr_arr.shape[2]} "
            f"vs test d_model={te_arr.shape[2]}"
        )
    _validate_spans_against_names(train_section_spans, sec_tuple, "train_section_spans")
    _validate_spans_against_names(test_section_spans, sec_tuple, "test_section_spans")
    return tr_arr, te_arr, sec_tuple, pool_tuple


def _split_pooled_sections(
    pooled: np.ndarray,
    keys: tuple[str, ...],
    d_model: int,
) -> dict[str, np.ndarray]:
    expected_w = len(keys) * d_model
    if pooled.shape[1] != expected_w:
        raise ValueError(
            f"pooled width mismatch: expected {expected_w}, got {pooled.shape[1]}"
        )
    return {
        key: pooled[:, i * d_model : (i + 1) * d_model] for i, key in enumerate(keys)
    }


def _compute_masked_span_coverage(
    test_section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
    section_names: tuple[str, ...],
    test_attention_mask: np.ndarray | None,
    n_test: int,
    seq_len: int,
) -> dict[str, float]:
    if test_attention_mask is None:
        real_mask = np.ones((n_test, seq_len), dtype=np.bool_)
    else:
        real_mask = np.asarray(test_attention_mask) != 0
    cov: dict[str, float] = {}
    for s_idx, s_name in enumerate(section_names):
        non_empty = 0
        for row_idx, row_sp in enumerate(test_section_spans):
            sp = row_sp[s_idx]
            s0, s1 = (sp.start, sp.end) if isinstance(sp, SectionSpan) else sp
            if s1 > s0 and bool(real_mask[row_idx, s0:s1].any()):
                non_empty += 1
        cov[s_name] = float(non_empty) / float(n_test)
    return cov


class SectionSensorInput(BaseAnalysisInput):
    """Immutable, picklable train/test container of per-section activations & targets."""

    def __init__(
        self,
        train_features: Mapping[str, np.ndarray],
        test_features: Mapping[str, np.ndarray],
        train_targets: np.ndarray,
        test_targets: np.ndarray,
        *,
        train_groups: Sequence[object] | None = None,
        section_coverage_test: Mapping[str, float] | None = None,
    ) -> None:
        y_tr = _coerce_finite_float_array(train_targets, "train_targets", ndim=1)
        y_te = _coerce_finite_float_array(test_targets, "test_targets", ndim=1)
        if y_tr.shape[0] < 2 or y_te.shape[0] < 2:
            raise ValueError("train_targets and test_targets must each have >= 2 rows")
        tr_map = _validate_section_map(train_features, "train_features", y_tr.shape[0])
        te_map = _validate_section_map(test_features, "test_features", y_te.shape[0])
        if list(tr_map.keys()) != list(te_map.keys()):
            raise ValueError(
                "train_features and test_features must have matching ordered section keys"
            )
        for sec in tr_map:
            if tr_map[sec].shape[1] != te_map[sec].shape[1]:
                raise ValueError(
                    f"section {sec!r} feature_dim mismatch: "
                    f"train={tr_map[sec].shape[1]} vs test={te_map[sec].shape[1]}"
                )
        groups = _validate_groups(train_groups, y_tr.shape[0])
        section_names = tuple(tr_map.keys())
        cov = _validate_coverage(section_coverage_test, section_names)

        super().__init__(
            df_train_user=pd.DataFrame({"target": y_tr.copy()}),
            df_test_user=pd.DataFrame({"target": y_te.copy()}),
        )
        self._section_names = section_names
        self._train_features: _ReadOnlyDict[np.ndarray] = _ReadOnlyDict(tr_map)
        self._test_features: _ReadOnlyDict[np.ndarray] = _ReadOnlyDict(te_map)
        self._train_targets = y_tr
        self._test_targets = y_te
        self._train_groups = groups
        self._section_coverage_test: _ReadOnlyDict[float] = _ReadOnlyDict(cov)

    @property
    def section_names(self) -> tuple[str, ...]:
        return self._section_names

    @property
    def train_features(self) -> Mapping[str, np.ndarray]:
        return self._train_features

    @property
    def test_features(self) -> Mapping[str, np.ndarray]:
        return self._test_features

    @property
    def train_targets(self) -> np.ndarray:
        return self._train_targets

    @property
    def test_targets(self) -> np.ndarray:
        return self._test_targets

    @property
    def train_groups(self) -> tuple[object, ...] | None:
        return self._train_groups

    @property
    def section_coverage_test(self) -> Mapping[str, float]:
        return self._section_coverage_test

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._train_targets.setflags(write=False)
        self._test_targets.setflags(write=False)

    @classmethod
    def from_hidden_states(
        cls,
        train_hidden: np.ndarray,
        test_hidden: np.ndarray,
        train_targets: np.ndarray,
        test_targets: np.ndarray,
        section_names: Sequence[str],
        train_section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
        test_section_spans: Sequence[Sequence[tuple[int, int] | SectionSpan]],
        *,
        train_attention_mask: np.ndarray | None = None,
        test_attention_mask: np.ndarray | None = None,
        global_poolings: Sequence[str] = (),
        train_groups: Sequence[object] | None = None,
    ) -> "SectionSensorInput":
        """Build a ``SectionSensorInput`` directly from ``[B, T, D]`` hidden states.

        Defaults to ``global_poolings=()`` so leave-one-section-out ablations and
        ``dominant_section`` measure strictly per-section attribution without a
        whole-prompt summary confounding section drops; pass e.g.
        ``global_poolings=("last",)`` to opt in to additional global summary views.
        """
        tr_arr, te_arr, sec_tuple, pool_tuple = _validate_hidden_inputs(
            train_hidden,
            test_hidden,
            section_names,
            global_poolings,
            train_section_spans,
            test_section_spans,
        )
        tr_pooled = pool_section_hidden_states(
            tr_arr,
            train_attention_mask,
            poolings=pool_tuple,
            section_spans=train_section_spans,
        )
        te_pooled = pool_section_hidden_states(
            te_arr,
            test_attention_mask,
            poolings=pool_tuple,
            section_spans=test_section_spans,
        )
        d_model = int(tr_arr.shape[2])
        all_keys = pool_tuple + sec_tuple
        cov = _compute_masked_span_coverage(
            test_section_spans,
            sec_tuple,
            test_attention_mask,
            n_test=int(te_arr.shape[0]),
            seq_len=int(te_arr.shape[1]),
        )
        return cls(
            train_features=_split_pooled_sections(tr_pooled, all_keys, d_model),
            test_features=_split_pooled_sections(te_pooled, all_keys, d_model),
            train_targets=train_targets,
            test_targets=test_targets,
            train_groups=train_groups,
            section_coverage_test=cov,
        )


@dataclass(frozen=True)
class SectionAttributionEntry:
    """Solo performance, leave-one-out drop, and weight share for one prompt section."""

    section_name: str
    feature_dim: int
    solo_best_alpha: float
    solo_metrics: RegressionTailMetrics
    leave_one_out_r2_drop: float
    leave_one_out_tail_auroc_drop: float
    weight_l2_share: float
    test_span_coverage: float | None = None


@dataclass
class SectionSensorAnalysisOutput(BaseAnalysisOutput):
    """Structured output of ``SectionSensorAnalysisNode``.

    ``dominant_section`` names the section with the highest held-out solo ``R^2``
    (compare ``leave_one_out_r2_drop`` and ``weight_l2_share`` for joint-model
    attribution).
    """

    target_name: str
    target_transform: str
    n_train: int
    n_test: int
    section_names: list[str]
    joint_best_alpha: float
    joint_metrics: RegressionTailMetrics
    joint_manifest_sha256: str
    dominant_section: str
    section_attributions: list[SectionAttributionEntry] = field(default_factory=list)


def _concat_sections(
    feature_map: Mapping[str, np.ndarray],
    names: Sequence[str],
) -> np.ndarray:
    return np.concatenate([feature_map[name] for name in names], axis=1)


def _weight_l2_shares(
    weights: Sequence[float],
    feature_map: Mapping[str, np.ndarray],
    names: Sequence[str],
) -> dict[str, float]:
    w = np.asarray(weights, dtype=np.float64)
    max_abs = float(np.max(np.abs(w))) if w.size > 0 else 0.0
    if max_abs == 0.0:
        return dict.fromkeys(names, 0.0)
    w_unit = w / max_abs
    total_sq = float(np.dot(w_unit, w_unit))
    shares: dict[str, float] = {}
    offset = 0
    for name in names:
        dim = feature_map[name].shape[1]
        seg = w_unit[offset : offset + dim]
        shares[name] = float(np.dot(seg, seg)) / total_sq if total_sq > 0.0 else 0.0
        offset += dim
    return shares


def _validate_node_hyperparams(
    alphas: Sequence[float] | np.ndarray,
    n_splits: int,
    n_train: int,
    train_groups: tuple[object, ...] | None,
    clip_min: float | None,
    clip_max: float | None,
) -> tuple[tuple[float, ...], int, float | None, float | None]:
    if (
        isinstance(alphas, (str, bytes, bytearray))
        or not isinstance(alphas, (Sequence, np.ndarray))
        or (isinstance(alphas, np.ndarray) and alphas.ndim != 1)
        or len(alphas) == 0
    ):
        raise ValueError("alphas must be a non-empty 1D sequence of positive numbers")
    alpha_vals = tuple(
        sorted(
            {_validate_finite_float(a, f"alphas[{i}]") for i, a in enumerate(alphas)}
        )
    )
    if any(a <= 0.0 for a in alpha_vals):
        raise ValueError("all alphas must be > 0")
    if isinstance(n_splits, (bool, np.bool_)) or not isinstance(
        n_splits, (int, np.integer)
    ):
        raise ValueError(f"n_splits must be an integer, got {type(n_splits).__name__}")
    k = int(n_splits)
    if k < 2 or k > n_train:
        raise ValueError(
            f"n_splits ({k}) must satisfy 2 <= n_splits <= n_train ({n_train})"
        )
    if train_groups is not None and len(set(train_groups)) < k:
        raise ValueError(
            f"unique train_groups ({len(set(train_groups))}) must be >= n_splits ({k})"
        )
    lo = None if clip_min is None else _validate_finite_float(clip_min, "clip_min")
    hi = None if clip_max is None else _validate_finite_float(clip_max, "clip_max")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"clip_min ({lo}) must be <= clip_max ({hi})")
    return alpha_vals, k, lo, hi


class SectionSensorAnalysisNode(BaseAnalysisNode):
    """Quantifies joint performance and per-section attribution for continuous sensors.

    Fits a joint standardized Ridge regressor across all prompt sections (via
    ``fit_dual_ridge_regressor``), then evaluates each section solo and under
    leave-one-section-out ablation on the held-out test split in the fitted
    ``target_transform`` scale (applying ``clip_min``/``clip_max`` when provided).
    """

    def __init__(
        self,
        analysis_input: SectionSensorInput,
        *,
        target_name: str = "target",
        target_transform: str = "identity",
        alphas: Sequence[float] | np.ndarray = (1.0, 10.0, 100.0, 1000.0, 10000.0),
        n_splits: int = 5,
        tail_fraction: float = 0.20,
        clip_min: float | None = None,
        clip_max: float | None = None,
    ) -> None:
        if not isinstance(analysis_input, SectionSensorInput):
            raise ValueError("analysis_input must be a SectionSensorInput instance")
        if not isinstance(target_name, str) or not target_name.strip():
            raise ValueError("target_name must be a non-empty string")
        _transform_targets(analysis_input.train_targets, target_transform)
        y_te_work = _transform_targets(analysis_input.test_targets, target_transform)
        alpha_tuple, k, lo, hi = _validate_node_hyperparams(
            alphas,
            n_splits,
            int(analysis_input.train_targets.shape[0]),
            analysis_input.train_groups,
            clip_min,
            clip_max,
        )
        # Validate test_targets variance & tail_fraction up front before CV runs.
        compute_regression_tail_metrics(
            y_te_work, y_te_work, tail_fraction=tail_fraction
        )
        super().__init__(analysis_input=analysis_input)
        self._section_input = analysis_input
        self._target_name = target_name
        self._target_transform = target_transform
        self._alphas = alpha_tuple
        self._n_splits = k
        self._tail_fraction = float(tail_fraction)
        self._clip_min = lo
        self._clip_max = hi
        self._y_te_work = y_te_work
        self._joint_manifest: LinearRegressorManifest | None = None

    @property
    def joint_manifest(self) -> LinearRegressorManifest | None:
        """Return the fitted joint manifest after ``run_analysis()`` has executed."""
        return self._joint_manifest

    def _fit_and_eval(
        self,
        names: Sequence[str],
    ) -> tuple[LinearRegressorManifest, float, RegressionTailMetrics]:
        x_tr = _concat_sections(self._section_input.train_features, names)
        x_te = _concat_sections(self._section_input.test_features, names)
        fit = fit_dual_ridge_regressor(
            x_tr,
            self._section_input.train_targets,
            target_name=self._target_name,
            target_transform=self._target_transform,
            alphas=self._alphas,
            groups=self._section_input.train_groups,
            n_splits=self._n_splits,
            clip_min=self._clip_min,
            clip_max=self._clip_max,
            metadata={"sections": list(names)},
        )
        preds = LinearRegressorScorer(fit.manifest).predict_raw(x_te)
        if self._clip_min is not None or self._clip_max is not None:
            preds = np.clip(preds, self._clip_min, self._clip_max)
        metrics = compute_regression_tail_metrics(
            self._y_te_work, preds, tail_fraction=self._tail_fraction
        )
        return fit.manifest, fit.best_alpha, metrics

    def run_analysis(self) -> SectionSensorAnalysisOutput:
        names = self._section_input.section_names
        joint_manifest, joint_alpha, joint_metrics = self._fit_and_eval(names)
        shares = _weight_l2_shares(
            joint_manifest.weights, self._section_input.train_features, names
        )
        solo_results: dict[str, tuple[float, RegressionTailMetrics]] = {}
        if len(names) == 1:
            solo_results[names[0]] = (joint_alpha, joint_metrics)
        else:
            for sec in names:
                _, s_alpha, s_metrics = self._fit_and_eval((sec,))
                solo_results[sec] = (s_alpha, s_metrics)

        entries: list[SectionAttributionEntry] = []
        for sec in names:
            solo_alpha, solo_metrics = solo_results[sec]
            if len(names) == 1:
                r2_drop = 0.0
                tail_drop = 0.0
            elif len(names) == 2:
                other = names[1] if sec == names[0] else names[0]
                _, loo_metrics = solo_results[other]
                r2_drop = joint_metrics.r2 - loo_metrics.r2
                tail_drop = joint_metrics.tail_auroc - loo_metrics.tail_auroc
            else:
                others = tuple(n for n in names if n != sec)
                _, _, loo_metrics = self._fit_and_eval(others)
                r2_drop = joint_metrics.r2 - loo_metrics.r2
                tail_drop = joint_metrics.tail_auroc - loo_metrics.tail_auroc
            entries.append(
                SectionAttributionEntry(
                    section_name=sec,
                    feature_dim=self._section_input.train_features[sec].shape[1],
                    solo_best_alpha=solo_alpha,
                    solo_metrics=solo_metrics,
                    leave_one_out_r2_drop=r2_drop,
                    leave_one_out_tail_auroc_drop=tail_drop,
                    weight_l2_share=shares[sec],
                    test_span_coverage=self._section_input.section_coverage_test.get(
                        sec
                    ),
                )
            )
        entries.sort(key=lambda e: (-e.solo_metrics.r2, e.section_name))
        self._joint_manifest = joint_manifest
        return SectionSensorAnalysisOutput(
            target_name=self._target_name,
            target_transform=self._target_transform,
            n_train=int(self._section_input.train_targets.shape[0]),
            n_test=int(self._section_input.test_targets.shape[0]),
            section_names=list(names),
            joint_best_alpha=joint_alpha,
            joint_metrics=joint_metrics,
            joint_manifest_sha256=joint_manifest.sha256 or "",
            dominant_section=entries[0].section_name,
            section_attributions=entries,
        )
