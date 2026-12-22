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

"""Pure-NumPy dual-Gram Ridge regression and integrity-checked manifest scoring.

Provides leak-free standardized primal/dual L2 linear regression for high-dimensional
activation features (including D >> N), canonical SHA-256 content-integrity manifests,
monotone unit-interval value-of-information (VOI) scoring, and tail-capture metrics.
"""

import hashlib
import hmac
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REGRESSOR_SCHEMA_VERSION: str = "glassbox.regressor/v1"
SUPPORTED_TARGET_TRANSFORMS: tuple[str, ...] = ("identity", "log", "log1p")
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdefABCDEF")
_REQUIRED_MANIFEST_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "feature_dim",
        "target_name",
        "target_transform",
        "alpha",
        "mean",
        "scale",
        "weights",
        "intercept",
    }
)
_ALLOWED_MANIFEST_KEYS: frozenset[str] = _REQUIRED_MANIFEST_KEYS | frozenset(
    {"clip_min", "clip_max", "metadata", "sha256"}
)


def _validate_int(value: Any, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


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


def _coerce_numeric_array(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must contain numeric values, got dtype={arr.dtype}")
    try:
        out = arr.astype(np.float64, copy=False)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to float64") from exc
    if out.size > 0 and not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite values")
    return out


def _validate_float_vector(
    values: Sequence[float] | np.ndarray,
    name: str,
    expected_len: int | None = None,
    *,
    strictly_positive: bool = False,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise ValueError(
            f"{name} must be a numeric sequence, not {type(values).__name__}"
        )
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1D, got {values.ndim}D")
        raw_list = values.tolist()
    elif isinstance(values, Sequence):
        raw_list = list(values)
    else:
        raise ValueError(f"{name} must be a 1D sequence, got {type(values).__name__}")
    out = [
        _validate_finite_float(item, f"{name}[{i}]") for i, item in enumerate(raw_list)
    ]
    if strictly_positive and any(v <= 0.0 for v in out):
        raise ValueError(f"{name} entries must all be > 0")
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {len(out)}")
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return tuple(out)


class _FrozenDict(Mapping[str, Any]):
    """Deeply immutable, hashable, picklable, deepcopy-safe read-only mapping."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data: dict[str, Any] = dict(data)
        self._hash: int | None = None

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(tuple(sorted(self._data.items())))
        return self._hash

    def __repr__(self) -> str:
        return f"_FrozenDict({self._data!r})"

    def __getstate__(self) -> dict[str, Any]:
        return dict(self._data)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._data = dict(state)
        self._hash = None

    def __deepcopy__(self, memo: dict[int, Any]) -> "_FrozenDict":
        return self


_EMPTY_FROZEN_DICT: _FrozenDict = _FrozenDict({})


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _FrozenDict({k: _freeze_json_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json_value(v) for v in value)
    return value


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw_json_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(v) for v in value]
    return value


def _canonicalize_metadata(metadata: Any) -> Mapping[str, Any]:
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    if any(not isinstance(k, str) for k in metadata):
        raise ValueError("metadata keys must be strings")
    try:
        serialized = json.dumps(
            _thaw_json_value(metadata),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"metadata must be JSON-serializable without NaN/Inf: {exc}"
        ) from exc
    return _freeze_json_value(json.loads(serialized))


def _validate_sha256_format(digest: str, *, allow_empty: bool) -> str:
    if not isinstance(digest, str):
        raise ValueError("sha256 must be a string")
    if digest == "" and allow_empty:
        return ""
    if len(digest) != 64 or any(ch not in _HEX_CHARS for ch in digest):
        raise ValueError("sha256 must be a 64-character hexadecimal digest")
    return digest.lower()


def _validate_target_config(
    target_name: str,
    target_transform: str,
    clip_min: float | None,
    clip_max: float | None,
) -> tuple[float | None, float | None]:
    if not isinstance(target_name, str) or not target_name.strip():
        raise ValueError("target_name must be a non-empty string")
    if target_transform not in SUPPORTED_TARGET_TRANSFORMS:
        raise ValueError(
            f"unsupported target_transform {target_transform!r}; "
            f"expected one of {SUPPORTED_TARGET_TRANSFORMS}"
        )
    lo = None if clip_min is None else _validate_finite_float(clip_min, "clip_min")
    hi = None if clip_max is None else _validate_finite_float(clip_max, "clip_max")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"clip_min ({lo}) must be <= clip_max ({hi})")
    return lo, hi


_FLOAT_SCALAR_KEYS: frozenset[str] = frozenset(
    {"alpha", "intercept", "clip_min", "clip_max"}
)
_FLOAT_VECTOR_KEYS: frozenset[str] = frozenset({"mean", "scale", "weights"})


def _canonicalize_payload_for_hash(payload: Mapping[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for k, v in payload.items():
        if k == "sha256":
            continue
        if (
            k == "feature_dim"
            and not isinstance(v, (bool, np.bool_))
            and isinstance(v, (int, np.integer))
        ):
            body[k] = int(v)
        elif (
            k in _FLOAT_SCALAR_KEYS
            and v is not None
            and not isinstance(v, (bool, np.bool_))
            and isinstance(v, (int, float, np.integer, np.floating))
        ):
            body[k] = _validate_finite_float(v, k)
        elif (
            k in _FLOAT_VECTOR_KEYS
            and isinstance(v, (Sequence, np.ndarray))
            and not isinstance(v, (str, bytes, bytearray, memoryview))
        ):
            body[k] = list(_validate_float_vector(v, k))
        else:
            body[k] = _thaw_json_value(v)
    return body


def compute_regressor_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over manifest fields excluding ``sha256``."""
    body = _canonicalize_payload_for_hash(payload)
    try:
        canonical = json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"payload is not canonical JSON-serializable: {exc}") from exc
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class LinearRegressorManifest:
    """Canonical SHA-256 integrity-checked linear regressor manifest.

    Note: ``sha256`` is an unkeyed content-integrity digest for corruption detection,
    not a cryptographic signature. Pass ``sha256=None`` (default) to compute the digest
    automatically; ``sha256=""`` marks an unverified/unsigned manifest that fails
    ``verify_digest()``.
    """

    schema: str
    feature_dim: int
    target_name: str
    target_transform: str
    alpha: float
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    intercept: float
    clip_min: float | None = None
    clip_max: float | None = None
    sha256: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_FROZEN_DICT)

    def __post_init__(self) -> None:
        if self.schema != REGRESSOR_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported schema {self.schema!r}; expected {REGRESSOR_SCHEMA_VERSION!r}"
            )
        feature_dim = _validate_int(self.feature_dim, "feature_dim", min_value=1)
        clip_min, clip_max = _validate_target_config(
            self.target_name, self.target_transform, self.clip_min, self.clip_max
        )
        alpha = _validate_finite_float(self.alpha, "alpha")
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        intercept = _validate_finite_float(self.intercept, "intercept")
        mean = _validate_float_vector(self.mean, "mean", expected_len=feature_dim)
        scale = _validate_float_vector(
            self.scale, "scale", expected_len=feature_dim, strictly_positive=True
        )
        weights = _validate_float_vector(
            self.weights, "weights", expected_len=feature_dim
        )
        frozen_meta = _canonicalize_metadata(self.metadata)
        object.__setattr__(self, "feature_dim", feature_dim)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "intercept", intercept)
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "clip_min", clip_min)
        object.__setattr__(self, "clip_max", clip_max)
        object.__setattr__(self, "metadata", frozen_meta)
        if self.sha256 is None:
            digest = compute_regressor_sha256(self._payload_without_sha())
        else:
            digest = _validate_sha256_format(self.sha256, allow_empty=True)
        object.__setattr__(self, "sha256", digest)

    def _payload_without_sha(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "feature_dim": self.feature_dim,
            "target_name": self.target_name,
            "target_transform": self.target_transform,
            "alpha": self.alpha,
            "mean": list(self.mean),
            "scale": list(self.scale),
            "weights": list(self.weights),
            "intercept": self.intercept,
            "clip_min": self.clip_min,
            "clip_max": self.clip_max,
            "metadata": _thaw_json_value(self.metadata),
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload_without_sha()
        payload["sha256"] = self.sha256 or ""
        return payload

    def verify_digest(self) -> bool:
        """Return True iff ``self.sha256`` matches the canonical payload digest."""
        if not self.sha256:
            return False
        expected = compute_regressor_sha256(self._payload_without_sha())
        return hmac.compare_digest(self.sha256, expected)

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        verify_sha256: bool = True,
        expected_sha256: str | None = None,
    ) -> "LinearRegressorManifest":
        """Load a manifest from a dict, optionally pinning an out-of-band ``expected_sha256``.

        Pass ``expected_sha256`` (from a trusted/reviewed config) to defeat deliberate
        payload+digest tampering; without it, ``verify_sha256=True`` checks internal
        consistency against accidental corruption.
        """
        if not isinstance(payload, Mapping):
            raise ValueError("manifest payload must be a mapping")
        unknown = sorted(set(payload.keys()) - _ALLOWED_MANIFEST_KEYS)
        if unknown:
            raise ValueError(f"manifest contains unexpected fields: {unknown}")
        missing = sorted(_REQUIRED_MANIFEST_KEYS - set(payload.keys()))
        if missing:
            raise ValueError(f"manifest missing required fields: {missing}")
        require_digest = verify_sha256 or expected_sha256 is not None
        if require_digest:
            missing_canonical = sorted(
                (_ALLOWED_MANIFEST_KEYS - {"sha256"}) - set(payload.keys())
            )
            if missing_canonical:
                raise ValueError(
                    "manifest missing canonical fields required for sha256 verification: "
                    f"{missing_canonical}"
                )
        if "metadata" in payload and not isinstance(payload["metadata"], Mapping):
            raise ValueError("metadata must be a mapping when present")
        raw_sha = payload.get("sha256", "")
        if require_digest:
            sha = _validate_sha256_format(raw_sha, allow_empty=False)
            computed_raw = compute_regressor_sha256(payload)
            if not hmac.compare_digest(sha, computed_raw):
                raise ValueError(
                    "manifest sha256 mismatch: raw payload does not match recorded digest"
                )
            if expected_sha256 is not None:
                pinned = _validate_sha256_format(expected_sha256, allow_empty=False)
                if not hmac.compare_digest(sha, pinned):
                    raise ValueError(
                        "manifest sha256 does not match pinned expected_sha256"
                    )
        else:
            sha = _validate_sha256_format(raw_sha, allow_empty=True)
        manifest = cls(
            schema=payload["schema"],
            feature_dim=payload["feature_dim"],
            target_name=payload["target_name"],
            target_transform=payload["target_transform"],
            alpha=payload["alpha"],
            mean=payload["mean"],
            scale=payload["scale"],
            weights=payload["weights"],
            intercept=payload["intercept"],
            clip_min=payload.get("clip_min"),
            clip_max=payload.get("clip_max"),
            sha256=sha,
            metadata=payload["metadata"] if "metadata" in payload else {},
        )
        if require_digest and not manifest.verify_digest():
            raise ValueError("manifest sha256 mismatch after canonicalization")
        return manifest

    def to_json(self, path: str | Path) -> str:
        """Serialize a verified manifest deterministically to JSON and return its SHA-256."""
        if not self.verify_digest() or not self.sha256:
            raise ValueError("cannot serialize manifest with invalid or missing sha256")
        text = json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)
        Path(path).write_text(text + "\n", encoding="utf-8")
        return self.sha256

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        verify_sha256: bool = True,
        expected_sha256: str | None = None,
    ) -> "LinearRegressorManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(
            data,
            verify_sha256=verify_sha256,
            expected_sha256=expected_sha256,
        )


class LinearRegressorScorer:
    """Pure-NumPy scorer for an integrity-verified ``LinearRegressorManifest``."""

    def __init__(self, manifest: LinearRegressorManifest) -> None:
        if not manifest.verify_digest():
            raise ValueError(
                "cannot construct scorer from manifest with invalid sha256"
            )
        self._manifest = manifest
        self._mean = np.asarray(manifest.mean, dtype=np.float64)
        self._scale = np.asarray(manifest.scale, dtype=np.float64)
        self._weights = np.asarray(manifest.weights, dtype=np.float64)
        self._intercept = float(manifest.intercept)

    @property
    def manifest(self) -> LinearRegressorManifest:
        return self._manifest

    def _coerce_features(self, features: np.ndarray) -> np.ndarray:
        arr = _coerce_numeric_array(features, "features")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"features must be 1D or 2D, got {arr.ndim}D")
        if arr.shape[1] != self._manifest.feature_dim:
            raise ValueError(
                f"expected feature_dim={self._manifest.feature_dim}, got {arr.shape[1]}"
            )
        return arr

    def predict_raw(self, features: np.ndarray) -> np.ndarray:
        """Return raw linear predictions in the model's target-transform space."""
        arr = self._coerce_features(features)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            standardized = (arr - self._mean) / self._scale
            preds = standardized @ self._weights + self._intercept
        if not np.isfinite(preds).all():
            raise ValueError("linear prediction overflowed to non-finite values")
        return preds

    def _clip_raw(self, raw: np.ndarray) -> np.ndarray:
        if self._manifest.clip_min is None and self._manifest.clip_max is None:
            return raw
        return np.clip(raw, self._manifest.clip_min, self._manifest.clip_max)

    def predict_target(self, features: np.ndarray) -> np.ndarray:
        """Return clipped predictions mapped back to the original target scale."""
        raw = self._clip_raw(self.predict_raw(features))
        if raw.size == 0:
            return raw
        transform = self._manifest.target_transform
        if transform == "identity":
            out = raw
        elif transform == "log":
            with np.errstate(over="ignore", under="ignore"):
                out = np.exp(raw)
        else:
            with np.errstate(over="ignore", under="ignore"):
                out = np.expm1(raw)
        if not np.isfinite(out).all():
            raise ValueError(
                f"inverse target transform {transform!r} produced non-finite values"
            )
        return out

    def _clipped_cost_ratio(
        self, raw: np.ndarray, c_ref: float, lo: float, hi: float
    ) -> np.ndarray:
        clipped_raw = self._clip_raw(raw)
        transform = self._manifest.target_transform
        if transform == "log":
            log_ratio = np.clip(
                clipped_raw - math.log(c_ref), math.log(lo), math.log(hi)
            )
            return np.clip(np.exp(log_ratio), lo, hi)
        if transform == "log1p":
            z_lo = math.log1p(c_ref * lo)
            z_hi = math.log1p(c_ref * hi)
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                ratio = np.expm1(np.clip(clipped_raw, z_lo, z_hi)) / c_ref
            return np.clip(np.where(np.isfinite(ratio), ratio, hi), lo, hi)
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            ratio = clipped_raw / c_ref
        return np.clip(ratio, lo, hi)

    def predict_bounded_voi(
        self,
        probabilities: np.ndarray,
        features: np.ndarray,
        *,
        cost_reference: float,
        gamma: float = 1.0,
        min_cost_ratio: float = 0.25,
        max_cost_ratio: float = 4.0,
    ) -> np.ndarray:
        """Compute monotone unit-interval VOI scores ``u = S / (1 + S)`` in ``[0, 1)``.

        Computes ``S = p * clip(c_hat / cost_reference, min_cost_ratio, max_cost_ratio) ** gamma``
        in log space so extreme raw predictions or large ``gamma`` values clamp cleanly
        without overflow or ``NaN``, guaranteeing ``0.0 <= u < 1.0``.
        """
        c_ref = _validate_finite_float(cost_reference, "cost_reference")
        if c_ref <= 0.0:
            raise ValueError(f"cost_reference must be > 0, got {c_ref}")
        gamma_f = _validate_finite_float(gamma, "gamma")
        if gamma_f < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma_f}")
        lo = _validate_finite_float(min_cost_ratio, "min_cost_ratio")
        hi = _validate_finite_float(max_cost_ratio, "max_cost_ratio")
        if lo <= 0.0 or lo > hi:
            raise ValueError(
                f"require 0 < min_cost_ratio <= max_cost_ratio, got ({lo}, {hi})"
            )
        probs = _coerce_numeric_array(probabilities, "probabilities")
        if probs.ndim != 1:
            raise ValueError(f"probabilities must be 1D, got {probs.ndim}D")
        if probs.size > 0 and (np.any(probs < 0.0) or np.any(probs > 1.0)):
            raise ValueError("probabilities must be in [0, 1]")
        raw = self.predict_raw(features)
        if probs.shape[0] != raw.shape[0]:
            raise ValueError(
                f"probabilities length ({probs.shape[0]}) must match "
                f"features rows ({raw.shape[0]})"
            )
        if probs.size == 0:
            return np.empty(0, dtype=np.float64)

        if gamma_f == 0.0:
            return np.minimum(probs / (1.0 + probs), np.nextafter(1.0, 0.0))

        ratio = self._clipped_cost_ratio(raw, c_ref, lo, hi)
        out = np.zeros(probs.shape[0], dtype=np.float64)
        pos = probs > 0.0
        if np.any(pos):
            log_s = np.log(probs[pos]) + gamma_f * np.log(ratio[pos])
            # Numerically stable logistic sigmoid of log_s == S / (1 + S) without overflow.
            u_pos = np.empty_like(log_s)
            neg_l = log_s < 0.0
            with np.errstate(over="ignore", under="ignore"):
                if np.any(neg_l):
                    e = np.exp(log_s[neg_l])
                    u_pos[neg_l] = e / (1.0 + e)
                if np.any(~neg_l):
                    u_pos[~neg_l] = 1.0 / (1.0 + np.exp(-log_s[~neg_l]))
            out[pos] = np.minimum(u_pos, np.nextafter(1.0, 0.0))
        return out


@dataclass(frozen=True)
class RidgeFitResult:
    """Result of cross-validated dual/primal standardized Ridge regression."""

    manifest: LinearRegressorManifest
    best_alpha: float
    cv_mse_by_alpha: dict[float, float]
    train_r2: float


@dataclass(frozen=True)
class RegressionTailMetrics:
    """Continuous fit and expensive-tail ranking metrics."""

    n_samples: int
    r2: float
    rmse: float
    mae: float
    pearson_r: float
    spearman_rho: float
    tail_fraction: float
    tail_threshold: float
    tail_positive_count: int
    tail_auroc: float


def _standardize_fit(
    x: np.ndarray, min_scale: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    centered = x - mean
    std = np.sqrt(np.mean(centered * centered, axis=0))
    scale = np.where(std > min_scale, std, 1.0)
    z = np.where(std > min_scale, centered / scale, 0.0)
    return z, mean, scale


def _apply_forward_transform(y: np.ndarray, target_transform: str) -> np.ndarray:
    if target_transform == "identity":
        return y
    if target_transform == "log":
        if np.any(y <= 0.0):
            raise ValueError("targets must be strictly > 0 for target_transform='log'")
        return np.log(y)
    if np.any(y <= -1.0):
        raise ValueError("targets must be strictly > -1 for target_transform='log1p'")
    return np.log1p(y)


def _solve_ridge_multi_alpha(
    z_train: np.ndarray,
    y_train: np.ndarray,
    alphas: tuple[float, ...],
) -> tuple[dict[float, np.ndarray], float]:
    """Solve exact Ridge for multiple alphas via one eigendecomposition (primal or dual)."""
    n_samples, n_features = z_train.shape
    intercept = float(y_train.mean())
    y_centered = y_train - intercept
    weights_by_alpha: dict[float, np.ndarray] = {}

    if n_features <= n_samples:
        eigvals, eigvecs = np.linalg.eigh(z_train.T @ z_train)
        eigvals = np.maximum(eigvals, 0.0)
        rhs_proj = eigvecs.T @ (z_train.T @ y_centered)
        for alpha in alphas:
            with np.errstate(over="ignore", invalid="ignore"):
                weights_by_alpha[alpha] = eigvecs @ (rhs_proj / (eigvals + alpha))
    else:
        eigvals, eigvecs = np.linalg.eigh(z_train @ z_train.T)
        eigvals = np.maximum(eigvals, 0.0)
        y_proj = eigvecs.T @ y_centered
        for alpha in alphas:
            with np.errstate(over="ignore", invalid="ignore"):
                dual_coef = eigvecs @ (y_proj / (eigvals + alpha))
                weights_by_alpha[alpha] = z_train.T @ dual_coef

    return weights_by_alpha, intercept


def _build_fold_assignments(
    n_samples: int,
    n_splits: int,
    groups: Sequence[object] | None,
) -> np.ndarray:
    """Assign each row to a deterministic fold in ``0..n_splits-1``.

    Without ``groups``, uses contiguous blocks so adjacent correlated rows remain
    grouped together; with ``groups``, uses largest-first greedy bin packing.
    """
    k = _validate_int(n_splits, "n_splits", min_value=2)
    if groups is None:
        if n_samples < k:
            raise ValueError(f"n_samples ({n_samples}) must be >= n_splits ({k})")
        return (np.arange(n_samples, dtype=np.int64) * k) // n_samples
    if isinstance(groups, (str, bytes, bytearray)):
        raise ValueError("groups must be a 1D sequence of group labels, not a string")
    if isinstance(groups, np.ndarray) and groups.ndim != 1:
        raise ValueError(f"groups must be 1D, got {groups.ndim}D")
    if len(groups) != n_samples:
        raise ValueError(
            f"groups length ({len(groups)}) must match n_samples ({n_samples})"
        )
    group_indices: dict[object, list[int]] = {}
    for idx, grp in enumerate(groups):
        try:
            group_indices.setdefault(grp, []).append(idx)
        except TypeError as exc:
            raise ValueError(f"groups[{idx}] is unhashable") from exc
    if len(group_indices) < k:
        raise ValueError(
            f"number of unique groups ({len(group_indices)}) must be >= n_splits ({k})"
        )
    ordered = sorted(
        group_indices.items(), key=lambda item: (-len(item[1]), str(item[0]))
    )
    fold_sizes = [0] * k
    fold_ids = np.empty(n_samples, dtype=np.int64)
    for _, idxs in ordered:
        target_fold = min(range(k), key=lambda f: (fold_sizes[f], f))
        fold_ids[idxs] = target_fold
        fold_sizes[target_fold] += len(idxs)
    return fold_ids


def _validate_fit_inputs(
    features: np.ndarray,
    targets: np.ndarray,
    target_name: str,
    target_transform: str,
    alphas: Sequence[float] | np.ndarray,
    clip_min: float | None,
    clip_max: float | None,
    min_scale: float,
    metadata: Mapping[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, ...], float]:
    _validate_target_config(target_name, target_transform, clip_min, clip_max)
    if metadata is not None:
        _canonicalize_metadata(metadata)
    x = _coerce_numeric_array(features, "features")
    y_raw = _coerce_numeric_array(targets, "targets")
    if x.ndim != 2 or y_raw.ndim != 1:
        raise ValueError("features must be 2D (N, D) and targets must be 1D (N,)")
    if x.shape[0] < 2 or x.shape[1] < 1 or y_raw.shape[0] != x.shape[0]:
        raise ValueError(
            f"incompatible shapes: features={x.shape}, targets={y_raw.shape}"
        )
    y = _apply_forward_transform(y_raw, target_transform)
    min_scale_f = _validate_finite_float(min_scale, "min_scale")
    if min_scale_f <= 0.0:
        raise ValueError(f"min_scale must be > 0, got {min_scale_f}")
    if (
        isinstance(alphas, (str, bytes, bytearray))
        or not isinstance(alphas, (Sequence, np.ndarray))
        or (isinstance(alphas, np.ndarray) and alphas.ndim != 1)
        or len(alphas) == 0
    ):
        raise ValueError("alphas must be a non-empty 1D sequence of positive numbers")
    alpha_vals = [
        _validate_finite_float(a, f"alphas[{i}]") for i, a in enumerate(alphas)
    ]
    if any(a <= 0.0 for a in alpha_vals):
        raise ValueError("all alphas must be > 0")
    return x, y, tuple(sorted(set(alpha_vals))), min_scale_f


def _scaled_r2(y: np.ndarray, preds: np.ndarray) -> float:
    scale = max(float(np.max(np.abs(y))), float(np.max(np.abs(preds))))
    if scale == 0.0:
        return 0.0
    ys = y / scale
    ps = preds / scale
    centered = ys - ys.mean()
    ss_tot = float(np.dot(centered, centered))
    if ss_tot == 0.0:
        return 0.0
    diff = ys - ps
    ss_res = float(np.dot(diff, diff))
    return 1.0 - ss_res / ss_tot


def _cross_validate_alphas(
    x: np.ndarray,
    y: np.ndarray,
    alpha_tuple: tuple[float, ...],
    fold_ids: np.ndarray,
    n_splits: int,
    min_scale: float,
) -> dict[float, float]:
    n_samples = x.shape[0]
    sse_by_alpha: dict[float, float] = dict.fromkeys(alpha_tuple, 0.0)
    for fold in range(n_splits):
        val_mask = fold_ids == fold
        z_tr, mu_tr, sc_tr = _standardize_fit(x[~val_mask], min_scale=min_scale)
        z_va = (x[val_mask] - mu_tr) / sc_tr
        const_cols = np.all(z_tr == 0.0, axis=0)
        if np.any(const_cols):
            z_va[:, const_cols] = 0.0
        w_map, b_tr = _solve_ridge_multi_alpha(z_tr, y[~val_mask], alpha_tuple)
        y_va = y[val_mask]
        for a in alpha_tuple:
            with np.errstate(over="ignore", invalid="ignore"):
                err = (z_va @ w_map[a] + b_tr) - y_va
                fold_sse = float(np.dot(err, err))
            sse_by_alpha[a] = (
                sse_by_alpha[a] + fold_sse
                if math.isfinite(fold_sse) and math.isfinite(sse_by_alpha[a])
                else math.inf
            )
    return {a: sse_by_alpha[a] / float(n_samples) for a in alpha_tuple}


def fit_dual_ridge_regressor(
    features: np.ndarray,
    targets: np.ndarray,
    *,
    target_name: str,
    target_transform: str = "identity",
    alphas: Sequence[float] | np.ndarray = (1.0, 10.0, 100.0, 1000.0, 10000.0),
    groups: Sequence[object] | None = None,
    n_splits: int = 5,
    clip_min: float | None = None,
    clip_max: float | None = None,
    min_scale: float = 1e-8,
    metadata: Mapping[str, Any] | None = None,
) -> RidgeFitResult:
    """Fit a standardized L2 Ridge regressor with leak-free K-fold alpha selection.

    ``targets`` are passed in the ORIGINAL target scale; ``target_transform``
    (``"identity"``, ``"log"``, or ``"log1p"``) is applied before fitting so that
    ``LinearRegressorScorer.predict_target`` round-trips back to original units.
    Optional ``clip_min``/``clip_max`` bounds apply in the transformed space.
    Uses the primal solver when ``D <= N`` and the exact ``O(N^3)`` dual Gram solver
    when ``D > N``. On exact CV MSE ties, prefers the larger ``alpha``.
    """
    x, y, alpha_tuple, min_scale_f = _validate_fit_inputs(
        features,
        targets,
        target_name,
        target_transform,
        alphas,
        clip_min,
        clip_max,
        min_scale,
        metadata,
    )
    k = _validate_int(n_splits, "n_splits", min_value=2)
    fold_ids = _build_fold_assignments(x.shape[0], k, groups)
    cv_mse_by_alpha = _cross_validate_alphas(
        x, y, alpha_tuple, fold_ids, k, min_scale_f
    )
    finite_alphas = [a for a in alpha_tuple if math.isfinite(cv_mse_by_alpha[a])]
    if not finite_alphas:
        raise ValueError("all candidate alphas produced non-finite CV MSE")
    best_alpha = min(finite_alphas, key=lambda a: (cv_mse_by_alpha[a], -a))

    z_full, mu_full, sc_full = _standardize_fit(x, min_scale=min_scale_f)
    w_full_map, b_full = _solve_ridge_multi_alpha(z_full, y, (best_alpha,))
    w_full = w_full_map[best_alpha]
    if not np.isfinite(w_full).all():
        raise ValueError("selected alpha produced non-finite Ridge weights on full fit")
    preds_full = z_full @ w_full + b_full
    manifest = LinearRegressorManifest(
        schema=REGRESSOR_SCHEMA_VERSION,
        feature_dim=x.shape[1],
        target_name=target_name,
        target_transform=target_transform,
        alpha=best_alpha,
        mean=tuple(float(v) for v in mu_full),
        scale=tuple(float(v) for v in sc_full),
        weights=tuple(float(v) for v in w_full),
        intercept=b_full,
        clip_min=clip_min,
        clip_max=clip_max,
        metadata=dict(metadata) if metadata is not None else {},
    )
    return RidgeFitResult(
        manifest=manifest,
        best_alpha=best_alpha,
        cv_mse_by_alpha=cv_mse_by_alpha,
        train_r2=_scaled_r2(y, preds_full),
    )


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Vectorized 1-based average ranks with exact tie averaging."""
    n = values.shape[0]
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    is_new = np.empty(n + 1, dtype=bool)
    is_new[0] = True
    is_new[1:n] = sorted_vals[1:] != sorted_vals[:-1]
    is_new[n] = True
    boundaries = np.flatnonzero(is_new)
    starts = boundaries[:-1]
    ends = boundaries[1:]
    group_avg = 0.5 * (starts + 1 + ends)
    sorted_ranks = np.repeat(group_avg, ends - starts)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = sorted_ranks
    return ranks


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a_max = float(np.max(np.abs(a)))
    b_max = float(np.max(np.abs(b)))
    a_s = a if a_max == 0.0 else a / a_max
    b_s = b if b_max == 0.0 else b / b_max
    a_c = a_s - a_s.mean()
    b_c = b_s - b_s.mean()
    a_scale = float(np.max(np.abs(a_c)))
    b_scale = float(np.max(np.abs(b_c)))
    if a_scale == 0.0 or b_scale == 0.0:
        return 0.0
    a_n = a_c / a_scale
    b_n = b_c / b_scale
    denom = math.sqrt(float(np.dot(a_n, a_n)) * float(np.dot(b_n, b_n)))
    if denom == 0.0:
        return 0.0
    return float(np.clip(float(np.dot(a_n, b_n)) / denom, -1.0, 1.0))


def compute_regression_tail_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    tail_fraction: float = 0.20,
) -> RegressionTailMetrics:
    """Compute scale-normalized R^2, RMSE, MAE, Pearson, Spearman, and top-tail AUROC.

    ``tail_fraction`` records the requested top-tail fraction; when ties occur at the
    quantile boundary, ``tail_positive_count`` reflects the realized positive tail size.
    """
    yt = _coerce_numeric_array(y_true, "y_true")
    yp = _coerce_numeric_array(y_pred, "y_pred")
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape[0] != yp.shape[0]:
        raise ValueError("y_true and y_pred must be 1D arrays of matching length")
    n = yt.shape[0]
    if n < 2:
        raise ValueError(f"at least 2 samples are required, got {n}")
    frac = _validate_finite_float(tail_fraction, "tail_fraction")
    if not (0.0 < frac < 1.0):
        raise ValueError(f"tail_fraction must be in (0, 1), got {frac}")

    yt_max = float(np.max(np.abs(yt)))
    yt_unit = yt if yt_max == 0.0 else yt / yt_max
    if float(np.max(np.abs(yt_unit - yt_unit.mean()))) == 0.0:
        raise ValueError("y_true has zero variance; R^2 and tail AUROC are undefined")
    joint_scale = max(yt_max, float(np.max(np.abs(yp))))
    diff_s = (yt / joint_scale) - (yp / joint_scale)
    rmse = joint_scale * math.sqrt(float(np.mean(diff_s * diff_s)))
    mae = joint_scale * float(np.mean(np.abs(diff_s)))
    if not (math.isfinite(rmse) and math.isfinite(mae)):
        raise ValueError("RMSE/MAE overflowed float64 range for extreme input scales")
    r2 = _scaled_r2(yt, yp)
    pearson_r = _safe_pearson(yt, yp)
    ranks_yt = _average_ranks(yt)
    ranks_yp = _average_ranks(yp)
    spearman_rho = _safe_pearson(ranks_yt, ranks_yp)

    threshold = float(np.quantile(yt, 1.0 - frac))
    tail_mask = yt >= threshold
    if np.all(tail_mask):
        tail_mask = yt > threshold
    n_pos = int(np.sum(tail_mask))
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("cannot form non-trivial positive and negative tail classes")
    tail_auroc = (
        float(np.sum(ranks_yp[tail_mask])) - 0.5 * n_pos * (n_pos + 1)
    ) / float(n_pos * n_neg)

    return RegressionTailMetrics(
        n_samples=n,
        r2=r2,
        rmse=rmse,
        mae=mae,
        pearson_r=pearson_r,
        spearman_rho=spearman_rho,
        tail_fraction=frac,
        tail_threshold=threshold,
        tail_positive_count=n_pos,
        tail_auroc=tail_auroc,
    )
