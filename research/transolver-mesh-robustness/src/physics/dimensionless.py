"""S2 Buckingham-Pi feature and target transforms on the frozen S1 basis."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch
from data.hdf5_io import AirfoilSample
from numpy.typing import NDArray
from torch import Tensor

from .se2_features import (
    SE2_CONTINUOUS_CHANNEL_INDICES,
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    build_se2_features,
    wind_basis_from_u_in,
)

_CONTINUOUS_IDX = np.asarray(SE2_CONTINUOUS_CHANNEL_INDICES, dtype=np.int64)
_STD_FLOOR = 1e-12
RE_METADATA_ABS_TOL = 1e-3
U_INF_METADATA_ABS_TOL = 1e-6
REFERENCE_CHORD_M = 1.0
REFERENCE_KINEMATIC_VISCOSITY_M2_S = 1.549815e-5
RE_PHYSICAL_REL_TOL = 2e-5
S2_CONTINUOUS_CHANNEL_INDICES = SE2_CONTINUOUS_CHANNEL_INDICES
S2_FEATURE_NAMES = (
    *SE2_FEATURE_NAMES[:15],
    "log_physical_reynolds",
    *SE2_FEATURE_NAMES[16:],
)
S2_SCHEMA_VERSION = 3


def physical_reynolds_from_speed(u_inf: float) -> float:
    if not math.isfinite(u_inf) or u_inf <= 0.0:
        raise ValueError(f"U_inf must be finite and positive, got {u_inf!r}")
    return u_inf * REFERENCE_CHORD_M / REFERENCE_KINEMATIC_VISCOSITY_M2_S


def reynolds_physics_provenance() -> dict[str, Any]:
    return {
        "feature_source": "nodal_u_in_derived_physical_reynolds",
        "feature_formula": "U_inf*reference_chord/reference_kinematic_viscosity",
        "metadata_reynolds_role": "consistency_audit_only",
        "physical_consistency_formula": "Re=U_inf*c/nu",
        "reference_chord_m": REFERENCE_CHORD_M,
        "reference_kinematic_viscosity_m2_s": REFERENCE_KINEMATIC_VISCOSITY_M2_S,
        "physical_relative_tolerance": RE_PHYSICAL_REL_TOL,
        "relative_difference_denominator": "metadata_reynolds",
    }


def reynolds_physical_diagnostics(
    metadata_reynolds: float, u_inf: float
) -> dict[str, float]:
    derived_reynolds = physical_reynolds_from_speed(u_inf)
    relative_difference = abs(metadata_reynolds - derived_reynolds) / metadata_reynolds
    return {
        "derived_reynolds": derived_reynolds,
        "re_physical_relative_difference": relative_difference,
    }


def validate_sample_reynolds(
    sample: AirfoilSample,
    *,
    expected_reynolds: float | None = None,
    expected_u_inf: float | None = None,
) -> tuple[float, float]:
    """Validate HDF5 condition metadata against nodal freestream and manifest values."""
    params = sample.metadata_json.get("simulation_params")
    if not isinstance(params, Mapping):
        raise TypeError(
            f"Missing simulation_params metadata for {sample.sample_id}/{sample.fidelity_id}"
        )
    try:
        metadata_re = float(params["reynolds"])
        metadata_u_inf = float(params["Uinf"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Missing finite Re/Uinf metadata for {sample.sample_id}/{sample.fidelity_id}"
        ) from exc
    if (
        not math.isfinite(metadata_re)
        or metadata_re <= 0.0
        or not math.isfinite(metadata_u_inf)
        or metadata_u_inf <= 0.0
    ):
        raise ValueError(
            f"Invalid nonpositive or nonfinite Re/Uinf metadata for "
            f"{sample.sample_id}/{sample.fidelity_id}"
        )

    u_in = np.asarray(sample.u_in, dtype=np.float64)
    if not np.allclose(u_in, u_in[0], rtol=0.0, atol=U_INF_METADATA_ABS_TOL):
        raise ValueError(
            f"Nonuniform freestream vector for {sample.sample_id}/{sample.fidelity_id}"
        )
    _, speed = wind_basis_from_u_in(u_in)
    if not math.isclose(
        metadata_u_inf, speed, rel_tol=0.0, abs_tol=U_INF_METADATA_ABS_TOL
    ):
        raise ValueError(
            f"Uinf metadata disagrees with nodal freestream for "
            f"{sample.sample_id}/{sample.fidelity_id}: {metadata_u_inf} vs {speed}"
        )
    physical = reynolds_physical_diagnostics(metadata_re, speed)
    if physical["re_physical_relative_difference"] > RE_PHYSICAL_REL_TOL:
        raise ValueError(
            f"Re metadata disagrees with U_inf*c/nu for "
            f"{sample.sample_id}/{sample.fidelity_id}: metadata Re={metadata_re}, "
            f"derived Re={physical['derived_reynolds']}, "
            f"relative difference={physical['re_physical_relative_difference']}"
        )
    if expected_reynolds is not None and not math.isclose(
        metadata_re,
        float(expected_reynolds),
        rel_tol=0.0,
        abs_tol=RE_METADATA_ABS_TOL,
    ):
        raise ValueError(
            f"Re metadata disagrees with manifest for {sample.sample_id}/"
            f"{sample.fidelity_id}: {metadata_re} vs {expected_reynolds}"
        )
    if expected_u_inf is not None and not math.isclose(
        metadata_u_inf,
        float(expected_u_inf),
        rel_tol=0.0,
        abs_tol=U_INF_METADATA_ABS_TOL,
    ):
        raise ValueError(
            f"Uinf metadata disagrees with manifest for {sample.sample_id}/"
            f"{sample.fidelity_id}: {metadata_u_inf} vs {expected_u_inf}"
        )
    return metadata_re, speed


def build_dimensionless_features(
    sample: AirfoilSample,
    r_anchor_delta: float = 0.01,
    sdf_delta: float = 1e-4,
) -> NDArray[np.float32]:
    """Build S1 features with log of Re derived from nodal freestream speed."""
    _, speed = validate_sample_reynolds(sample)
    reynolds = physical_reynolds_from_speed(speed)
    features, _ = build_se2_features(
        sample, r_anchor_delta=r_anchor_delta, sdf_delta=sdf_delta
    )
    features[:, 15] = np.float32(math.log(reynolds))
    return features


def dimensionless_wind_targets(sample: AirfoilSample) -> NDArray[np.float64]:
    """Return ``(u_wind/Uinf, p/q, wss_wind/q)`` with ``q = 0.5 Uinf**2``."""
    _, speed = validate_sample_reynolds(sample)
    rotation, _ = wind_basis_from_u_in(np.asarray(sample.u_in, dtype=np.float64))
    dynamic_pressure = 0.5 * speed**2
    velocity = np.asarray(sample.u, dtype=np.float64) @ rotation / speed
    pressure = np.asarray(sample.p, dtype=np.float64) / dynamic_pressure
    wall_shear = np.asarray(sample.wss, dtype=np.float64) @ rotation / dynamic_pressure
    return np.concatenate((velocity, pressure, wall_shear), axis=1)


@dataclass(frozen=True)
class S2DimensionlessNormalizer:
    """Train-only statistics for S2's log-Re feature and dimensionless targets."""

    mode: str
    schema_version: int
    feature_mean: NDArray[np.float64]
    feature_std: NDArray[np.float64]
    target_mean: NDArray[np.float64]
    target_std: NDArray[np.float64]
    r_anchor_delta: float = 0.01
    sdf_delta: float = 1e-4

    def __post_init__(self) -> None:
        if self.mode != "s2_buckingham_pi" or self.schema_version != S2_SCHEMA_VERSION:
            raise ValueError("Normalizer mode/schema does not match S2 schema v3")
        for name, value, shape in (
            ("feature_mean", self.feature_mean, (SE2_FEATURE_DIM,)),
            ("feature_std", self.feature_std, (SE2_FEATURE_DIM,)),
            ("target_mean", self.target_mean, (5,)),
            ("target_std", self.target_std, (5,)),
        ):
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite with shape {shape}")
        if np.any(self.feature_std <= 0.0) or np.any(self.target_std <= 0.0):
            raise ValueError("Normalizer standard deviations must be positive")
        if (
            not math.isfinite(self.r_anchor_delta)
            or self.r_anchor_delta <= 0.0
            or not math.isfinite(self.sdf_delta)
            or self.sdf_delta <= 0.0
        ):
            raise ValueError("Feature length scales must be finite and positive")

    @classmethod
    def fit(
        cls,
        samples: Sequence[AirfoilSample],
        r_anchor_delta: float = 0.01,
        sdf_delta: float = 1e-4,
    ) -> S2DimensionlessNormalizer:
        """Fit feature and target statistics on the supplied training samples only."""
        if not samples or not any(len(sample.coords) for sample in samples):
            raise ValueError("S2 normalization requires at least one training node")
        features = [
            build_dimensionless_features(sample, r_anchor_delta, sdf_delta)
            for sample in samples
        ]
        targets = [dimensionless_wind_targets(sample) for sample in samples]
        feature_values = np.concatenate(features, axis=0).astype(np.float64)
        target_values = np.concatenate(targets, axis=0).astype(np.float64)
        cont = feature_values[:, _CONTINUOUS_IDX]
        feature_mean = np.zeros(SE2_FEATURE_DIM, dtype=np.float64)
        feature_std = np.ones(SE2_FEATURE_DIM, dtype=np.float64)
        feature_mean[_CONTINUOUS_IDX] = cont.mean(axis=0)
        feature_std[_CONTINUOUS_IDX] = np.maximum(
            cont.std(axis=0, ddof=1) if len(cont) > 1 else 0.0, _STD_FLOOR
        )
        return cls(
            mode="s2_buckingham_pi",
            schema_version=S2_SCHEMA_VERSION,
            feature_mean=feature_mean,
            feature_std=feature_std,
            target_mean=target_values.mean(axis=0),
            target_std=np.maximum(
                target_values.std(axis=0, ddof=1)
                if len(target_values) > 1
                else np.zeros(5),
                _STD_FLOOR,
            ),
            r_anchor_delta=float(r_anchor_delta),
            sdf_delta=float(sdf_delta),
        )

    @overload
    def normalize_features(
        self, features: NDArray[np.floating[Any]]
    ) -> NDArray[np.float32]: ...

    @overload
    def normalize_features(self, features: Tensor) -> Tensor: ...

    def normalize_features(
        self, features: NDArray[np.floating[Any]] | Tensor
    ) -> NDArray[np.float32] | Tensor:
        if isinstance(features, Tensor):
            if features.shape[-1] != SE2_FEATURE_DIM:
                raise ValueError(f"Expected {SE2_FEATURE_DIM} feature channels")
            out = features.clone()
            idx = torch.as_tensor(_CONTINUOUS_IDX, device=features.device)
            mean = torch.as_tensor(
                self.feature_mean[_CONTINUOUS_IDX],
                dtype=features.dtype,
                device=features.device,
            )
            std = torch.as_tensor(
                self.feature_std[_CONTINUOUS_IDX],
                dtype=features.dtype,
                device=features.device,
            )
            out[..., idx] = (features[..., idx] - mean) / std
            return out
        values = np.asarray(features, dtype=np.float64)
        if values.shape[-1] != SE2_FEATURE_DIM:
            raise ValueError(f"Expected {SE2_FEATURE_DIM} feature channels")
        out_np = values.copy()
        out_np[..., _CONTINUOUS_IDX] = (
            values[..., _CONTINUOUS_IDX] - self.feature_mean[_CONTINUOUS_IDX]
        ) / self.feature_std[_CONTINUOUS_IDX]
        return out_np.astype(np.float32)

    @overload
    def normalize_targets(
        self, targets: NDArray[np.floating[Any]]
    ) -> NDArray[np.float32]: ...

    @overload
    def normalize_targets(self, targets: Tensor) -> Tensor: ...

    def normalize_targets(
        self, targets: NDArray[np.floating[Any]] | Tensor
    ) -> NDArray[np.float32] | Tensor:
        if isinstance(targets, Tensor):
            mean = torch.as_tensor(
                self.target_mean, dtype=targets.dtype, device=targets.device
            )
            std = torch.as_tensor(
                self.target_std, dtype=targets.dtype, device=targets.device
            )
            return (targets - mean) / std
        values = np.asarray(targets, dtype=np.float64)
        return ((values - self.target_mean) / self.target_std).astype(np.float32)

    def denormalize_targets(self, targets: Tensor) -> Tensor:
        mean = torch.as_tensor(
            self.target_mean, dtype=targets.dtype, device=targets.device
        )
        std = torch.as_tensor(
            self.target_std, dtype=targets.dtype, device=targets.device
        )
        return targets * std + mean

    def denormalize_targets_np(self, targets: NDArray) -> NDArray[np.float64]:
        return (
            np.asarray(targets, dtype=np.float64) * self.target_std + self.target_mean
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "schema_version": self.schema_version,
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "target_mean": self.target_mean.tolist(),
            "target_std": self.target_std.tolist(),
            "r_anchor_delta": self.r_anchor_delta,
            "sdf_delta": self.sdf_delta,
            "continuous_channel_indices": list(S2_CONTINUOUS_CHANNEL_INDICES),
            "feature_names": list(S2_FEATURE_NAMES),
            "feature_channel_15": "log_physical_reynolds",
            "reynolds_physics": reynolds_physics_provenance(),
            "target_representation": [
                "u_wind/U_inf",
                "p/(0.5*U_inf^2)",
                "wss_wind/(0.5*U_inf^2)",
            ],
        }

    @classmethod
    def from_dict(cls, stats: Mapping[str, Any]) -> S2DimensionlessNormalizer:
        if (
            stats.get("mode") != "s2_buckingham_pi"
            or stats.get("schema_version") != S2_SCHEMA_VERSION
            or stats.get("feature_channel_15") != "log_physical_reynolds"
            or stats.get("feature_names") != list(S2_FEATURE_NAMES)
            or stats.get("continuous_channel_indices")
            != list(S2_CONTINUOUS_CHANNEL_INDICES)
            or stats.get("reynolds_physics") != reynolds_physics_provenance()
            or stats.get("target_representation")
            != [
                "u_wind/U_inf",
                "p/(0.5*U_inf^2)",
                "wss_wind/(0.5*U_inf^2)",
            ]
        ):
            raise ValueError(
                "Normalizer mode/schema or channel layout does not match S2 schema v3"
            )
        return cls(
            mode="s2_buckingham_pi",
            schema_version=S2_SCHEMA_VERSION,
            feature_mean=np.asarray(stats["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(stats["feature_std"], dtype=np.float64),
            target_mean=np.asarray(stats["target_mean"], dtype=np.float64),
            target_std=np.asarray(stats["target_std"], dtype=np.float64),
            r_anchor_delta=float(stats["r_anchor_delta"]),
            sdf_delta=float(stats["sdf_delta"]),
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> S2DimensionlessNormalizer:
        return cls.from_json_bytes(Path(path).read_bytes())

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> S2DimensionlessNormalizer:
        return cls.from_dict(json.loads(raw.decode("utf-8")))

    @classmethod
    def load_verified_json(
        cls, path: str | Path, expected_sha256s: Sequence[str | None]
    ) -> tuple[S2DimensionlessNormalizer, str]:
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if not expected_sha256s or any(
            not isinstance(expected, str) or digest != expected
            for expected in expected_sha256s
        ):
            raise ValueError("S2 normalizer digest differs from run/checkpoint")
        return cls.from_json_bytes(raw), digest


def dimensionless_wind_to_lab(
    sample: AirfoilSample, targets: NDArray[np.floating[Any]]
) -> NDArray[np.float64]:
    """Decode dimensionless wind-frame ``(u, Cp, cf)`` into dimensional lab fields."""
    _, speed = validate_sample_reynolds(sample)
    rotation, _ = wind_basis_from_u_in(np.asarray(sample.u_in, dtype=np.float64))
    values = np.asarray(targets, dtype=np.float64)
    if values.ndim != 2 or values.shape != (len(sample.coords), 5):
        raise ValueError(
            f"Expected dimensionless targets with shape ({len(sample.coords)}, 5)"
        )
    dynamic_pressure = 0.5 * speed**2
    velocity = (values[:, :2] * speed) @ rotation.T
    pressure = values[:, 2:3] * dynamic_pressure
    wall_shear = (values[:, 3:5] * dynamic_pressure) @ rotation.T
    return np.concatenate((velocity, pressure, wall_shear), axis=1)


def rotate_dimensionless_targets_to_lab(
    targets: Tensor, rot_lab_to_wind: Tensor
) -> Tensor:
    """Rotate only dimensionless wind-frame vector channels into lab axes."""
    if targets.shape[-1] != 5:
        raise ValueError("S2 targets must have five channels")
    rotation = rot_lab_to_wind.transpose(-1, -2)
    if targets.ndim == 2:
        if rotation.shape != (2, 2):
            raise ValueError("Unbatched rotation must have shape (2, 2)")
        velocity = targets[..., :2] @ rotation
        wall_shear = targets[..., 3:5] @ rotation
    elif targets.ndim == 3:
        if rotation.shape != (targets.shape[0], 2, 2):
            raise ValueError("Batched rotations must have shape (B, 2, 2)")
        velocity = torch.bmm(targets[..., :2], rotation)
        wall_shear = torch.bmm(targets[..., 3:5], rotation)
    else:
        raise ValueError("S2 targets must have shape (N, 5) or (B, N, 5)")
    return torch.cat((velocity, targets[..., 2:3], wall_shear), dim=-1)
