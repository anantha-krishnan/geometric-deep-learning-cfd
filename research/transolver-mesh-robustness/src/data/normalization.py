"""Training-split normalization for the airfoil input and target channels."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from .hdf5_io import AirfoilSample

_STD_FLOOR = 1e-12


def _targets(sample: AirfoilSample) -> NDArray[np.float64]:
    return np.concatenate((sample.u, sample.p, sample.wss), axis=1, dtype=np.float64)


def _mean_std(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # Match the upstream torch.std default (correction=1) for non-singletons.
    std = (
        values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros(values.shape[1])
    )
    return values.mean(axis=0), np.maximum(std, _STD_FLOOR)


@dataclass(frozen=True)
class AirfoilNormalizer:
    """Store training-node statistics in feature and target channel order."""

    coords_min: NDArray[np.float64]
    coords_max: NDArray[np.float64]
    u_in_mean: NDArray[np.float64]
    u_in_std: NDArray[np.float64]
    sdf_mean: NDArray[np.float64]
    sdf_std: NDArray[np.float64]
    target_mean: NDArray[np.float64]
    target_std: NDArray[np.float64]

    @classmethod
    def fit(cls, samples: Sequence[AirfoilSample]) -> AirfoilNormalizer:
        """Fit once on all training nodes, before subsampling or splitting batches."""
        if not samples or not any(len(sample.coords) for sample in samples):
            raise ValueError("Normalization requires at least one training node")
        coords = np.concatenate([sample.coords for sample in samples], dtype=np.float64)
        u_in = np.concatenate([sample.u_in for sample in samples], dtype=np.float64)
        sdf = np.concatenate([sample.sdf for sample in samples], dtype=np.float64)
        targets = np.concatenate([_targets(sample) for sample in samples])

        u_in_mean = np.zeros(2)
        u_in_std = np.ones(2)
        for channel, values in enumerate(u_in.T):
            nonzero = values[values != 0, None]
            if nonzero.size:
                mean, std = _mean_std(nonzero)
                u_in_mean[channel], u_in_std[channel] = mean[0], std[0]

        sdf_mean, sdf_std = _mean_std(sdf)
        target_mean, target_std = _mean_std(targets)
        return cls(
            coords_min=coords.min(axis=0),
            coords_max=coords.max(axis=0),
            u_in_mean=u_in_mean,
            u_in_std=u_in_std,
            sdf_mean=sdf_mean,
            sdf_std=sdf_std,
            target_mean=target_mean,
            target_std=target_std,
        )

    def normalize_sample(
        self, sample: AirfoilSample
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Return coordinates, six input features, and five targets as float32."""
        span = self.coords_max - self.coords_min
        coords = (
            2 * (sample.coords - self.coords_min) / np.where(span == 0, 1, span) - 1
        )
        u_in = np.where(
            sample.u_in != 0, (sample.u_in - self.u_in_mean) / self.u_in_std, 0
        )
        sdf = (sample.sdf - self.sdf_mean) / self.sdf_std
        features = np.concatenate(
            (u_in, sdf, sample.normals, sample.on_surface), axis=1
        )
        targets = (_targets(sample) - self.target_mean) / self.target_std
        return (
            coords.astype(np.float32),
            features.astype(np.float32),
            targets.astype(np.float32),
        )

    def denormalize_targets(self, targets_norm: torch.Tensor) -> torch.Tensor:
        """Restore physical units along the last axis without breaking autograd."""
        std = torch.as_tensor(
            self.target_std, dtype=targets_norm.dtype, device=targets_norm.device
        )
        mean = torch.as_tensor(
            self.target_mean, dtype=targets_norm.dtype, device=targets_norm.device
        )
        return targets_norm * std + mean

    def denormalize_targets_np(self, targets_norm: NDArray) -> NDArray[np.float64]:
        """Restore physical units along the last axis of a NumPy array."""
        return targets_norm * self.target_std + self.target_mean

    def to_dict(self) -> dict[str, list[float]]:
        """Return JSON-compatible training statistics."""
        return {
            field.name: getattr(self, field.name).tolist() for field in fields(self)
        }

    @classmethod
    def from_dict(cls, stats: Mapping[str, Sequence[float]]) -> AirfoilNormalizer:
        """Restore a normalizer from saved training statistics."""
        return cls(
            **{
                field.name: np.asarray(stats[field.name], dtype=np.float64)
                for field in fields(cls)
            }
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> AirfoilNormalizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
