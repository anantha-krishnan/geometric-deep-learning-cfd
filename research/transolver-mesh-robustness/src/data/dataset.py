"""PyTorch dataset and padded batching for variable-size airfoil meshes."""

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from physics.dimensionless import (
    S2DimensionlessNormalizer,
    build_dimensionless_features,
    dimensionless_wind_targets,
)
from physics.quadrature import sdf_compensated_area_weights
from physics.se2_features import (
    SE2FeatureNormalizer,
    build_se2_features,
    wind_basis_from_u_in,
)
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .hdf5_io import AirfoilSample, load_airfoil_hdf5
from .normalization import AirfoilNormalizer


class _S2Fields(TypedDict):
    targets_dimensionless: NotRequired[torch.Tensor]
    rot_lab_to_wind: NotRequired[torch.Tensor]


class _SE2Fields(TypedDict):
    rot_lab_to_wind: NotRequired[torch.Tensor]
    targets_phys: NotRequired[torch.Tensor]


class _UnweightedAirfoilMeshItem(_SE2Fields, _S2Fields):
    coords: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    on_surface: torch.Tensor
    fidelity: torch.Tensor
    sample_id: str
    fidelity_id: str
    n_nodes: int


class AirfoilMeshItem(_UnweightedAirfoilMeshItem):
    node_weights: torch.Tensor


class AirfoilMeshBatch(_SE2Fields, _S2Fields):
    coords: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    on_surface: torch.Tensor
    node_weights: torch.Tensor
    node_mask: torch.Tensor
    fidelity: torch.Tensor
    sample_id: list[str]
    fidelity_id: list[str]
    n_nodes: list[int]


class _CachedSE2Sample(NamedTuple):
    coords: NDArray[np.float32]
    features: NDArray[np.float32]
    targets: NDArray[np.float32]
    rot_lab_to_wind: NDArray[np.float32]
    targets_phys: NDArray[np.float32]


class _CachedS2Sample(NamedTuple):
    coords: NDArray[np.float32]
    features: NDArray[np.float32]
    targets: NDArray[np.float32]
    targets_dimensionless: NDArray[np.float32]
    rot_lab_to_wind: NDArray[np.float32]


class AirfoilMeshDataset(Dataset[AirfoilMeshItem]):
    """Use loaded samples or load HDF5 paths eagerly with the shared reader."""

    def __init__(
        self,
        samples: Sequence[AirfoilSample | str | Path],
        normalizer: AirfoilNormalizer,
        max_nodes: int | None = None,
        fixed_fidelity: float | None = None,
        quadrature_sdf_beta: float = 0.0,
        quadrature_sdf_delta: float = 1e-4,
        se2_normalizer: SE2FeatureNormalizer | None = None,
        s2_normalizer: S2DimensionlessNormalizer | None = None,
    ) -> None:
        if max_nodes is not None and max_nodes <= 0:
            raise ValueError("max_nodes must be positive")
        if not np.isfinite(quadrature_sdf_delta) or quadrature_sdf_delta <= 0.0:
            raise ValueError("quadrature_sdf_delta must be finite and positive")
        if not np.isfinite(quadrature_sdf_beta) or quadrature_sdf_beta < 0.0:
            raise ValueError("quadrature_sdf_beta must be finite and nonnegative")
        self.samples = [
            sample
            if isinstance(sample, AirfoilSample)
            else load_airfoil_hdf5(Path(sample))
            for sample in samples
        ]
        if se2_normalizer is not None and s2_normalizer is not None:
            raise ValueError("S1 and S2 normalizers cannot be used together")
        self._node_weights: list[NDArray[np.float32]] = []
        for sample in self.samples:
            w = sdf_compensated_area_weights(
                sample.coords,
                sample.connectivity,
                sample.sdf,
                beta=quadrature_sdf_beta,
                delta=quadrature_sdf_delta,
            )
            total = w.sum()
            if (
                not np.isfinite(w).all()
                or (w < 0).any()
                or not np.isfinite(total)
                or total <= 0.0
            ):
                raise ValueError(
                    f"Invalid nodal area weights for {sample.sample_id}/{sample.fidelity_id}: "
                    "expected finite nonnegative weights with a positive, finite sum"
                )
            self._node_weights.append((w / total).astype(np.float32))
        self._se2_cache: list[_CachedSE2Sample] = []
        self._s2_cache: list[_CachedS2Sample] = []
        if s2_normalizer is not None:
            if not isinstance(s2_normalizer, S2DimensionlessNormalizer):
                raise TypeError("s2_normalizer must be an S2DimensionlessNormalizer")
            for sample in self.samples:
                features_raw = build_dimensionless_features(
                    sample,
                    r_anchor_delta=s2_normalizer.r_anchor_delta,
                    sdf_delta=s2_normalizer.sdf_delta,
                )
                dimensionless_targets = dimensionless_wind_targets(sample)
                rot_lab_to_wind, _ = wind_basis_from_u_in(sample.u_in)
                coords, _, _ = normalizer.normalize_sample(sample)
                self._s2_cache.append(
                    _CachedS2Sample(
                        coords,
                        s2_normalizer.normalize_features(features_raw),
                        s2_normalizer.normalize_targets(dimensionless_targets),
                        dimensionless_targets.astype(np.float32),
                        rot_lab_to_wind.astype(np.float32),
                    )
                )
        elif se2_normalizer is not None:
            for sample in self.samples:
                se2_raw, rot_lab_to_wind = build_se2_features(
                    sample,
                    r_anchor_delta=se2_normalizer.r_anchor_delta,
                    sdf_delta=se2_normalizer.sdf_delta,
                )
                coords, _, targets = normalizer.normalize_sample(sample)
                self._se2_cache.append(
                    _CachedSE2Sample(
                        coords,
                        se2_normalizer.normalize_features(se2_raw),
                        targets,
                        rot_lab_to_wind,
                        np.concatenate(
                            [sample.u, sample.p, sample.wss], axis=-1
                        ).astype(np.float32),
                    )
                )
        self.normalizer = normalizer
        self.max_nodes = max_nodes
        self.fixed_fidelity = fixed_fidelity
        self.quadrature_sdf_beta = quadrature_sdf_beta
        self.quadrature_sdf_delta = quadrature_sdf_delta
        self.s2_normalizer = s2_normalizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AirfoilMeshItem:
        sample = self.samples[index]
        rot_lab_to_wind = targets_phys = None
        targets_dimensionless = None
        if self._s2_cache:
            (
                coords,
                features,
                targets,
                targets_dimensionless,
                rot_lab_to_wind,
            ) = self._s2_cache[index]
        elif self._se2_cache:
            coords, features, targets, rot_lab_to_wind, targets_phys = self._se2_cache[
                index
            ]
        else:
            coords, features, targets = self.normalizer.normalize_sample(sample)
        w_norm = self._node_weights[index]
        if self.max_nodes is not None and len(coords) > self.max_nodes:
            keep = np.random.choice(len(coords), self.max_nodes, replace=False)
            if not w_norm[keep].any():
                # Isolated nodes are valid, but their weights alone cannot be normalized.
                keep[0] = np.random.choice(np.flatnonzero(w_norm > 0))
            keep.sort()
            coords, features, targets = coords[keep], features[keep], targets[keep]
            if targets_phys is not None:
                targets_phys = targets_phys[keep]
            if targets_dimensionless is not None:
                targets_dimensionless = targets_dimensionless[keep]
            w_norm = w_norm[keep]
            w_norm = (w_norm / w_norm.sum(dtype=np.float64)).astype(np.float32)

        features_tensor = torch.from_numpy(features)
        fidelity = (
            sample.fidelity_raw if self.fixed_fidelity is None else self.fixed_fidelity
        )
        item: AirfoilMeshItem = {
            "coords": torch.from_numpy(coords),
            "features": features_tensor,
            "targets": torch.from_numpy(targets),
            "on_surface": features_tensor[:, -1],
            "node_weights": torch.from_numpy(w_norm),
            "fidelity": torch.tensor([fidelity], dtype=torch.float32),
            "sample_id": sample.sample_id,
            "fidelity_id": sample.fidelity_id,
            "n_nodes": len(coords),
        }
        if rot_lab_to_wind is not None:
            item["rot_lab_to_wind"] = torch.from_numpy(rot_lab_to_wind)
        if targets_phys is not None:
            item["targets_phys"] = torch.from_numpy(targets_phys)
        if targets_dimensionless is not None:
            item["targets_dimensionless"] = torch.from_numpy(targets_dimensionless)
        return item


def collate_airfoil_batch(
    batch: Sequence[_UnweightedAirfoilMeshItem],
) -> AirfoilMeshBatch:
    """Zero-pad each nodal tensor and mark real nodes with a boolean mask."""
    weights = []
    for item in batch:
        w = item.get("node_weights")
        if isinstance(w, torch.Tensor):
            weights.append(w)
        else:
            # The Stage 2 synthetic benchmark builds items without mesh connectivity.
            n = len(item["coords"])
            weights.append(
                item["coords"].new_full((n,), 1.0 / max(n, 1), dtype=torch.float32)
            )
    coords = pad_sequence([item["coords"] for item in batch], batch_first=True)
    lengths = torch.tensor(
        [len(item["coords"]) for item in batch], device=coords.device
    )
    node_mask = torch.arange(coords.shape[1], device=coords.device) < lengths[:, None]
    collated: AirfoilMeshBatch = {
        "coords": coords,
        "features": pad_sequence(
            [item["features"] for item in batch], batch_first=True
        ),
        "targets": pad_sequence([item["targets"] for item in batch], batch_first=True),
        "on_surface": pad_sequence(
            [item["on_surface"] for item in batch], batch_first=True
        ),
        "node_weights": pad_sequence(
            weights,
            batch_first=True,
            padding_value=0.0,
        ),
        "node_mask": node_mask,
        "fidelity": torch.stack([item["fidelity"] for item in batch]),
        "sample_id": [item["sample_id"] for item in batch],
        "fidelity_id": [item["fidelity_id"] for item in batch],
        "n_nodes": [item["n_nodes"] for item in batch],
    }
    if any("rot_lab_to_wind" in item for item in batch):
        rotations = []
        for item in batch:
            if "rot_lab_to_wind" not in item:
                raise ValueError("Cannot mix samples without a wind-frame rotation")
            rotations.append(item["rot_lab_to_wind"])
        collated["rot_lab_to_wind"] = torch.stack(rotations)
    if any("targets_phys" in item for item in batch):
        physical_targets = []
        for item in batch:
            if "rot_lab_to_wind" not in item or "targets_phys" not in item:
                raise ValueError("Cannot mix SE(2) and legacy samples in one batch")
            physical_targets.append(item["targets_phys"])
        collated["targets_phys"] = pad_sequence(physical_targets, batch_first=True)
    if any("targets_dimensionless" in item for item in batch):
        if not all("targets_dimensionless" in item for item in batch):
            raise ValueError("Cannot mix S2 and non-S2 samples in one batch")
        collated["targets_dimensionless"] = pad_sequence(
            [item["targets_dimensionless"] for item in batch],
            batch_first=True,
        )
    return collated
