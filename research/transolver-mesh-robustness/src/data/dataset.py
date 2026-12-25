"""PyTorch dataset and padded batching for variable-size airfoil meshes."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from physics.quadrature import sdf_compensated_area_weights
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .hdf5_io import AirfoilSample, load_airfoil_hdf5
from .normalization import AirfoilNormalizer


class _UnweightedAirfoilMeshItem(TypedDict):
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


class AirfoilMeshBatch(TypedDict):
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
        self.normalizer = normalizer
        self.max_nodes = max_nodes
        self.fixed_fidelity = fixed_fidelity
        self.quadrature_sdf_beta = quadrature_sdf_beta
        self.quadrature_sdf_delta = quadrature_sdf_delta

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AirfoilMeshItem:
        sample = self.samples[index]
        coords, features, targets = self.normalizer.normalize_sample(sample)
        w_norm = self._node_weights[index]
        if self.max_nodes is not None and len(coords) > self.max_nodes:
            keep = np.random.choice(len(coords), self.max_nodes, replace=False)
            if not w_norm[keep].any():
                # Isolated nodes are valid, but their weights alone cannot be normalized.
                keep[0] = np.random.choice(np.flatnonzero(w_norm > 0))
            keep.sort()
            coords, features, targets = coords[keep], features[keep], targets[keep]
            w_norm = w_norm[keep]
            w_norm = (w_norm / w_norm.sum(dtype=np.float64)).astype(np.float32)

        features_tensor = torch.from_numpy(features)
        fidelity = (
            sample.fidelity_raw if self.fixed_fidelity is None else self.fixed_fidelity
        )
        return {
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
    return {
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
