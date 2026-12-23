"""PyTorch dataset and padded batching for variable-size airfoil meshes."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .hdf5_io import AirfoilSample, load_airfoil_hdf5
from .normalization import AirfoilNormalizer


class AirfoilMeshItem(TypedDict):
    coords: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    on_surface: torch.Tensor
    fidelity: torch.Tensor
    sample_id: str
    fidelity_id: str
    n_nodes: int


class AirfoilMeshBatch(TypedDict):
    coords: torch.Tensor
    features: torch.Tensor
    targets: torch.Tensor
    on_surface: torch.Tensor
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
    ) -> None:
        if max_nodes is not None and max_nodes <= 0:
            raise ValueError("max_nodes must be positive")
        self.samples = [
            sample
            if isinstance(sample, AirfoilSample)
            else load_airfoil_hdf5(Path(sample))
            for sample in samples
        ]
        self.normalizer = normalizer
        self.max_nodes = max_nodes
        self.fixed_fidelity = fixed_fidelity

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> AirfoilMeshItem:
        sample = self.samples[index]
        coords, features, targets = self.normalizer.normalize_sample(sample)
        if self.max_nodes is not None and len(coords) > self.max_nodes:
            keep = np.sort(np.random.choice(len(coords), self.max_nodes, replace=False))
            coords, features, targets = coords[keep], features[keep], targets[keep]

        features_tensor = torch.from_numpy(features)
        fidelity = (
            sample.fidelity_raw if self.fixed_fidelity is None else self.fixed_fidelity
        )
        return {
            "coords": torch.from_numpy(coords),
            "features": features_tensor,
            "targets": torch.from_numpy(targets),
            "on_surface": features_tensor[:, -1],
            "fidelity": torch.tensor([fidelity], dtype=torch.float32),
            "sample_id": sample.sample_id,
            "fidelity_id": sample.fidelity_id,
            "n_nodes": len(coords),
        }


def collate_airfoil_batch(batch: list[AirfoilMeshItem]) -> AirfoilMeshBatch:
    """Zero-pad each nodal tensor and mark real nodes with a boolean mask."""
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
        "node_mask": node_mask,
        "fidelity": torch.stack([item["fidelity"] for item in batch]),
        "sample_id": [item["sample_id"] for item in batch],
        "fidelity_id": [item["fidelity_id"] for item in batch],
        "n_nodes": [item["n_nodes"] for item in batch],
    }
