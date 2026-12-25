"""Verify airfoil normalization, padded batches, and physical-unit loss."""

import json
from dataclasses import replace
from math import isclose, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from data.dataset import AirfoilMeshDataset, collate_airfoil_batch
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from physics.quadrature import sdf_compensated_area_weights

from train import AirfoilRelL2Loss


def _sample(xs: list[float], sample_id: str, fidelity_raw: float) -> AirfoilSample:
    x = np.asarray(xs, dtype=np.float64)
    is_wall = x % 2 == 0
    return AirfoilSample(
        sample_id=sample_id,
        fidelity_id="07",
        fidelity_raw=fidelity_raw,
        coords=np.column_stack((x, np.full_like(x, -2))),
        u_in=np.column_stack((np.where(is_wall, x + 2, 0), np.zeros_like(x))),
        sdf=(3 * x + 5)[:, None],
        normals=np.column_stack((np.ones_like(x), -np.ones_like(x))),
        on_surface=is_wall.astype(np.float64)[:, None],
        u=np.column_stack((x + 7, -2 * x - 3)),
        p=(3 * x + 20)[:, None],
        wss=np.column_stack((np.full_like(x, 0.25), x - 2)),
        connectivity=np.empty((0, 3), dtype=np.int64),
        aero_line_connectivity=np.empty((0, 2), dtype=np.int64),
        aero_line_length=np.empty(0),
        aero_line_normals=np.empty((0, 2)),
        aero_to_internal=np.empty(0, dtype=np.int64),
        cd_openfoam=0.1,
        cl_openfoam=1.0,
        metadata_json={},
        coeff_ref_json=None,
        raw_keys=[],
        raw_dtypes={},
    )


def _meshed_sample(
    xs: list[float], sample_id: str, fidelity_raw: float
) -> AirfoilSample:
    sample = _sample(xs, sample_id, fidelity_raw)
    coords = sample.coords.copy()
    coords[:, 1] += np.arange(len(xs)) % 2
    connectivity = np.arange(len(xs) - 2, dtype=np.int64)[:, None] + np.arange(3)
    return replace(sample, coords=coords, connectivity=connectivity)


def test_normalization_feature_target_separation_and_round_trip() -> None:
    samples = [_sample([0, 1, 2, 3], "case-a", 0.25), _sample([4, 5], "case-b", 0.75)]
    normalizer = AirfoilNormalizer.fit(samples)
    assert normalizer.target_std[3] == 1e-12  # constant wall shear channel
    np.testing.assert_array_equal(normalizer.u_in_mean, [4, 0])
    np.testing.assert_array_equal(normalizer.u_in_std, [2, 1])

    for sample in samples:
        coords, features, targets = normalizer.normalize_sample(sample)
        n = len(sample.coords)
        assert (coords.shape, features.shape, targets.shape) == ((n, 2), (n, 6), (n, 5))
        assert coords.dtype == features.dtype == targets.dtype == np.float32
        assert np.all((coords >= -1) & (coords <= 1))
        np.testing.assert_allclose(coords[:, 0], 2 * sample.coords[:, 0] / 5 - 1)
        np.testing.assert_array_equal(coords[:, 1], -np.ones(n))
        np.testing.assert_array_equal(features[:, :2][sample.u_in == 0], 0)
        nonzero = sample.u_in[:, 0] != 0
        np.testing.assert_array_equal(
            features[nonzero, 0], (sample.u_in[nonzero, 0] - 4) / 2
        )
        np.testing.assert_allclose(
            features[:, 2], (sample.sdf[:, 0] - 12.5) / sqrt(31.5)
        )
        np.testing.assert_array_equal(features[:, 3:5], sample.normals)
        np.testing.assert_array_equal(features[:, 5:], sample.on_surface)

        expected = np.column_stack((sample.u, sample.p, sample.wss))
        np.testing.assert_allclose(
            normalizer.denormalize_targets_np(targets), expected, atol=1e-5, rtol=0
        )
        tensor = torch.tensor(targets, dtype=torch.float64)[None, None]
        restored = normalizer.denormalize_targets(tensor)
        torch.testing.assert_close(
            restored, torch.from_numpy(expected)[None, None], atol=1e-5, rtol=0
        )
        assert restored.dtype == tensor.dtype and restored.device == tensor.device


def test_normalization_json_round_trip() -> None:
    sample = _sample([4], "single-node", 0.75)
    normalizer = AirfoilNormalizer.fit([sample])
    assert normalizer.u_in_std[0] == 1e-12  # one nonzero entry
    path = Path("normalizer.json")
    with patch.object(Path, "write_text", autospec=True) as write_text:
        normalizer.save_json(path)
    assert write_text.call_args is not None
    saved = write_text.call_args.args[1]
    write_text.assert_called_once_with(path, saved, encoding="utf-8")
    assert json.loads(saved) == normalizer.to_dict()
    with patch.object(
        Path, "read_text", autospec=True, return_value=saved
    ) as read_text:
        restored = AirfoilNormalizer.load_json(path)
    read_text.assert_called_once_with(path, encoding="utf-8")
    assert restored.to_dict() == normalizer.to_dict()
    for actual, expected in zip(
        restored.normalize_sample(sample),
        normalizer.normalize_sample(sample),
        strict=True,
    ):
        assert np.isfinite(actual).all()
        np.testing.assert_array_equal(actual, expected)


def test_collation_preserves_valid_entries_and_metadata() -> None:
    samples = [
        _meshed_sample([0, 1, 2, 3], "case-a", 0.25),
        _meshed_sample([4, 5, 6], "case-b", 0.75),
    ]
    with patch(
        "data.dataset.sdf_compensated_area_weights",
        wraps=sdf_compensated_area_weights,
    ) as area:
        dataset = AirfoilMeshDataset(samples, AirfoilNormalizer.fit(samples))
        assert area.call_count == len(samples)
        items = [dataset[0], dataset[1]]
        assert area.call_count == len(samples)
    for item in items:
        weights = item["node_weights"]
        assert weights.shape == (item["n_nodes"],)
        assert weights.dtype == torch.float32 and weights.device.type == "cpu"
        assert torch.isfinite(weights).all() and (weights >= 0).all()
        assert abs(weights.sum().item() - 1.0) < 1e-6
    torch.testing.assert_close(items[0]["node_weights"], torch.tensor([1, 2, 2, 1]) / 6)

    batch = collate_airfoil_batch(items)
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    weights = batch["node_weights"]
    assert weights.shape == mask.shape and weights.dtype == torch.float32
    assert (weights[~mask] == 0.0).all()
    torch.testing.assert_close(
        weights[mask], torch.cat([item["node_weights"] for item in items])
    )
    torch.testing.assert_close(batch["node_mask"], mask)
    for key in ("coords", "features", "targets", "on_surface"):
        torch.testing.assert_close(
            batch[key][mask], torch.cat([item[key] for item in items])
        )
        torch.testing.assert_close(
            batch[key][~mask], torch.zeros_like(batch[key][~mask])
        )
    torch.testing.assert_close(batch["fidelity"], torch.tensor([[0.25], [0.75]]))
    assert batch["sample_id"] == ["case-a", "case-b"]
    assert batch["fidelity_id"] == ["07", "07"]
    assert batch["n_nodes"] == [4, 3]


def test_dataset_rejects_mesh_without_positive_area() -> None:
    sample = _sample([0, 1, 2], "degenerate", 0.25)
    with pytest.raises(ValueError, match="degenerate/07"):
        AirfoilMeshDataset([sample], AirfoilNormalizer.fit([sample]))


def test_dataset_loads_paths_and_subsamples_in_original_order() -> None:
    sample = _meshed_sample([0, 1, 2, 3], "case-a", 0.75)
    normalizer = AirfoilNormalizer.fit([sample])
    path = Path("case-a") / "07.h5"
    with patch("data.dataset.load_airfoil_hdf5", return_value=sample) as load:
        dataset = AirfoilMeshDataset(
            [path], normalizer, max_nodes=2, fixed_fidelity=0.0
        )
    load.assert_called_once_with(path)
    with patch(
        "data.dataset.np.random.choice", return_value=np.array([3, 1])
    ) as choice:
        item = dataset[0]
    choice.assert_called_once_with(4, 2, replace=False)
    whole = AirfoilMeshDataset([sample], normalizer)[0]
    for key in ("coords", "features", "targets", "on_surface"):
        torch.testing.assert_close(item[key], whole[key][[1, 3]])
    torch.testing.assert_close(item["node_weights"], torch.tensor([2 / 3, 1 / 3]))
    torch.testing.assert_close(item["fidelity"], torch.tensor([0.0]))
    assert (item["n_nodes"], item["fidelity_id"]) == (2, "07")


def test_dataset_keeps_positive_mass_when_subsampling_isolated_nodes() -> None:
    sample = _meshed_sample([0, 1, 2, 3], "case-a", 0.25)
    sample = replace(sample, connectivity=sample.connectivity[:1])
    dataset = AirfoilMeshDataset([sample], AirfoilNormalizer.fit([sample]), max_nodes=1)
    with patch("data.dataset.np.random.choice", side_effect=[np.array([3]), 1]):
        item = dataset[0]
    torch.testing.assert_close(item["node_weights"], torch.ones(1))


def test_dataset_sdf_compensated_quadrature_weights_and_padding() -> None:
    sample_a = replace(
        _meshed_sample([0, 1, 2, 3], "case-a", 0.25),
        sdf=np.array([[0.0], [0.25], [0.5], [1.0]], dtype=np.float64),
    )
    sample_b = replace(
        _meshed_sample([4, 5, 6], "case-b", 0.75),
        sdf=np.array([[0.0], [0.5], [1.0]], dtype=np.float64),
    )
    samples = [sample_a, sample_b]
    normalizer = AirfoilNormalizer.fit(samples)

    ds_raw = AirfoilMeshDataset(
        samples,
        normalizer,
        quadrature_sdf_beta=0.0,
        quadrature_sdf_delta=1e-4,
    )
    ds_comp = AirfoilMeshDataset(
        samples,
        normalizer,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
    )

    comp_items = [ds_comp[0], ds_comp[1]]
    raw_items = [ds_raw[0], ds_raw[1]]
    for raw_item, comp_item in zip(raw_items, comp_items, strict=True):
        weights = comp_item["node_weights"]
        assert weights.shape == (comp_item["n_nodes"],)
        assert weights.dtype == torch.float32 and weights.device.type == "cpu"
        assert torch.isfinite(weights).all() and (weights >= 0.0).all()
        assert abs(weights.sum().item() - 1.0) < 1e-6

        raw_ratio = (
            raw_item["node_weights"][0].item() / raw_item["node_weights"][-1].item()
        )
        comp_ratio = weights[0].item() / weights[-1].item()
        assert comp_ratio > raw_ratio * 1000.0
        assert isclose(comp_ratio / raw_ratio, (1.0 + 1e-4) / 1e-4, rel_tol=1e-4)

    batch = collate_airfoil_batch(comp_items)
    mask = batch["node_mask"]
    padded_weights = batch["node_weights"]
    assert padded_weights.shape == mask.shape and padded_weights.dtype == torch.float32
    assert torch.equal(padded_weights[~mask], torch.zeros_like(padded_weights[~mask]))
    torch.testing.assert_close(
        padded_weights[mask],
        torch.cat([item["node_weights"] for item in comp_items]),
    )

    with pytest.raises(ValueError, match="quadrature_sdf_delta"):
        AirfoilMeshDataset([], normalizer, quadrature_sdf_delta=0.0)
    with pytest.raises(ValueError, match="quadrature_sdf_beta"):
        AirfoilMeshDataset([], normalizer, quadrature_sdf_beta=-1.0)


def test_relative_l2_matches_physical_case_means_and_ignores_padding() -> None:
    sample = _sample([0, 1, 2, 3], "case-a", 0.25)
    normalizer = AirfoilNormalizer.fit([sample])
    physical_target = torch.tensor(
        [[[2, 1, 2, 2, 3], [0, 2, 1, 4, 0]], [[1, 0, 3, 7, 9], [0, 0, 0, 0, 0]]],
        dtype=torch.float64,
    )
    error = torch.tensor(
        [[[1, 0, 2, 0, 3], [0, 2, 0, 8, 7]], [[2, 1, 0, 8, 9], [0, 0, 0, 0, 0]]]
    )
    mean, std = (
        torch.from_numpy(normalizer.target_mean),
        torch.from_numpy(normalizer.target_std),
    )
    target_norm = (physical_target - mean) / std
    pred_norm = (physical_target + error - mean) / std
    target_norm[1, 1] = torch.inf
    pred_norm[1, 1] = torch.nan
    pred_norm.requires_grad_()
    node_mask = torch.tensor([[True, True], [True, False]])
    on_surface = torch.tensor([[1.0, 0.5], [0.0, 1.0]])
    loss, metrics = AirfoilRelL2Loss(eps=1.0)(
        pred_norm, target_norm, on_surface, node_mask, normalizer
    )

    volume = ((1 / sqrt(5) + 2 / sqrt(6) + 2 / sqrt(6)) / 3 + (2 / sqrt(2) + 1) / 3) / 2
    surface = ((2 / sqrt(5) + 3 / sqrt(10)) / 3) / 2  # second case has no wall
    for name, value in (
        ("volume_loss", volume),
        ("surface_loss", surface),
        ("total_loss", volume + surface),
    ):
        torch.testing.assert_close(
            metrics[name], torch.tensor(value, dtype=torch.float64)
        )
    torch.testing.assert_close(
        loss, torch.tensor(volume + surface, dtype=torch.float64)
    )
    loss.backward()
    grad = pred_norm.grad
    assert grad is not None and torch.isfinite(grad).all()
    torch.testing.assert_close(grad[~node_mask], torch.zeros_like(grad[~node_mask]))


def test_relative_l2_exact_match_with_no_wall_nodes_has_zero_gradient() -> None:
    sample = _meshed_sample([1, 3, 5], "case-a", 0.25)
    normalizer = AirfoilNormalizer.fit([sample])
    batch = collate_airfoil_batch([AirfoilMeshDataset([sample], normalizer)[0]])
    pred = batch["targets"].clone().requires_grad_()
    loss, metrics = AirfoilRelL2Loss()(
        pred, batch["targets"], batch["on_surface"], batch["node_mask"], normalizer
    )
    assert loss.item() == metrics["surface_loss"].item() == 0.0
    loss.backward()
    torch.testing.assert_close(pred.grad, torch.zeros_like(pred))
