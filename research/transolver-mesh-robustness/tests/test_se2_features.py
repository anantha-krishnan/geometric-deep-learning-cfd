"""Unit tests for SE(2) setup-relative geometric features and target normalizer."""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.hdf5_io import AirfoilSample
from physics.se2_features import (
    SE2_CONTINUOUS_CHANNEL_INDICES,
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    SE2FeatureNormalizer,
    build_se2_features,
    closest_surface_displacement,
    detect_airfoil_le_te,
    wind_basis_from_u_in,
)


def _rotation_matrix_deg(angle_deg: float) -> NDArray[np.float64]:
    theta = math.radians(angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _make_synthetic_naca0012_sample(
    *,
    n_half: int = 40,
    aoa_deg: float = 7.5,
    u_inf: float = 55.0,
    sample_id: str = "synth_naca0012",
    seed: int = 123,
) -> AirfoilSample:
    """Create a closed NACA 0012 surface with sharp TE at (1, 0) and LE at (0, 0)."""
    beta = np.linspace(0.0, math.pi, n_half + 1, dtype=np.float64)
    x_dist = 0.5 * (1.0 - np.cos(beta))  # 0 at LE -> 1 at TE
    y_t = (
        5.0
        * 0.12
        * (
            0.2969 * np.sqrt(x_dist)
            - 0.1260 * x_dist
            - 0.3516 * (x_dist**2)
            + 0.2843 * (x_dist**3)
            - 0.1036 * (x_dist**4)
        )
    )
    y_t[0] = 0.0
    y_t[-1] = 0.0

    # CCW loop starting at TE (1, 0) -> upper surface -> LE (0, 0) -> lower surface.
    upper_x = x_dist[::-1]
    upper_y = y_t[::-1]
    lower_x = x_dist[1:-1]
    lower_y = -y_t[1:-1]

    surf_coords = np.column_stack(
        (
            np.concatenate((upper_x, lower_x)),
            np.concatenate((upper_y, lower_y)),
        )
    )
    n_surf = surf_coords.shape[0]
    v0 = np.arange(n_surf, dtype=np.int64)
    v1 = (v0 + 1) % n_surf
    line_conn = np.column_stack((v0, v1))

    edges = surf_coords[v1] - surf_coords[v0]
    seg_lengths = np.linalg.norm(edges, axis=1)
    # Outward normals for CCW loop: rotate edge tangent clockwise (dy, -dx).
    seg_normals = np.column_stack((edges[:, 1], -edges[:, 0])) / seg_lengths[:, None]

    # Nodal wall normals as normalized sum of incident segment normals.
    surf_normals = np.zeros_like(surf_coords)
    np.add.at(surf_normals, v0, seg_normals)
    np.add.at(surf_normals, v1, seg_normals)
    surf_normals /= np.linalg.norm(surf_normals, axis=1, keepdims=True)

    # Off-surface fluid nodes around the airfoil.
    rng = np.random.default_rng(seed)
    radii = np.array([0.005, 0.02, 0.08, 0.25, 0.8, 2.0], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False, dtype=np.float64)
    fluid_pts_list: list[NDArray[np.float64]] = []
    for r in radii:
        cx = 0.5 + (0.65 + r) * np.cos(angles)
        cy = (0.15 + r) * np.sin(angles)
        fluid_pts_list.append(np.column_stack((cx, cy)))
    fluid_coords = np.vstack(fluid_pts_list)

    coords = np.vstack((surf_coords, fluid_coords))
    n_total = coords.shape[0]
    on_surface = np.zeros((n_total, 1), dtype=np.float64)
    on_surface[:n_surf, 0] = 1.0

    normals = np.zeros((n_total, 2), dtype=np.float64)
    normals[:n_surf] = surf_normals

    d_surf = closest_surface_displacement(coords, surf_coords, line_conn, on_surface)
    sdf = np.linalg.norm(d_surf, axis=1, keepdims=True)

    aoa_rad = math.radians(aoa_deg)
    u_vec = np.array(
        [u_inf * math.cos(aoa_rad), u_inf * math.sin(aoa_rad)], dtype=np.float64
    )
    u_in = np.broadcast_to(u_vec[None, :], (n_total, 2)).copy()

    # Smooth synthetic velocity, pressure, and wall shear fields.
    u = u_in + 0.1 * u_inf * rng.standard_normal((n_total, 2))
    u[:n_surf] = 0.0
    p = 10.0 * np.cos(coords[:, 0:1]) - 5.0 * coords[:, 1:2]
    wss = np.zeros((n_total, 2), dtype=np.float64)
    wss[:n_surf] = rng.standard_normal((n_surf, 2)) * 2.5

    return AirfoilSample(
        sample_id=sample_id,
        fidelity_id="07",
        coords=coords,
        u_in=u_in,
        sdf=sdf,
        normals=normals,
        on_surface=on_surface,
        u=u,
        p=p,
        wss=wss,
        fidelity_raw=0.7,
        connectivity=np.empty((0, 3), dtype=np.int64),
        aero_line_connectivity=line_conn,
        aero_line_length=seg_lengths,
        aero_line_normals=seg_normals,
        aero_to_internal=np.arange(n_surf, dtype=np.int64),
        cd_openfoam=0.02,
        cl_openfoam=0.8,
        metadata_json={},
        coeff_ref_json=None,
        raw_keys=[],
        raw_dtypes={},
    )


def _transform_sample_se2(
    sample: AirfoilSample,
    angle_deg: float,
    translation: tuple[float, float],
) -> tuple[AirfoilSample, NDArray[np.float64], NDArray[np.float64]]:
    """Apply rigid SE(2) transformation x' = x @ R.T + t, v' = v @ R.T."""
    rot = _rotation_matrix_deg(angle_deg)
    trans = np.asarray(translation, dtype=np.float64)
    transformed = replace(
        sample,
        coords=sample.coords @ rot.T + trans[None, :],
        u_in=sample.u_in @ rot.T,
        normals=sample.normals @ rot.T,
        u=sample.u @ rot.T,
        wss=sample.wss @ rot.T,
        aero_line_normals=sample.aero_line_normals @ rot.T,
    )
    return transformed, rot, trans


def test_constants_and_feature_names() -> None:
    assert SE2_FEATURE_DIM == 17
    assert len(SE2_FEATURE_NAMES) == SE2_FEATURE_DIM
    assert len(set(SE2_FEATURE_NAMES)) == SE2_FEATURE_DIM
    assert SE2_CONTINUOUS_CHANNEL_INDICES == (0, 1, 2, 3, 4, 15)


def test_detect_airfoil_le_te_and_se2_equivariance() -> None:
    sample = _make_synthetic_naca0012_sample()
    surf_coords = sample.coords[sample.aero_to_internal]
    x_le, x_te = detect_airfoil_le_te(surf_coords, sample.aero_line_connectivity)

    np.testing.assert_allclose(x_le, np.array([0.0, 0.0]), atol=1e-12)
    np.testing.assert_allclose(x_te, np.array([1.0, 0.0]), atol=1e-12)

    for angle_deg in (37.0, -115.0):
        transformed, rot, trans = _transform_sample_se2(
            sample, angle_deg=angle_deg, translation=(10.5, -4.2)
        )
        t_surf = transformed.coords[transformed.aero_to_internal]
        x_le_t, x_te_t = detect_airfoil_le_te(
            t_surf, transformed.aero_line_connectivity
        )
        np.testing.assert_allclose(x_le_t, x_le @ rot.T + trans, atol=1e-12)
        np.testing.assert_allclose(x_te_t, x_te @ rot.T + trans, atol=1e-12)


def test_wind_basis_from_u_in() -> None:
    aoa = math.radians(23.0)
    u_mag_expected = 42.5
    u_vec = np.array(
        [u_mag_expected * math.cos(aoa), u_mag_expected * math.sin(aoa)],
        dtype=np.float64,
    )
    rot_1d, u_mag_1d = wind_basis_from_u_in(u_vec)
    rot_2d, u_mag_2d = wind_basis_from_u_in(np.tile(u_vec, (10, 1)))

    assert math.isclose(u_mag_1d, u_mag_expected, rel_tol=1e-14)
    assert math.isclose(u_mag_2d, u_mag_expected, rel_tol=1e-14)
    np.testing.assert_allclose(rot_1d, rot_2d, atol=1e-15)
    np.testing.assert_allclose(rot_1d.T @ rot_1d, np.eye(2), atol=1e-15)
    assert math.isclose(float(np.linalg.det(rot_1d)), 1.0, abs_tol=1e-15)
    np.testing.assert_allclose(
        u_vec @ rot_1d, np.array([u_mag_expected, 0.0]), atol=1e-13
    )

    with unittest.TestCase().assertRaisesRegex(ValueError, "strictly positive"):
        wind_basis_from_u_in(np.zeros((4, 2), dtype=np.float64))


def test_closest_surface_displacement_analytical() -> None:
    # Unit square [0, 1]^2 closed polyline.
    surf = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    segs = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    coords = np.array(
        [
            [0.5, 0.0],  # on surface -> explicitly zeroed
            [0.4, -0.3],  # projects onto bottom edge (0.4, 0.0)
            [1.3, 1.4],  # projects onto corner (1.0, 1.0)
            [-0.2, 0.7],  # projects onto left edge (0.0, 0.7)
            [0.6, 1.5],  # projects onto top edge (0.6, 1.0)
        ],
        dtype=np.float64,
    )
    on_surf = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    expected = np.array(
        [
            [0.0, 0.0],
            [0.0, -0.3],
            [0.3, 0.4],
            [-0.2, 0.0],
            [0.0, 0.5],
        ],
        dtype=np.float64,
    )
    d_surf = closest_surface_displacement(coords, surf, segs, on_surf, chunk_size=2)
    np.testing.assert_allclose(d_surf, expected, atol=1e-15)


def _check_build_se2_features_invariance(angle_deg: float) -> None:
    aoa_deg = 7.5
    sample = _make_synthetic_naca0012_sample(aoa_deg=aoa_deg, u_inf=55.0)
    feats_base, rot_base = build_se2_features(sample)

    assert feats_base.shape == (len(sample.coords), SE2_FEATURE_DIM)
    assert feats_base.dtype == np.float32
    assert rot_base.shape == (2, 2)
    assert rot_base.dtype == np.float32
    assert np.all(np.isfinite(feats_base))

    # Chord orientation channel [13:15] equals (cos alpha, -sin alpha).
    aoa_rad = math.radians(aoa_deg)
    expected_chord = np.array([math.cos(aoa_rad), -math.sin(aoa_rad)], dtype=np.float32)
    np.testing.assert_allclose(
        feats_base[:, 13:15],
        np.broadcast_to(expected_chord[None, :], (len(sample.coords), 2)),
        atol=1e-5,
    )

    # On-surface nodes have exact zero dir_surf [9:11].
    wall_mask = sample.on_surface[:, 0] > 0.5
    np.testing.assert_array_equal(feats_base[wall_mask, 9:11], 0.0)

    # Rigid SE(2) rotation + translation leaves all 17 channels invariant to < 1e-5.
    transformed, rot_se2, _ = _transform_sample_se2(
        sample, angle_deg=angle_deg, translation=(10.5, -4.2)
    )
    feats_t, rot_t = build_se2_features(transformed)

    max_diff = float(np.max(np.abs(feats_t - feats_base)))
    assert max_diff < 1e-5, f"SE(2) invariance error {max_diff:.3e} >= 1e-5"
    np.testing.assert_allclose(
        rot_t, (rot_se2 @ rot_base).astype(np.float32), atol=1e-5
    )


def test_build_se2_features_exact_se2_invariance_37deg() -> None:
    _check_build_se2_features_invariance(37.0)


def test_build_se2_features_exact_se2_invariance_neg115deg() -> None:
    _check_build_se2_features_invariance(-115.0)


def test_se2_normalizer_fit_channels_and_json_roundtrip() -> None:
    s1 = _make_synthetic_naca0012_sample(
        aoa_deg=4.0, u_inf=45.0, sample_id="s1", seed=1
    )
    s2 = _make_synthetic_naca0012_sample(
        aoa_deg=-3.0, u_inf=75.0, sample_id="s2", seed=2
    )
    normalizer = SE2FeatureNormalizer.fit([s1, s2])

    f1, _ = build_se2_features(s1)
    f2, _ = build_se2_features(s2)
    n1 = normalizer.normalize_features(f1)
    n2 = normalizer.normalize_features(f2)
    assert n1.dtype == np.float32

    # Continuous channels [0, 1, 2, 3, 4, 15] are standardized across training nodes.
    all_norm = np.concatenate((n1, n2), axis=0).astype(np.float64)
    cont_idx = list(SE2_CONTINUOUS_CHANNEL_INDICES)
    np.testing.assert_allclose(all_norm[:, cont_idx].mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(
        all_norm[:, cont_idx].std(axis=0, ddof=1), 1.0, atol=1e-5
    )

    # Unit-direction / normal / chord / binary channels [5..14, 16] are untouched.
    untouched = [i for i in range(SE2_FEATURE_DIM) if i not in cont_idx]
    np.testing.assert_array_equal(n1[:, untouched], f1[:, untouched])
    np.testing.assert_array_equal(n2[:, untouched], f2[:, untouched])

    # Torch Tensor input matches NumPy output.
    n1_torch = normalizer.normalize_features(torch.from_numpy(f1))
    torch.testing.assert_close(n1_torch, torch.from_numpy(n1), atol=1e-6, rtol=0.0)

    # JSON serialization roundtrip.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp_dir:
        out_path = Path(tmp_dir) / "se2_normalizer.json"
        normalizer.save_json(out_path)
        restored = SE2FeatureNormalizer.load_json(out_path)
    assert restored.to_dict() == normalizer.to_dict()
    np.testing.assert_array_equal(restored.normalize_features(f1), n1)


def _check_target_roundtrip_equivariance(angle_deg: float) -> None:
    s1 = _make_synthetic_naca0012_sample(
        aoa_deg=6.0, u_inf=5.0, sample_id="s1", seed=10
    )
    s2 = _make_synthetic_naca0012_sample(
        aoa_deg=-2.5, u_inf=6.5, sample_id="s2", seed=11
    )
    normalizer = SE2FeatureNormalizer.fit([s1, s2])

    _, rot1 = build_se2_features(s1)
    _, rot2 = build_se2_features(s2)

    y1 = np.concatenate((s1.u, s1.p, s1.wss), axis=1).astype(np.float32)
    y2 = np.concatenate((s2.u, s2.p, s2.wss), axis=1).astype(np.float32)

    # 1. Exact inverse on unbatched (N, 5) and batched (B, N, 5) tensors.
    y1_t = torch.from_numpy(y1)
    rot1_t = torch.from_numpy(rot1)
    w1_norm = normalizer.lab_targets_to_wind_norm(y1_t, rot1_t)
    y1_rec = normalizer.denormalize_and_rotate_targets_to_lab(w1_norm, rot1_t)
    torch.testing.assert_close(y1_rec, y1_t, atol=1e-4, rtol=1e-5)

    # Float64 exactness check to < 1e-12.
    y1_64 = torch.from_numpy(np.concatenate((s1.u, s1.p, s1.wss), axis=1))
    rot1_64, _ = wind_basis_from_u_in(s1.u_in)
    rot1_64_t = torch.from_numpy(rot1_64)
    w1_64 = normalizer.lab_targets_to_wind_norm(y1_64, rot1_64_t)
    y1_rec_64 = normalizer.denormalize_and_rotate_targets_to_lab(w1_64, rot1_64_t)
    torch.testing.assert_close(y1_rec_64, y1_64, atol=1e-12, rtol=1e-12)

    y_batch = torch.stack((torch.from_numpy(y1), torch.from_numpy(y2)), dim=0)
    rot_batch = torch.stack((torch.from_numpy(rot1), torch.from_numpy(rot2)), dim=0)
    w_batch = normalizer.lab_targets_to_wind_norm(y_batch, rot_batch)
    y_batch_rec = normalizer.denormalize_and_rotate_targets_to_lab(w_batch, rot_batch)
    torch.testing.assert_close(y_batch_rec, y_batch, atol=1e-4, rtol=1e-5)

    # 2. Strict SE(2) equivariance: identical wind-frame normalized prediction rotates as R v_lab.
    s1_rot, r_mat, _ = _transform_sample_se2(
        s1, angle_deg=angle_deg, translation=(10.5, -4.2)
    )
    s2_rot, _, _ = _transform_sample_se2(
        s2, angle_deg=angle_deg, translation=(10.5, -4.2)
    )
    _, rot1_r = build_se2_features(s1_rot)
    _, rot2_r = build_se2_features(s2_rot)

    gen = torch.Generator().manual_seed(2026)
    pred_wind_norm = torch.empty((2, len(s1.coords), 5), dtype=torch.float32).uniform_(
        -1.0, 1.0, generator=gen
    )
    pred_wind_norm.requires_grad_(True)

    rot_orig_batch = torch.stack(
        (torch.from_numpy(rot1), torch.from_numpy(rot2)), dim=0
    )
    rot_trans_batch = torch.stack(
        (torch.from_numpy(rot1_r), torch.from_numpy(rot2_r)), dim=0
    )

    lab_orig = normalizer.denormalize_and_rotate_targets_to_lab(
        pred_wind_norm, rot_orig_batch
    )
    lab_trans = normalizer.denormalize_and_rotate_targets_to_lab(
        pred_wind_norm, rot_trans_batch
    )

    r_torch = torch.from_numpy(r_mat.astype(np.float32))
    expected_u = torch.matmul(lab_orig[..., 0:2], r_torch.T)
    expected_p = lab_orig[..., 2:3]
    expected_wss = torch.matmul(lab_orig[..., 3:5], r_torch.T)
    expected_lab_trans = torch.cat((expected_u, expected_p, expected_wss), dim=-1)

    max_equiv_err = float(torch.max(torch.abs(lab_trans - expected_lab_trans)).item())
    assert max_equiv_err < 1e-5, f"SE(2) equivariance error {max_equiv_err:.3e} >= 1e-5"

    # Exact float64 equivariance check to < 1e-12.
    rot1_64_r, _ = wind_basis_from_u_in(s1_rot.u_in)
    rot2_64, _ = wind_basis_from_u_in(s2.u_in)
    rot2_64_r, _ = wind_basis_from_u_in(s2_rot.u_in)
    pred_64 = pred_wind_norm.detach().to(torch.float64)
    lab_orig_64 = normalizer.denormalize_and_rotate_targets_to_lab(
        pred_64,
        torch.stack((torch.from_numpy(rot1_64), torch.from_numpy(rot2_64)), dim=0),
    )
    lab_trans_64 = normalizer.denormalize_and_rotate_targets_to_lab(
        pred_64,
        torch.stack((torch.from_numpy(rot1_64_r), torch.from_numpy(rot2_64_r)), dim=0),
    )
    r_torch_64 = torch.from_numpy(r_mat)
    expected_64 = torch.cat(
        (
            torch.matmul(lab_orig_64[..., 0:2], r_torch_64.T),
            lab_orig_64[..., 2:3],
            torch.matmul(lab_orig_64[..., 3:5], r_torch_64.T),
        ),
        dim=-1,
    )
    max_equiv_err_64 = float(torch.max(torch.abs(lab_trans_64 - expected_64)).item())
    assert max_equiv_err_64 < 1e-12

    # 3. Differentiability check.
    loss = (lab_trans**2).mean()
    loss.backward()
    assert pred_wind_norm.grad is not None
    assert torch.all(torch.isfinite(pred_wind_norm.grad))
    assert float(pred_wind_norm.grad.abs().sum().item()) > 0.0


def test_se2_target_roundtrip_equivariance_and_autograd_37deg() -> None:
    _check_target_roundtrip_equivariance(37.0)


def test_se2_target_roundtrip_equivariance_and_autograd_neg115deg() -> None:
    _check_target_roundtrip_equivariance(-115.0)
