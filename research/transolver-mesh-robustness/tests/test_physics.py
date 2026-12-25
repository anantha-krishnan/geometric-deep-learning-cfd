"""Unit tests for physical quadrature, surface ordering, and force integration."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from models import AirfoilTransolver, TransolverAttention, TransolverConfig
from numpy.typing import NDArray
from torch import Tensor

from physics import (
    check_pressure_gauge_invariance,
    integrate_airfoil_forces,
    nodal_area_weights,
    sdf_compensated_area_weights,
    surface_arc_length_order,
    triangle_signed_areas,
    weighted_rel_l2,
    weighted_rmse,
)


def _make_regular_polygon(
    n_sides: int, radius: float
) -> tuple[
    NDArray[np.float64],
    NDArray[np.int64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Construct a CCW regular polygon with exact segment lengths and outward unit normals."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False, dtype=np.float64)
    coords = np.column_stack((radius * np.cos(angles), radius * np.sin(angles)))
    v0 = np.arange(n_sides, dtype=np.int64)
    v1 = (v0 + 1) % n_sides
    connectivity = np.column_stack((v0, v1))

    edges = coords[v1] - coords[v0]
    lengths = np.linalg.norm(edges, axis=1)
    # For a CCW loop, rotating edge tangent (dx, dy) clockwise gives outward normal (dy, -dx).
    normals = np.column_stack((edges[:, 1], -edges[:, 0])) / lengths[:, None]
    return coords, connectivity, lengths, normals


def test_unit_square_quadrature_and_weighted_metrics() -> None:
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=np.float64,
    )
    # Diagonal (0, 2) splits unit square into two CCW triangles of area 0.5 each.
    connectivity = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    signed = triangle_signed_areas(coords, connectivity)
    np.testing.assert_allclose(signed, np.array([0.5, 0.5]), atol=1e-15)

    # Reversing winding flips sign without changing nodal area weights.
    signed_cw = triangle_signed_areas(coords, connectivity[:, ::-1])
    np.testing.assert_allclose(signed_cw, np.array([-0.5, -0.5]), atol=1e-15)

    weights = nodal_area_weights(coords, connectivity)
    expected_weights = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0, 1.0 / 6.0])
    np.testing.assert_allclose(weights, expected_weights, atol=1e-15)
    assert np.all(weights > 0.0)
    assert math.isclose(float(np.sum(weights)), 1.0, abs_tol=1e-15)

    # 1D analytical weighted RMSE and relative L2.
    ref_1d = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    pred_1d = ref_1d + np.array([1.0, 2.0, -1.0, 0.0], dtype=np.float64)
    expected_mse_1d = (1.0 / 3.0) * 1.0 + (1.0 / 6.0) * 4.0 + (1.0 / 3.0) * 1.0
    expected_rmse_1d = math.sqrt(expected_mse_1d)
    assert math.isclose(
        weighted_rmse(pred_1d, ref_1d, weights), expected_rmse_1d, rel_tol=1e-14
    )

    expected_ref_rms_1d = math.sqrt(
        (1.0 / 3.0) * 1.0 + (1.0 / 6.0) * 4.0 + (1.0 / 3.0) * 9.0 + (1.0 / 6.0) * 16.0
    )
    rel_1d = weighted_rel_l2(pred_1d, ref_1d, weights)
    assert math.isclose(rel_1d, expected_rmse_1d / expected_ref_rms_1d, rel_tol=1e-14)
    assert math.isclose(
        weighted_rel_l2(pred_1d, ref_1d, weights * 7.5), rel_1d, rel_tol=1e-14
    )

    # 2D vector field weighted RMSE.
    ref_2d = np.array(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]], dtype=np.float64
    )
    pred_2d = ref_2d + np.array(
        [[3.0, 4.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64
    )
    expected_rmse_2d = math.sqrt((1.0 / 3.0) * 25.0)
    assert math.isclose(
        weighted_rmse(pred_2d, ref_2d, weights), expected_rmse_2d, rel_tol=1e-14
    )

    # Validation checks on bad weights.
    tc = unittest.TestCase()
    with tc.assertRaisesRegex(ValueError, "nonnegative"):
        weighted_rmse(pred_1d, ref_1d, np.array([0.5, -0.1, 0.3, 0.3]))
    with tc.assertRaisesRegex(ValueError, "strictly positive sum"):
        weighted_rmse(pred_1d, ref_1d, np.zeros(4, dtype=np.float64))


def test_polygon_forces_constant_linear_pressure_gauge_and_shear() -> None:
    n_sides = 64
    radius = 2.0
    u_inf = 10.0
    c_ref = 1.5

    coords, connectivity, lengths, normals = _make_regular_polygon(n_sides, radius)

    # Embed surface nodes inside a larger internal node array to verify aero_to_internal indexing.
    n_extra = 5
    aero_to_internal = np.arange(n_extra, n_extra + n_sides, dtype=np.int64)
    n_internal = n_extra + n_sides
    zero_wss = np.zeros((n_internal, 2), dtype=np.float64)

    # 1. Constant pressure -> zero net force and zero normal balance.
    p_const = np.full(n_internal, 42.0, dtype=np.float64)
    fb_const = integrate_airfoil_forces(
        p_internal=p_const,
        wss_internal=zero_wss,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=connectivity,
        aero_line_length=lengths,
        aero_line_normals=normals,
        u_inf=u_inf,
        aoa_deg=12.5,
        c_ref=c_ref,
    )
    assert abs(fb_const.cd_total) < 1e-12
    assert abs(fb_const.cl_total) < 1e-12
    assert fb_const.normal_balance_norm < 1e-12

    # 2. Linear pressure p = x -> exact polygon area force fx = A_poly ~= pi * R^2, fy = 0.
    p_lin = np.full(n_internal, 999.0, dtype=np.float64)
    p_lin[aero_to_internal] = coords[:, 0]
    fb_lin = integrate_airfoil_forces(
        p_internal=p_lin,
        wss_internal=zero_wss,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=connectivity,
        aero_line_length=lengths,
        aero_line_normals=normals,
        u_inf=u_inf,
        aoa_deg=0.0,
        c_ref=c_ref,
        normal_sign=1.0,
    )
    exact_poly_area = 0.5 * n_sides * (radius**2) * math.sin(2.0 * math.pi / n_sides)
    circle_area = math.pi * (radius**2)
    assert math.isclose(fb_lin.fx_pressure, exact_poly_area, rel_tol=1e-12)
    assert math.isclose(fb_lin.fx_pressure, circle_area, rel_tol=2e-3)
    assert abs(fb_lin.fy_pressure) < 1e-12
    assert math.isclose(
        fb_lin.cd_pressure,
        exact_poly_area / (0.5 * u_inf * u_inf * c_ref),
        rel_tol=1e-12,
    )
    assert abs(fb_lin.cl_pressure) < 1e-12

    # 3. Pressure gauge invariance at non-zero AoA.
    dcd, dcl = check_pressure_gauge_invariance(
        p_internal=p_lin,
        wss_internal=zero_wss,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=connectivity,
        aero_line_length=lengths,
        aero_line_normals=normals,
        u_inf=u_inf,
        aoa_deg=15.0,
        delta_p=1000.0,
        c_ref=c_ref,
    )
    assert dcd < 1e-12
    assert dcl < 1e-12

    # 4. Uniform wall shear stress integrates to wss_sign * tau * perimeter.
    tau = np.array([0.35, -0.15], dtype=np.float64)
    wss_uniform = np.zeros((n_internal, 2), dtype=np.float64)
    wss_uniform[aero_to_internal] = tau
    p_zero = np.zeros(n_internal, dtype=np.float64)
    perimeter = float(np.sum(lengths))

    fb_shear = integrate_airfoil_forces(
        p_internal=p_zero,
        wss_internal=wss_uniform,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=connectivity,
        aero_line_length=lengths,
        aero_line_normals=normals,
        u_inf=u_inf,
        aoa_deg=30.0,
        c_ref=c_ref,
        wss_sign=-1.0,
    )
    expected_fx_v = -1.0 * tau[0] * perimeter
    expected_fy_v = -1.0 * tau[1] * perimeter
    assert math.isclose(fb_shear.fx_viscous, expected_fx_v, rel_tol=1e-12)
    assert math.isclose(fb_shear.fy_viscous, expected_fy_v, rel_tol=1e-12)
    assert math.isclose(fb_shear.total_surface_length, perimeter, rel_tol=1e-12)

    aoa_rad = math.radians(30.0)
    q_ref = 0.5 * u_inf * u_inf * c_ref
    expected_cd_v = (
        expected_fx_v * math.cos(aoa_rad) + expected_fy_v * math.sin(aoa_rad)
    ) / q_ref
    expected_cl_v = (
        -expected_fx_v * math.sin(aoa_rad) + expected_fy_v * math.cos(aoa_rad)
    ) / q_ref
    assert math.isclose(fb_shear.cd_viscous, expected_cd_v, rel_tol=1e-12)
    assert math.isclose(fb_shear.cl_viscous, expected_cl_v, rel_tol=1e-12)
    assert math.isclose(fb_shear.cd_total, expected_cd_v, rel_tol=1e-12)
    assert math.isclose(fb_shear.cl_total, expected_cl_v, rel_tol=1e-12)


def test_surface_arc_length_order_closed_loop_and_validation() -> None:
    n_sides = 64
    coords, connectivity, _, _ = _make_regular_polygon(n_sides, radius=1.0)

    # Permute vertex order and reverse/shuffle segment orientation to test robustness.
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_sides)
    inv_perm = np.argsort(perm)
    coords_shuffled = coords[perm]
    conn_shuffled = inv_perm[connectivity]
    flip_mask = rng.random(n_sides) < 0.5
    conn_shuffled[flip_mask] = conn_shuffled[flip_mask, ::-1]
    conn_shuffled = conn_shuffled[rng.permutation(n_sides)]

    order, s = surface_arc_length_order(coords_shuffled, conn_shuffled)

    assert order.shape == (n_sides,)
    assert s.shape == (n_sides,)
    assert set(order.tolist()) == set(range(n_sides))
    assert math.isclose(float(s[0]), 0.0, abs_tol=1e-15)
    assert np.all(np.diff(s) > 0.0)
    assert np.all((s >= 0.0) & (s <= 1.0))

    # Starts at max-x trailing edge and goes CCW (upper surface first -> y > 0).
    ordered_coords = coords_shuffled[order]
    assert math.isclose(float(ordered_coords[0, 0]), 1.0, abs_tol=1e-15)
    assert float(ordered_coords[1, 1]) > 0.0
    # Halfway point on regular 64-gon is at leading edge (-1, 0) with s = 0.5.
    assert math.isclose(float(s[n_sides // 2]), 0.5, abs_tol=1e-14)
    assert math.isclose(float(ordered_coords[n_sides // 2, 0]), -1.0, abs_tol=1e-14)

    # close_loop=True closes back to the starting vertex at s = 1.0.
    order_closed, s_closed = surface_arc_length_order(
        coords_shuffled, conn_shuffled, close_loop=True
    )
    assert order_closed.shape == (n_sides + 1,)
    assert int(order_closed[-1]) == int(order_closed[0])
    assert math.isclose(float(s_closed[0]), 0.0, abs_tol=1e-15)
    assert math.isclose(float(s_closed[-1]), 1.0, abs_tol=1e-15)
    assert np.all(np.diff(s_closed) > 0.0)

    # Open polyline must be rejected.
    with unittest.TestCase().assertRaisesRegex(ValueError, "2-regular"):
        surface_arc_length_order(coords_shuffled, conn_shuffled[:-1])


def test_sdf_compensated_area_weights_beta_zero_and_element_splitting() -> None:
    coords_sq = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=np.float64,
    )
    conn_sq = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    sdf_sq = np.array([0.0, 0.25, 1.0, -0.1], dtype=np.float64)

    # 1. beta=0.0 matches nodal_area_weights identically for 1D and (N, 1) sdf.
    raw = nodal_area_weights(coords_sq, conn_sq)
    w_b0 = sdf_compensated_area_weights(coords_sq, conn_sq, sdf_sq, beta=0.0)
    w_b0_2d = sdf_compensated_area_weights(
        coords_sq, conn_sq, sdf_sq[:, None], beta=0.0, delta=1e-4
    )
    assert w_b0.dtype == np.float64
    np.testing.assert_array_equal(w_b0, raw)
    np.testing.assert_array_equal(w_b0_2d, raw)

    # Analytical check including clamping negative sdf to 0.0.
    delta = 1e-4
    w_b1 = sdf_compensated_area_weights(
        coords_sq, conn_sq, sdf_sq[:, None], beta=1.0, delta=delta
    )
    expected_b1 = raw * np.power(np.maximum(sdf_sq, 0.0) + delta, -1.0)
    np.testing.assert_allclose(w_b1, expected_b1, rtol=1e-14, atol=0.0)
    assert math.isclose(w_b1[3] / raw[3], w_b1[0] / raw[0], rel_tol=1e-14)

    # Parameter and input validation.
    tc = unittest.TestCase()
    with tc.assertRaisesRegex(ValueError, "delta"):
        sdf_compensated_area_weights(coords_sq, conn_sq, sdf_sq, beta=1.0, delta=0.0)
    with tc.assertRaisesRegex(ValueError, "delta"):
        sdf_compensated_area_weights(coords_sq, conn_sq, sdf_sq, beta=1.0, delta=np.nan)
    with tc.assertRaisesRegex(ValueError, "beta"):
        sdf_compensated_area_weights(coords_sq, conn_sq, sdf_sq, beta=-0.5, delta=1e-4)
    with tc.assertRaisesRegex(ValueError, "beta"):
        sdf_compensated_area_weights(
            coords_sq, conn_sq, sdf_sq, beta=np.inf, delta=1e-4
        )
    with tc.assertRaisesRegex(ValueError, "sdf"):
        sdf_compensated_area_weights(coords_sq, conn_sq, sdf_sq[:-1], beta=1.0)
    bad_sdf = sdf_sq.copy()
    bad_sdf[1] = np.nan
    with tc.assertRaisesRegex(ValueError, "finite"):
        sdf_compensated_area_weights(coords_sq, conn_sq, bad_sdf, beta=1.0)

    # 2. Subdividing a triangle at shared sdf preserves total compensated weight.
    sdf_tri = np.array([0.05, 0.05, 0.05, 1.0], dtype=np.float64)
    w_tri_orig = sdf_compensated_area_weights(
        coords_sq, conn_sq, sdf_tri, beta=1.0, delta=delta
    )
    coords_sub = np.vstack((coords_sq, np.array([[2.0 / 3.0, 1.0 / 3.0]])))
    conn_sub = np.array([[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 2, 3]], dtype=np.int64)
    sdf_sub = np.append(sdf_tri, 0.05)
    w_tri_sub = sdf_compensated_area_weights(
        coords_sub, conn_sub, sdf_sub, beta=1.0, delta=delta
    )
    assert math.isclose(float(w_tri_sub.sum()), float(w_tri_orig.sum()), rel_tol=1e-14)
    assert math.isclose(float(w_tri_sub[3]), float(w_tri_orig[3]), rel_tol=1e-14)

    # 3. Splitting a node into co-located copies at shared sdf preserves total weight
    # and exact AirfoilTransolver(use_area_quadrature=True) slice-pooling invariance.
    r1, r2 = 0.01, 1.0
    coords_orig = np.array(
        [
            [0.0, 0.0],
            [r1, 0.0],
            [0.0, r1],
            [-r1, 0.0],
            [0.0, -r1],
            [r2, 0.0],
            [0.0, r2],
            [-r2, 0.0],
            [0.0, -r2],
        ],
        dtype=np.float64,
    )
    conn_orig = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 8],
            [3, 8, 4],
            [4, 8, 5],
            [4, 5, 1],
        ],
        dtype=np.int64,
    )
    sdf_orig = np.array([0.0, r1, r1, r1, r1, r2, r2, r2, r2], dtype=np.float64)

    # Replace center node 0 with 4 co-located copies {0, 9, 10, 11}, one per inner fan triangle.
    coords_split = np.vstack((coords_orig, np.repeat(coords_orig[:1], 3, axis=0)))
    conn_split = conn_orig.copy()
    conn_split[1, 0] = 9
    conn_split[2, 0] = 10
    conn_split[3, 0] = 11
    sdf_split = np.concatenate((sdf_orig, np.zeros(3, dtype=np.float64)))

    w_orig = sdf_compensated_area_weights(
        coords_orig, conn_orig, sdf_orig, beta=1.0, delta=delta
    )
    w_split = sdf_compensated_area_weights(
        coords_split, conn_split, sdf_split, beta=1.0, delta=delta
    )
    assert math.isclose(float(w_split.sum()), float(w_orig.sum()), rel_tol=1e-14)
    assert math.isclose(
        float(w_split[0] + w_split[9:].sum()), float(w_orig[0]), rel_tol=1e-14
    )

    w_orig_norm = torch.from_numpy((w_orig / w_orig.sum()).astype(np.float32))[None]
    w_split_norm = torch.from_numpy((w_split / w_split.sum()).astype(np.float32))[None]

    torch.manual_seed(17)
    cfg_quad = TransolverConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=4,
        slice_num=8,
        mlp_ratio=2,
        cond_dim=8,
        pos_embed_dim=16,
        use_fidelity_cond=True,
        use_area_quadrature=True,
    )
    cfg_base = TransolverConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=4,
        slice_num=8,
        mlp_ratio=2,
        cond_dim=8,
        pos_embed_dim=16,
        use_fidelity_cond=True,
        use_area_quadrature=False,
    )
    model_quad = AirfoilTransolver(cfg_quad).eval()
    with torch.no_grad():
        for module in model_quad.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.fill_(0.1)
    model_base = AirfoilTransolver(cfg_base).eval()
    model_base.load_state_dict(model_quad.state_dict())

    n_orig = len(coords_orig)
    coords_t = torch.from_numpy(coords_orig.astype(np.float32))[None]
    coords_split_t = torch.from_numpy(coords_split.astype(np.float32))[None]
    features_t = torch.randn(1, n_orig, cfg_quad.feature_dim)
    features_split_t = torch.cat(
        (features_t, features_t[:, :1, :].repeat(1, 3, 1)), dim=1
    )
    mask_orig = torch.ones(1, n_orig, dtype=torch.bool)
    mask_split = torch.ones(1, n_orig + 3, dtype=torch.bool)
    fidelity = torch.tensor([[0.75]], dtype=torch.float32)

    with torch.no_grad():
        out_quad_orig = model_quad(
            coords_t, features_t, mask_orig, fidelity, node_weights=w_orig_norm
        )
        out_quad_split = model_quad(
            coords_split_t,
            features_split_t,
            mask_split,
            fidelity,
            node_weights=w_split_norm,
        )
        out_base_orig = model_base(coords_t, features_t, mask_orig, fidelity)
        out_base_split = model_base(
            coords_split_t, features_split_t, mask_split, fidelity
        )

    quad_diff = (out_quad_orig - out_quad_split[:, :n_orig]).abs().max().item()
    copies_diff = (out_quad_split[:, n_orig:] - out_quad_orig[:, :1]).abs().max().item()
    base_diff = (out_base_orig - out_base_split[:, :n_orig]).abs().max().item()
    assert quad_diff < 1e-5, f"SDF-compensated quadrature drifted by {quad_diff}"
    assert copies_diff < 1e-5, f"Split copies drifted by {copies_diff}"
    assert base_diff > 1e-4, f"Expected baseline drift on split node, got {base_diff}"

    # 4. fp32 vs fp64 slice-pooling accuracy with clamp_min(1e-15) under extreme scale spread.
    torch.manual_seed(29)
    r_tiny, r_far = 1e-8, 1.0
    coords_ms = np.array(
        [
            [0.0, 0.0],
            [r_tiny, 0.0],
            [0.0, r_tiny],
            [2.0, 0.0],
            [2.0 + r_far, 0.0],
            [2.0, r_far],
        ],
        dtype=np.float64,
    )
    conn_ms = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    sdf_ms = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    w_ms = sdf_compensated_area_weights(
        coords_ms, conn_ms, sdf_ms, beta=1.0, delta=delta
    )
    w_ms_norm = torch.from_numpy((w_ms / w_ms.sum()).astype(np.float32))[None]
    assert float(w_ms_norm[0, 0].item()) < 1e-10
    assert float(w_ms_norm[0, 3].item()) > 0.1

    dim, num_heads, slice_base = 32, 4, 8
    head_dim = dim // num_heads
    attn = TransolverAttention(
        dim=dim,
        num_heads=num_heads,
        slice_base=slice_base,
        use_area_quadrature=True,
        quadrature_eps=1e-15,
    ).eval()
    x_ms = torch.randn(1, len(coords_ms), dim, dtype=torch.float32)
    mask_ms = torch.ones(1, len(coords_ms), dtype=torch.bool)
    with torch.no_grad():
        # Route tiny near-wall nodes predominantly into slice 0 to test clamp_min(1e-15).
        attn.slice_proj.weight.zero_()
        attn.slice_proj.bias.zero_()
        attn.slice_proj.weight[0, 0] = 6.0
        attn.x_proj.weight.zero_()
        attn.x_proj.bias.zero_()
        x_ms[:, :3, 0] = 2.0
        x_ms[:, 3:, 0] = -2.0
        attn.x_proj.weight[0, 0] = 1.0

        x_mid_64 = rearrange(
            F.linear(
                x_ms.double(), attn.x_proj.weight.double(), attn.x_proj.bias.double()
            ),
            "b n (h c) -> b h n c",
            c=head_dim,
        )
        fx_mid_64 = rearrange(
            F.linear(
                x_ms.double(), attn.fx_proj.weight.double(), attn.fx_proj.bias.double()
            ),
            "b n (h c) -> b h n c",
            c=head_dim,
        )
        sw_64 = F.softmax(
            F.linear(
                x_mid_64,
                attn.slice_proj.weight.double(),
                attn.slice_proj.bias.double(),
            )
            / attn.temperature.double(),
            dim=-1,
        )
        w_64 = sw_64 * rearrange(w_ms_norm.double(), "b n -> b 1 n 1")
        denom_64 = w_64.sum(dim=2).clamp_min(1e-15).unsqueeze(-1)
        slice_att_ref = (
            einsum(fx_mid_64, w_64, "b h n c, b h n g -> b h g c") / denom_64
        )

    assert slice_att_ref[:, :, 0, :].abs().max().item() > 0.1

    captured: list[Tensor] = []

    def _capture_qkv(_module: torch.nn.Module, args: tuple[Tensor, ...]) -> None:
        captured.append(args[0].detach().clone())

    hook = attn.qkv.register_forward_pre_hook(_capture_qkv)
    try:
        with torch.no_grad():
            out_fp32 = attn(x_ms, mask=mask_ms, node_weights=w_ms_norm)
            slice_att_fp32 = captured.pop()
    finally:
        hook.remove()

    assert torch.isfinite(out_fp32).all()
    fp32_err = (slice_att_fp32.double() - slice_att_ref).abs().max().item()
    fp32_wall_err = (
        (slice_att_fp32[:, :, 0, :].double() - slice_att_ref[:, :, 0, :])
        .abs()
        .max()
        .item()
    )
    assert fp32_err < 1e-5, f"fp32 slice_att max err {fp32_err} >= 1e-5"
    assert fp32_wall_err < 1e-5, f"fp32 wall slice max err {fp32_wall_err} >= 1e-5"
