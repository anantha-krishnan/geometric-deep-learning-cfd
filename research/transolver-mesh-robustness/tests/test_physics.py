"""Unit tests for physical quadrature, surface ordering, and force integration."""

from __future__ import annotations

import math
import unittest

import numpy as np
from numpy.typing import NDArray

from physics import (
    check_pressure_gauge_invariance,
    integrate_airfoil_forces,
    nodal_area_weights,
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
