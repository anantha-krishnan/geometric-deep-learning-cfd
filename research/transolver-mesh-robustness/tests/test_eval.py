"""Unit and real-pilot tests for common-domain remapping and Stage 3 evaluation metrics."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import numpy as np
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from eval import (
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    compute_physical_region_masks,
    ensure_ccw_connectivity,
    evaluate_native_accuracy,
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
    measure_remapping_roundtrip_error,
    sample_physical_targets,
)
from numpy.typing import NDArray
from physics.forces import integrate_airfoil_forces
from physics.quadrature import triangle_signed_areas

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PILOT_00560_DIR = PROJECT_ROOT / "datasets" / "multi-fidelity-airfoil" / "00560"
PROTOCOL_PATH = PROJECT_ROOT / "configs" / "stage3_eval_protocol.json"


def _make_annulus_mesh() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Build a square [-2, 2]^2 with a central square hole [-0.5, 0.5]^2."""
    coords = np.array(
        [
            [-2.0, -2.0],
            [2.0, -2.0],
            [2.0, 2.0],
            [-2.0, 2.0],
            [-0.5, -0.5],
            [0.5, -0.5],
            [0.5, 0.5],
            [-0.5, 0.5],
        ],
        dtype=np.float64,
    )
    ccw_tris = np.array(
        [
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return coords, ccw_tris


def _make_synthetic_airfoil_sample() -> AirfoilSample:
    """Build a small valid mesh sample covering near_wall, wake, and far_field regions."""
    coords = np.array(
        [
            [-1.0, -1.0],  # 0: far_field
            [2.5, -1.0],  # 1: far_field
            [2.5, 0.0],  # 2: wake
            [2.5, 1.0],  # 3: far_field
            [-1.0, 1.0],  # 4: far_field
            [0.2, -0.1],  # 5: wall (near_wall)
            [0.8, -0.1],  # 6: wall (near_wall)
            [0.8, 0.1],  # 7: wall (near_wall)
            [0.2, 0.1],  # 8: wall (near_wall)
            [1.5, 0.0],  # 9: wake
        ],
        dtype=np.float64,
    )
    connectivity = np.array(
        [
            [0, 1, 6],
            [0, 6, 5],
            [1, 2, 9],
            [1, 9, 6],
            [6, 9, 7],
            [2, 3, 9],
            [3, 7, 9],
            [3, 4, 8],
            [3, 8, 7],
            [4, 0, 5],
            [4, 5, 8],
        ],
        dtype=np.int64,
    )
    # Use clockwise triangles to mirror real dataset winding.
    connectivity_cw = connectivity[:, [0, 2, 1]]

    n_nodes = coords.shape[0]
    aero_to_internal = np.array([5, 6, 7, 8], dtype=np.int64)
    aero_line_connectivity = np.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=np.int64)
    wall_coords = coords[aero_to_internal]
    edges = (
        wall_coords[aero_line_connectivity[:, 1]]
        - wall_coords[aero_line_connectivity[:, 0]]
    )
    aero_line_length = np.linalg.norm(edges, axis=1)
    # Inward-pointing normals (matching real OpenFOAM dataset convention where normal_sign=+1).
    aero_line_normals = (
        np.column_stack((-edges[:, 1], edges[:, 0])) / aero_line_length[:, None]
    )

    on_surface = np.zeros((n_nodes, 1), dtype=np.float64)
    on_surface[aero_to_internal, 0] = 1.0

    # Distance to the inner box [0.2, 0.8] x [-0.1, 0.1].
    dx = np.maximum(np.maximum(0.2 - coords[:, 0], 0.0), coords[:, 0] - 0.8)
    dy = np.maximum(np.maximum(-0.1 - coords[:, 1], 0.0), coords[:, 1] - 0.1)
    sdf = np.hypot(dx, dy)[:, None]

    u_inf = 50.0
    aoa_deg = 5.0
    aoa_rad = math.radians(aoa_deg)
    u_in_vec = np.array(
        [u_inf * math.cos(aoa_rad), u_inf * math.sin(aoa_rad)], dtype=np.float64
    )
    u_in = np.tile(u_in_vec, (n_nodes, 1))

    x = coords[:, 0]
    y = coords[:, 1]
    u = np.column_stack((40.0 + 2.0 * x - y, 3.0 + 0.5 * x + 1.5 * y))
    p = (10.0 + 5.0 * x - 4.0 * y)[:, None]
    wss = np.zeros((n_nodes, 2), dtype=np.float64)
    wss[aero_to_internal, 0] = -2.0 - 0.5 * wall_coords[:, 0]
    wss[aero_to_internal, 1] = 0.25 + 0.5 * wall_coords[:, 1]

    gt_forces = integrate_airfoil_forces(
        p_internal=p[:, 0],
        wss_internal=wss,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=aero_line_connectivity,
        aero_line_length=aero_line_length,
        aero_line_normals=aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
    )

    return AirfoilSample(
        sample_id="synth-001",
        fidelity_id="07",
        coords=coords,
        u_in=u_in,
        sdf=sdf,
        normals=np.zeros((n_nodes, 2), dtype=np.float64),
        on_surface=on_surface,
        u=u,
        p=p,
        wss=wss,
        fidelity_raw=0.7,
        connectivity=connectivity_cw,
        aero_line_connectivity=aero_line_connectivity,
        aero_line_length=aero_line_length,
        aero_line_normals=aero_line_normals,
        aero_to_internal=aero_to_internal,
        cd_openfoam=gt_forces.cd_total,
        cl_openfoam=gt_forces.cl_total,
        metadata_json={"simulation_params": {"Uinf": u_inf, "aoa": aoa_deg}},
        coeff_ref_json=None,
        raw_keys=[],
        raw_dtypes={},
    )


def test_interpolate_volume_to_grid_cw_ccw_linear_field_and_hole_masking() -> None:
    coords, ccw_tris = _make_annulus_mesh()
    cw_tris = ccw_tris[:, [0, 2, 1]]
    mixed_tris = ccw_tris.copy()
    mixed_tris[::2] = cw_tris[::2]

    assert np.all(triangle_signed_areas(coords, ccw_tris) > 0.0)
    assert np.all(triangle_signed_areas(coords, cw_tris) < 0.0)
    assert np.all(
        triangle_signed_areas(coords, ensure_ccw_connectivity(coords, cw_tris)) > 0.0
    )

    # Exact linear multi-channel field f(x, y) = 2x - 3y + 1 and g(x, y) = -x + 0.5y - 2.
    f_nodes = 2.0 * coords[:, 0] - 3.0 * coords[:, 1] + 1.0
    g_nodes = -1.0 * coords[:, 0] + 0.5 * coords[:, 1] - 2.0
    values = np.column_stack((f_nodes, g_nodes))

    interior_pts = np.array(
        [[-1.0, -1.0], [1.2, 0.0], [0.0, 1.5], [-1.5, 0.3], [1.9, -1.8]],
        dtype=np.float64,
    )
    hole_pts = np.array([[0.0, 0.0], [0.2, -0.2], [-0.3, 0.3]], dtype=np.float64)
    exterior_pts = np.array([[2.5, 0.0], [-2.5, 2.5], [0.0, -2.1]], dtype=np.float64)
    query = np.vstack((interior_pts, hole_pts, exterior_pts))
    expected_valid = np.array(
        [True] * len(interior_pts) + [False] * (len(hole_pts) + len(exterior_pts)),
        dtype=np.bool_,
    )
    expected_interior = np.column_stack(
        (
            2.0 * interior_pts[:, 0] - 3.0 * interior_pts[:, 1] + 1.0,
            -1.0 * interior_pts[:, 0] + 0.5 * interior_pts[:, 1] - 2.0,
        )
    )

    results = []
    for tris in (ccw_tris, cw_tris, mixed_tris):
        interp_vals, valid_mask = interpolate_volume_to_grid(
            coords, tris, values, query
        )
        assert interp_vals.shape == (len(query), 2)
        assert valid_mask.dtype == np.dtype(np.bool_)
        np.testing.assert_array_equal(valid_mask, expected_valid)
        np.testing.assert_allclose(
            interp_vals[valid_mask], expected_interior, atol=1e-12, rtol=0.0
        )
        assert np.all(np.isnan(interp_vals[~valid_mask]))
        results.append(interp_vals[valid_mask])

    np.testing.assert_allclose(results[0], results[1], atol=1e-14, rtol=0.0)
    np.testing.assert_allclose(results[0], results[2], atol=1e-14, rtol=0.0)


def test_make_common_volume_grid_and_surface_arc_periodic_interpolation() -> None:
    grid_xy, cell_area = make_common_volume_grid()
    assert grid_xy.shape == (240 * 120, 2)
    assert math.isclose(float(grid_xy[:, 0].min()), -1.9, abs_tol=1e-15)
    assert math.isclose(float(grid_xy[:, 0].max()), 3.9, abs_tol=1e-15)
    assert math.isclose(float(grid_xy[:, 1].min()), -1.4, abs_tol=1e-15)
    assert math.isclose(float(grid_xy[:, 1].max()), 1.4, abs_tol=1e-15)
    expected_area = (5.8 / 239.0) * (2.8 / 119.0)
    assert math.isclose(cell_area, expected_area, rel_tol=1e-14)

    # Regular 128-gon on unit circle: arc length s = theta / (2*pi) from (1, 0) CCW.
    n_sides = 128
    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False, dtype=np.float64)
    coords_surf = np.column_stack((np.cos(angles), np.sin(angles)))
    v0 = np.arange(n_sides, dtype=np.int64)
    line_conn = np.column_stack((v0, (v0 + 1) % n_sides))
    surf_vals = np.column_stack((np.cos(angles), np.sin(2.0 * angles)))

    arc_vals = interpolate_surface_to_arc_grid(
        coords_surf, line_conn, surf_vals, n_grid=256
    )
    assert arc_vals.shape == (256, 2)
    s_grid = np.linspace(0.0, 1.0, 256, endpoint=False, dtype=np.float64)
    expected = np.column_stack(
        (np.cos(2.0 * math.pi * s_grid), np.sin(4.0 * math.pi * s_grid))
    )
    np.testing.assert_allclose(arc_vals, expected, atol=1.5e-3, rtol=0.0)
    # Periodic wrap check near s=0 / s=1 seam.
    assert math.isclose(float(arc_vals[0, 0]), 1.0, abs_tol=1e-12)
    assert abs(float(arc_vals[-1, 0]) - float(arc_vals[1, 0])) < 1e-12


def test_evaluate_native_accuracy_exact_zero_and_perturbation() -> None:
    sample = _make_synthetic_airfoil_sample()
    gt = sample_physical_targets(sample)

    masks = compute_physical_region_masks(sample.coords, sample.sdf)
    assert int(np.count_nonzero(masks["near_wall"])) == 4
    assert int(np.count_nonzero(masks["wake"])) == 2
    assert int(np.count_nonzero(masks["far_field"])) == 4
    assert np.all(
        (
            masks["near_wall"].astype(int)
            + masks["wake"].astype(int)
            + masks["far_field"].astype(int)
        )
        == 1
    )

    exact = evaluate_native_accuracy(sample, gt)
    zero_keys = [
        "volume_weighted_rmse",
        "volume_weighted_rel_l2",
        "volume_weighted_rmse_ux",
        "volume_weighted_rmse_uy",
        "volume_weighted_rmse_p",
        "volume_weighted_rel_l2_ux",
        "volume_weighted_rel_l2_uy",
        "volume_weighted_rel_l2_p",
        "surface_weighted_rmse",
        "surface_weighted_rel_l2",
        "surface_weighted_rmse_p",
        "surface_weighted_rmse_wss_x",
        "surface_weighted_rmse_wss_y",
        "surface_weighted_rel_l2_p",
        "surface_weighted_rel_l2_wss_x",
        "surface_weighted_rel_l2_wss_y",
        "region_near_wall_weighted_rmse",
        "region_near_wall_weighted_rel_l2",
        "region_wake_weighted_rmse",
        "region_wake_weighted_rel_l2",
        "region_far_field_weighted_rmse",
        "region_far_field_weighted_rel_l2",
        "volume_rel_l2",
        "surface_rel_l2",
        "total_rel_l2",
        "abs_err_cd_vs_of",
        "abs_err_cl_vs_of",
        "abs_err_cd_vs_gt_reint",
        "abs_err_cl_vs_gt_reint",
    ]
    for key in zero_keys:
        assert exact[key] == 0.0, f"Expected exact 0.0 for {key}, got {exact[key]}"

    # Uniform perturbation: +3 on u_x, -4 on u_y -> vector RMSE = 5.0; +0.5 on wss_x -> shifts Cd.
    perturbed = gt.copy()
    perturbed[:, 0] += 3.0
    perturbed[:, 1] -= 4.0
    perturbed[:, 3] += 0.5
    res = evaluate_native_accuracy(sample, perturbed)
    assert math.isclose(res["volume_weighted_rmse"], 5.0, rel_tol=1e-13)
    assert math.isclose(res["volume_weighted_rmse_ux"], 3.0, rel_tol=1e-13)
    assert math.isclose(res["volume_weighted_rmse_uy"], 4.0, rel_tol=1e-13)
    assert res["volume_weighted_rmse_p"] == 0.0
    assert math.isclose(res["surface_weighted_rmse_wss_x"], 0.5, rel_tol=1e-13)
    assert res["surface_weighted_rmse_p"] == 0.0
    assert res["abs_err_cd_vs_gt_reint"] > 0.0
    assert res["abs_err_cd_vs_of"] > 0.0
    assert res["volume_rel_l2"] > 0.0
    assert res["surface_rel_l2"] > 0.0


def test_aggregate_case_metrics_statistics() -> None:
    rows = [
        {"sample_id": "001", "flag": True, "err": 1.0, "cd": 0.01},
        {"sample_id": "002", "flag": False, "err": 2.0, "cd": 0.02},
        {"sample_id": "003", "flag": True, "err": 3.0, "cd": 0.03},
        {"sample_id": "004", "flag": False, "err": 4.0, "cd": 0.04},
        {"sample_id": "005", "flag": True, "err": 5.0, "cd": 0.05},
    ]
    agg = aggregate_case_metrics(rows)
    assert set(agg) == {"err", "cd"}
    assert math.isclose(agg["err"]["mean"], 3.0, abs_tol=1e-15)
    assert math.isclose(agg["err"]["median"], 3.0, abs_tol=1e-15)
    assert math.isclose(agg["err"]["std"], math.sqrt(2.0), abs_tol=1e-15)
    assert math.isclose(agg["err"]["p10"], 1.4, abs_tol=1e-15)
    assert math.isclose(agg["err"]["p90"], 4.6, abs_tol=1e-15)
    assert agg["err"]["n"] == 5.0


def test_stage3_eval_protocol_json_matches_approved_parameters() -> None:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert protocol["mesh_levels"]["triplet"] == ["00", "07", "09"]
    assert protocol["mesh_levels"]["medium_train"] == "07"
    assert protocol["conditioning"]["fixed_fidelity_raw"] == 0.7
    assert protocol["splits"]["train_cases"] == 96
    assert protocol["splits"]["val_cases"] == 16
    assert protocol["splits"]["test_cases"] == 40
    assert protocol["training_budget"]["optimizer_steps"] == 10000
    assert protocol["common_domain"]["volume_grid"]["nx"] == 240
    assert protocol["common_domain"]["volume_grid"]["ny"] == 120
    assert protocol["common_domain"]["surface_arc_grid"]["n_grid"] == 512


def test_compare_pair_on_common_domain_and_roundtrip_real_pilot_00560() -> None:
    paths = {lvl: PILOT_00560_DIR / f"{lvl}.h5" for lvl in ("00", "08", "10")}
    if not all(p.is_file() for p in paths.values()):
        raise unittest.SkipTest(
            "Stage 1 pilot HDF5 files for case 00560 are not present"
        )

    samples = {lvl: load_airfoil_hdf5(path) for lvl, path in paths.items()}
    targets = {lvl: sample_physical_targets(s) for lvl, s in samples.items()}
    grid_xy, _ = make_common_volume_grid()

    # 1. Identity and roundtrip sanity check on coarse mesh 00560/00.
    rt = measure_remapping_roundtrip_error(samples["00"], grid_xy)
    assert all(math.isfinite(v) for v in rt.values())
    assert rt["identity_volume_valid_fraction"] == 1.0
    assert rt["identity_volume_max_abs_err"] < 1e-9
    assert rt["identity_surface_max_abs_err"] < 1e-12
    assert rt["grid_valid_fraction"] > 0.98

    # 2. Native accuracy of exact ground truth on 00560/00.
    native_gt = evaluate_native_accuracy(samples["00"], targets["00"])
    assert native_gt["volume_weighted_rel_l2"] == 0.0
    assert native_gt["surface_weighted_rel_l2"] == 0.0
    assert native_gt["abs_err_cd_vs_gt_reint"] == 0.0
    assert native_gt["abs_err_cl_vs_gt_reint"] == 0.0
    assert native_gt["abs_err_cd_vs_of"] < 2e-3

    # 3. Real-mesh Metric C (CFD-reference differences) across 00 vs 08 vs 10.
    c_00_08 = compare_pair_on_common_domain(
        samples["00"], targets["00"], samples["08"], targets["08"], grid_xy
    )
    c_08_10 = compare_pair_on_common_domain(
        samples["08"], targets["08"], samples["10"], targets["10"], grid_xy
    )
    c_00_10 = compare_pair_on_common_domain(
        samples["00"], targets["00"], samples["10"], targets["10"], grid_xy
    )

    for pair_name, metrics in (
        ("00_08", c_00_08),
        ("08_10", c_08_10),
        ("00_10", c_00_10),
    ):
        numeric_vals = [
            v
            for v in metrics.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        assert all(math.isfinite(float(v)) for v in numeric_vals), (
            f"Non-finite Metric C value in pair {pair_name}: {metrics}"
        )
        assert metrics["n_shared_points"] > 28000
        assert metrics["volume_rel_l2"] > 0.0
        assert metrics["surface_rel_l2"] > 0.0

    # Mesh convergence sanity: 08 vs 10 should agree more closely than 00 vs 10.
    assert c_08_10["volume_rel_l2"] < c_00_10["volume_rel_l2"]
    assert c_08_10["surface_rel_l2"] < c_00_10["surface_rel_l2"]
