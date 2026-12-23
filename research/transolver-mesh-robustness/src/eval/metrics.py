"""Evaluation metrics for native accuracy (A), cross-mesh consistency (B), and CFD differences (C)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from data.hdf5_io import AirfoilSample
from numpy.typing import NDArray
from physics.forces import integrate_airfoil_forces
from physics.quadrature import nodal_area_weights, weighted_rel_l2, weighted_rmse

from .remapping import interpolate_surface_to_arc_grid, interpolate_volume_to_grid

VOLUME_CHANNEL_NAMES: tuple[str, str, str] = ("ux", "uy", "p")
SURFACE_CHANNEL_NAMES: tuple[str, str, str] = ("p", "wss_x", "wss_y")
PHYSICAL_REGIONS: tuple[str, str, str] = ("near_wall", "wake", "far_field")


def sample_physical_targets(sample: AirfoilSample) -> NDArray[np.float64]:
    """Assemble physical target channels ``[u_x, u_y, p, wss_x, wss_y]`` of shape ``(N, 5)``."""
    return np.concatenate((sample.u, sample.p, sample.wss), axis=1, dtype=np.float64)


def compute_physical_region_masks(
    coords: NDArray[np.float64],
    sdf: NDArray[np.float64],
) -> dict[str, NDArray[np.bool_]]:
    """Partition nodes into fixed chord-scaled physical regions (not node fractions).

    Regions:
        - ``near_wall``: ``sdf <= 0.05``
        - ``wake``: ``(x >= 1.0) & (abs(y) <= 0.5) & (sdf > 0.05)``
        - ``far_field``: ``~(near_wall | wake)``
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"coords must have shape (N, >=2), got {pts.shape}.")

    sdf_arr = np.asarray(sdf, dtype=np.float64)
    if sdf_arr.ndim == 2 and sdf_arr.shape[1] == 1:
        sdf_arr = sdf_arr[:, 0]
    if sdf_arr.ndim != 1 or sdf_arr.shape[0] != pts.shape[0]:
        raise ValueError(
            f"sdf must have shape ({pts.shape[0]},) or ({pts.shape[0]}, 1), "
            f"got {sdf_arr.shape}."
        )

    x = pts[:, 0]
    y = pts[:, 1]
    near_wall = sdf_arr <= 0.05
    wake = (x >= 1.0) & (np.abs(y) <= 0.5) & (sdf_arr > 0.05)
    far_field = ~(near_wall | wake)
    return {
        "near_wall": np.asarray(near_wall, dtype=np.bool_),
        "wake": np.asarray(wake, dtype=np.bool_),
        "far_field": np.asarray(far_field, dtype=np.bool_),
    }


def surface_vertex_length_weights(
    n_surface_nodes: int,
    aero_line_connectivity: NDArray[np.int64],
    aero_line_length: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute lumped surface vertex arc-length weights by splitting each segment length in half."""
    if n_surface_nodes <= 0:
        raise ValueError(f"n_surface_nodes must be positive, got {n_surface_nodes}.")
    segs = np.asarray(aero_line_connectivity, dtype=np.int64)
    lengths = np.asarray(aero_line_length, dtype=np.float64)
    if segs.ndim != 2 or segs.shape[1] != 2 or segs.shape[0] == 0:
        raise ValueError(
            f"aero_line_connectivity must have shape (S, 2) with S > 0, got {segs.shape}."
        )
    if lengths.ndim != 1 or lengths.shape[0] != segs.shape[0]:
        raise ValueError(
            f"aero_line_length must have shape ({segs.shape[0]},), got {lengths.shape}."
        )
    if int(segs.min()) < 0 or int(segs.max()) >= n_surface_nodes:
        raise ValueError(
            f"aero_line_connectivity indices out of bounds for {n_surface_nodes} surface nodes."
        )
    if np.any(lengths < 0.0) or not np.all(np.isfinite(lengths)):
        raise ValueError("aero_line_length must be finite and nonnegative.")

    weights = np.zeros(n_surface_nodes, dtype=np.float64)
    half = 0.5 * lengths
    np.add.at(weights, segs[:, 0], half)
    np.add.at(weights, segs[:, 1], half)
    return weights


def _extract_freestream_conditions(sample: AirfoilSample) -> tuple[float, float]:
    """Return ``(u_inf, aoa_deg)`` from HDF5 simulation_params or nonzero ``u_in``."""
    sim = sample.metadata_json.get("simulation_params")
    if isinstance(sim, Mapping) and "Uinf" in sim and "aoa" in sim:
        return float(sim["Uinf"]), float(sim["aoa"])

    u_in = np.asarray(sample.u_in, dtype=np.float64)
    speeds = np.linalg.norm(u_in, axis=1)
    nonzero = speeds > 0.0
    if not np.any(nonzero):
        raise ValueError(
            f"Cannot determine freestream conditions for sample {sample.sample_id}: "
            "metadata_json lacks simulation_params.{Uinf,aoa} and u_in is all zeros."
        )
    mean_u_in = np.mean(u_in[nonzero], axis=0)
    u_inf = float(math.hypot(float(mean_u_in[0]), float(mean_u_in[1])))
    aoa_deg = float(math.degrees(math.atan2(float(mean_u_in[1]), float(mean_u_in[0]))))
    return u_inf, aoa_deg


def _upstream_unweighted_rel_l2(
    pred: NDArray[np.float64],
    ref: NDArray[np.float64],
    eps: float = 1e-8,
) -> float:
    """Match ``AirfoilRelL2Loss`` per-channel mean relative L2 on a single sample."""
    if pred.shape[0] == 0:
        return 0.0
    err_norm = np.linalg.norm(pred - ref, axis=0)
    ref_norm = np.sqrt(np.sum(ref * ref, axis=0) + eps)
    return float(np.mean(err_norm / ref_norm))


def _validate_physical_matrix(
    values: NDArray[np.float64],
    n_nodes: int,
    name: str,
) -> NDArray[np.float64]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (n_nodes, 5):
        raise ValueError(f"{name} must have shape ({n_nodes}, 5), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def evaluate_native_accuracy(
    sample: AirfoilSample,
    pred_phys: NDArray[np.float64],
) -> dict[str, Any]:
    """Compute Metric A: area/arc-weighted field accuracy, region breakdowns, and forces.

    Args:
        sample: Ground-truth ``AirfoilSample`` on its native mesh.
        pred_phys: Predicted physical fields of shape ``(N, 5)`` in channel order
            ``[u_x, u_y, p, wss_x, wss_y]``.

    Returns:
        Dictionary of native-mesh accuracy metrics including volume/surface
        weighted RMSE and relative L2 (overall, per channel, and per physical
        region), upstream unweighted relative L2, and integrated ``Cd``/``Cl``
        against both OpenFOAM references and nodal-reintegrated ground truth (D013).
    """
    n_nodes = sample.coords.shape[0]
    pred = _validate_physical_matrix(pred_phys, n_nodes, "pred_phys")
    gt = sample_physical_targets(sample)

    vol_weights = nodal_area_weights(sample.coords, sample.connectivity)
    a2i = np.asarray(sample.aero_to_internal, dtype=np.int64)
    surf_weights = surface_vertex_length_weights(
        a2i.shape[0], sample.aero_line_connectivity, sample.aero_line_length
    )

    pred_vol = pred[:, :3]
    gt_vol = gt[:, :3]
    pred_surf = pred[a2i, 2:5]
    gt_surf = gt[a2i, 2:5]

    out: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "fidelity_id": sample.fidelity_id,
        "n_nodes": int(n_nodes),
        "n_surface_nodes": int(a2i.shape[0]),
        "volume_weighted_rmse": weighted_rmse(pred_vol, gt_vol, vol_weights),
        "volume_weighted_rel_l2": weighted_rel_l2(pred_vol, gt_vol, vol_weights),
        "surface_weighted_rmse": weighted_rmse(pred_surf, gt_surf, surf_weights),
        "surface_weighted_rel_l2": weighted_rel_l2(pred_surf, gt_surf, surf_weights),
    }

    for idx, name in enumerate(VOLUME_CHANNEL_NAMES):
        out[f"volume_weighted_rmse_{name}"] = weighted_rmse(
            pred_vol[:, idx], gt_vol[:, idx], vol_weights
        )
        out[f"volume_weighted_rel_l2_{name}"] = weighted_rel_l2(
            pred_vol[:, idx], gt_vol[:, idx], vol_weights
        )

    for idx, name in enumerate(SURFACE_CHANNEL_NAMES):
        out[f"surface_weighted_rmse_{name}"] = weighted_rmse(
            pred_surf[:, idx], gt_surf[:, idx], surf_weights
        )
        out[f"surface_weighted_rel_l2_{name}"] = weighted_rel_l2(
            pred_surf[:, idx], gt_surf[:, idx], surf_weights
        )

    # Physical-region breakdowns (fixed chord-scaled coordinates).
    region_masks = compute_physical_region_masks(sample.coords, sample.sdf)
    for region in PHYSICAL_REGIONS:
        mask = region_masks[region]
        n_reg = int(np.count_nonzero(mask))
        out[f"region_{region}_n_nodes"] = n_reg
        reg_w = vol_weights[mask]
        reg_area = float(np.sum(reg_w)) if n_reg > 0 else 0.0
        out[f"region_{region}_area"] = reg_area
        if n_reg > 0 and reg_area > 0.0:
            out[f"region_{region}_weighted_rmse"] = weighted_rmse(
                pred_vol[mask], gt_vol[mask], reg_w
            )
            out[f"region_{region}_weighted_rel_l2"] = weighted_rel_l2(
                pred_vol[mask], gt_vol[mask], reg_w
            )
            for idx, name in enumerate(VOLUME_CHANNEL_NAMES):
                out[f"region_{region}_weighted_rel_l2_{name}"] = weighted_rel_l2(
                    pred_vol[mask, idx], gt_vol[mask, idx], reg_w
                )
        else:
            out[f"region_{region}_weighted_rmse"] = float("nan")
            out[f"region_{region}_weighted_rel_l2"] = float("nan")
            for name in VOLUME_CHANNEL_NAMES:
                out[f"region_{region}_weighted_rel_l2_{name}"] = float("nan")

    # Upstream-style unweighted per-channel relative L2 (directly comparable to AirfoilRelL2Loss).
    wall_mask = np.asarray(sample.on_surface[:, 0] > 0.5, dtype=np.bool_)
    vol_unweighted = _upstream_unweighted_rel_l2(pred_vol, gt_vol)
    surf_unweighted = _upstream_unweighted_rel_l2(
        pred[wall_mask, 2:5], gt[wall_mask, 2:5]
    )
    out["volume_rel_l2"] = vol_unweighted
    out["surface_rel_l2"] = surf_unweighted
    out["total_rel_l2"] = vol_unweighted + surf_unweighted

    # Integrated aerodynamic forces (D013: report vs both OpenFOAM and GT reintegrated).
    u_inf, aoa_deg = _extract_freestream_conditions(sample)
    pred_forces = integrate_airfoil_forces(
        p_internal=pred[:, 2],
        wss_internal=pred[:, 3:5],
        aero_to_internal=a2i,
        aero_line_connectivity=sample.aero_line_connectivity,
        aero_line_length=sample.aero_line_length,
        aero_line_normals=sample.aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
    )
    gt_forces = integrate_airfoil_forces(
        p_internal=gt[:, 2],
        wss_internal=gt[:, 3:5],
        aero_to_internal=a2i,
        aero_line_connectivity=sample.aero_line_connectivity,
        aero_line_length=sample.aero_line_length,
        aero_line_normals=sample.aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
    )

    cd_of = float(sample.cd_openfoam)
    cl_of = float(sample.cl_openfoam)
    out.update(
        {
            "cd_pred": pred_forces.cd_total,
            "cl_pred": pred_forces.cl_total,
            "cd_pred_pressure": pred_forces.cd_pressure,
            "cd_pred_viscous": pred_forces.cd_viscous,
            "cl_pred_pressure": pred_forces.cl_pressure,
            "cl_pred_viscous": pred_forces.cl_viscous,
            "cd_of": cd_of,
            "cl_of": cl_of,
            "cd_gt_reint": gt_forces.cd_total,
            "cl_gt_reint": gt_forces.cl_total,
            "abs_err_cd_vs_of": abs(pred_forces.cd_total - cd_of),
            "abs_err_cl_vs_of": abs(pred_forces.cl_total - cl_of),
            "abs_err_cd_vs_gt_reint": abs(pred_forces.cd_total - gt_forces.cd_total),
            "abs_err_cl_vs_gt_reint": abs(pred_forces.cl_total - gt_forces.cl_total),
        }
    )
    return out


def compare_pair_on_common_domain(
    sample_a: AirfoilSample,
    values_a: NDArray[np.float64],
    sample_b: AirfoilSample,
    values_b: NDArray[np.float64],
    grid_xy: NDArray[np.float64],
    n_surf_grid: int = 512,
) -> dict[str, Any]:
    """Compare two mesh solutions on the shared common volume grid, surface arc grid, and loads.

    Applies identically to **Metric B** (model predictions on mesh ``a`` vs mesh ``b``)
    and **Metric C** (CFD ground-truth fields on mesh ``a`` vs mesh ``b``).
    Relative L2 denominators use ``values_b`` as the reference (pass the finer mesh as ``b``
    for ``(coarse, fine)`` pairs).

    Args:
        sample_a: First mesh ``AirfoilSample``.
        values_a: Physical field matrix of shape ``(N_a, 5)`` for ``sample_a``.
        sample_b: Second (reference) mesh ``AirfoilSample``.
        values_b: Physical field matrix of shape ``(N_b, 5)`` for ``sample_b``.
        grid_xy: Fixed common-domain volume query points of shape ``(M, 2)``.
        n_surf_grid: Number of uniform surface arc-length points (default ``512``).

    Returns:
        Dictionary with volume/surface RMSE & relative L2 (overall and per channel),
        ``n_shared_points``, and native integrated ``abs_diff_cd`` / ``abs_diff_cl``.
    """
    vals_a = _validate_physical_matrix(values_a, sample_a.coords.shape[0], "values_a")
    vals_b = _validate_physical_matrix(values_b, sample_b.coords.shape[0], "values_b")

    grid_a, valid_a = interpolate_volume_to_grid(
        sample_a.coords, sample_a.connectivity, vals_a[:, :3], grid_xy
    )
    grid_b, valid_b = interpolate_volume_to_grid(
        sample_b.coords, sample_b.connectivity, vals_b[:, :3], grid_xy
    )
    shared_mask = valid_a & valid_b
    n_shared = int(np.count_nonzero(shared_mask))
    if n_shared == 0:
        raise ValueError(
            f"No shared valid volume grid points between {sample_a.sample_id}/{sample_a.fidelity_id} "
            f"and {sample_b.sample_id}/{sample_b.fidelity_id}."
        )

    vol_a = grid_a[shared_mask]
    vol_b = grid_b[shared_mask]
    w_vol = np.ones(n_shared, dtype=np.float64)

    a2i_a = np.asarray(sample_a.aero_to_internal, dtype=np.int64)
    a2i_b = np.asarray(sample_b.aero_to_internal, dtype=np.int64)
    surf_a = interpolate_surface_to_arc_grid(
        sample_a.coords[a2i_a],
        sample_a.aero_line_connectivity,
        vals_a[a2i_a, 2:5],
        n_grid=n_surf_grid,
    )
    surf_b = interpolate_surface_to_arc_grid(
        sample_b.coords[a2i_b],
        sample_b.aero_line_connectivity,
        vals_b[a2i_b, 2:5],
        n_grid=n_surf_grid,
    )
    w_surf = np.ones(n_surf_grid, dtype=np.float64)

    u_inf_a, aoa_a = _extract_freestream_conditions(sample_a)
    u_inf_b, aoa_b = _extract_freestream_conditions(sample_b)
    forces_a = integrate_airfoil_forces(
        p_internal=vals_a[:, 2],
        wss_internal=vals_a[:, 3:5],
        aero_to_internal=a2i_a,
        aero_line_connectivity=sample_a.aero_line_connectivity,
        aero_line_length=sample_a.aero_line_length,
        aero_line_normals=sample_a.aero_line_normals,
        u_inf=u_inf_a,
        aoa_deg=aoa_a,
    )
    forces_b = integrate_airfoil_forces(
        p_internal=vals_b[:, 2],
        wss_internal=vals_b[:, 3:5],
        aero_to_internal=a2i_b,
        aero_line_connectivity=sample_b.aero_line_connectivity,
        aero_line_length=sample_b.aero_line_length,
        aero_line_normals=sample_b.aero_line_normals,
        u_inf=u_inf_b,
        aoa_deg=aoa_b,
    )

    out: dict[str, Any] = {
        "sample_id_a": sample_a.sample_id,
        "sample_id_b": sample_b.sample_id,
        "fidelity_id_a": sample_a.fidelity_id,
        "fidelity_id_b": sample_b.fidelity_id,
        "n_shared_points": n_shared,
        "shared_valid_fraction": float(n_shared) / float(len(grid_xy)),
        "n_surf_grid": int(n_surf_grid),
        "volume_rmse": weighted_rmse(vol_a, vol_b, w_vol),
        "volume_rel_l2": weighted_rel_l2(vol_a, vol_b, w_vol),
        "surface_rmse": weighted_rmse(surf_a, surf_b, w_surf),
        "surface_rel_l2": weighted_rel_l2(surf_a, surf_b, w_surf),
        "cd_a": forces_a.cd_total,
        "cl_a": forces_a.cl_total,
        "cd_b": forces_b.cd_total,
        "cl_b": forces_b.cl_total,
        "abs_diff_cd": abs(forces_a.cd_total - forces_b.cd_total),
        "abs_diff_cl": abs(forces_a.cl_total - forces_b.cl_total),
    }

    for idx, name in enumerate(VOLUME_CHANNEL_NAMES):
        out[f"volume_rmse_{name}"] = weighted_rmse(vol_a[:, idx], vol_b[:, idx], w_vol)
        out[f"volume_rel_l2_{name}"] = weighted_rel_l2(
            vol_a[:, idx], vol_b[:, idx], w_vol
        )

    for idx, name in enumerate(SURFACE_CHANNEL_NAMES):
        out[f"surface_rmse_{name}"] = weighted_rmse(
            surf_a[:, idx], surf_b[:, idx], w_surf
        )
        out[f"surface_rel_l2_{name}"] = weighted_rel_l2(
            surf_a[:, idx], surf_b[:, idx], w_surf
        )

    return out


def aggregate_case_metrics(
    per_case_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Aggregate per-case scalar metrics across physical cases.

    Computes ``mean``, ``median``, ``std``, ``p10``, and ``p90`` (plus finite count ``n``)
    over physical cases — never pooling raw mesh nodes across cases.
    """
    if not per_case_rows:
        raise ValueError("per_case_rows must be non-empty.")

    numeric_keys: list[str] = []
    seen: set[str] = set()
    for row in per_case_rows:
        for key, val in row.items():
            if key in seen:
                continue
            if isinstance(val, bool):
                continue
            if isinstance(val, (int, float, np.integer, np.floating)):
                seen.add(key)
                numeric_keys.append(key)

    summary: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        vals = [
            float(row[key])
            for row in per_case_rows
            if key in row
            and not isinstance(row[key], bool)
            and isinstance(row[key], (int, float, np.integer, np.floating))
        ]
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            summary[key] = {
                "mean": float("nan"),
                "median": float("nan"),
                "std": float("nan"),
                "p10": float("nan"),
                "p90": float("nan"),
                "n": 0.0,
            }
            continue
        summary[key] = {
            "mean": float(np.mean(finite)),
            "median": float(np.median(finite)),
            "std": float(np.std(finite, ddof=0)),
            "p10": float(np.percentile(finite, 10.0)),
            "p90": float(np.percentile(finite, 90.0)),
            "n": float(finite.size),
        }
    return summary
