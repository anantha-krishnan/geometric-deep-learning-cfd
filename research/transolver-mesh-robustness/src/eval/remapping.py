"""Common-domain volume and surface arc-length remapping for cross-mesh evaluation."""

from __future__ import annotations

import numpy as np
from data.hdf5_io import AirfoilSample
from matplotlib.tri import LinearTriInterpolator, Triangulation
from numpy.typing import NDArray
from physics.quadrature import (
    surface_arc_length_order,
    triangle_signed_areas,
    weighted_rel_l2,
    weighted_rmse,
)
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator


def ensure_ccw_connectivity(
    coords: NDArray[np.float64],
    connectivity: NDArray[np.int64],
) -> NDArray[np.int64]:
    """Return triangle connectivity with counterclockwise (positive-area) winding.

    Flips vertex order ``(v0, v1, v2) -> (v0, v2, v1)`` for every triangle whose
    signed area is negative so ``matplotlib.tri.Triangulation`` and
    ``LinearTriInterpolator`` operate on consistently oriented CCW elements.
    """
    pts = np.asarray(coords, dtype=np.float64)
    tris = np.asarray(connectivity, dtype=np.int64).copy()
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"connectivity must have shape (T, 3), got {tris.shape}.")
    if tris.shape[0] == 0:
        raise ValueError("connectivity must contain at least one triangle.")

    signed_areas = triangle_signed_areas(pts, tris)
    cw_mask = signed_areas < 0.0
    if np.any(cw_mask):
        tris[cw_mask] = tris[cw_mask][:, [0, 2, 1]]
    return tris


def make_common_volume_grid(
    x_bounds: tuple[float, float] = (-1.9, 3.9),
    y_bounds: tuple[float, float] = (-1.4, 1.4),
    nx: int = 240,
    ny: int = 120,
) -> tuple[NDArray[np.float64], float]:
    """Construct the fixed common-domain rectilinear query grid and cell area.

    Default bounds ``[-1.9, 3.9] x [-1.4, 1.4]`` lie strictly inside the Stage 1
    verified crinkled common bounding box ``[-2.158, 4.226] x [-1.616, 1.614]``.

    Returns:
        Tuple ``(grid_xy, cell_area)`` where ``grid_xy`` has shape ``(nx * ny, 2)``
        in ``float64`` and ``cell_area`` is ``dx * dy`` as a ``float``.
    """
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    if x_max <= x_min:
        raise ValueError(f"x_bounds must satisfy x_max > x_min, got {x_bounds}.")
    if y_max <= y_min:
        raise ValueError(f"y_bounds must satisfy y_max > y_min, got {y_bounds}.")
    if nx < 2 or ny < 2:
        raise ValueError(f"nx and ny must be >= 2, got nx={nx}, ny={ny}.")

    xs = np.linspace(x_min, x_max, nx, dtype=np.float64)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    grid_xy = np.column_stack((gx.ravel(), gy.ravel()))
    dx = (x_max - x_min) / float(nx - 1)
    dy = (y_max - y_min) / float(ny - 1)
    return grid_xy, float(dx * dy)


def interpolate_volume_to_grid(
    coords: NDArray[np.float64],
    connectivity: NDArray[np.int64],
    values: NDArray[np.float64],
    grid_xy: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Interpolate nodal volume fields onto ``grid_xy`` using native triangulation.

    Uses ``matplotlib.tri.Triangulation`` with enforced CCW triangle orientation
    and ``LinearTriInterpolator`` so points outside the clipped outer boundary or
    inside the airfoil hole are masked out rather than convex-hull interpolated.

    Args:
        coords: Mesh node coordinates of shape ``(N, 2)`` (or ``(N, >=2)``).
        connectivity: Triangle vertex indices of shape ``(T, 3)``.
        values: Nodal field values of shape ``(N,)`` or ``(N, C)``.
        grid_xy: Query coordinates of shape ``(M, 2)``.

    Returns:
        Tuple ``(interp_values, valid_mask)`` where ``interp_values`` has shape
        ``(M, C)`` (with ``np.nan`` at invalid points) and ``valid_mask`` has shape
        ``(M,)`` and dtype ``bool`` (``True`` where all channels are finite inside
        the native fluid triangulation).
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"coords must have shape (N, >=2), got {pts.shape}.")

    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    if vals.ndim != 2 or vals.shape[0] != pts.shape[0]:
        raise ValueError(
            f"values must have shape ({pts.shape[0]},) or ({pts.shape[0]}, C), "
            f"got {vals.shape}."
        )
    if vals.shape[1] == 0:
        raise ValueError("values must have at least one channel.")

    query = np.asarray(grid_xy, dtype=np.float64)
    if query.ndim != 2 or query.shape[1] != 2:
        raise ValueError(f"grid_xy must have shape (M, 2), got {query.shape}.")

    n_query = query.shape[0]
    n_channels = vals.shape[1]
    if n_query == 0:
        return (
            np.empty((0, n_channels), dtype=np.float64),
            np.empty((0,), dtype=np.bool_),
        )

    conn_ccw = ensure_ccw_connectivity(pts, connectivity)
    tri = Triangulation(pts[:, 0], pts[:, 1], conn_ccw)
    trifinder = tri.get_trifinder()

    qx = query[:, 0]
    qy = query[:, 1]
    out = np.empty((n_query, n_channels), dtype=np.float64)
    valid = np.ones(n_query, dtype=np.bool_)

    for ch in range(n_channels):
        interpolator = LinearTriInterpolator(tri, vals[:, ch], trifinder=trifinder)
        masked = interpolator(qx, qy)
        mask = np.asarray(np.ma.getmaskarray(masked), dtype=np.bool_)
        filled = np.asarray(np.ma.filled(masked, np.nan), dtype=np.float64)
        out[:, ch] = filled
        valid &= (~mask) & np.isfinite(filled)

    out[~valid] = np.nan
    return out, valid


def interpolate_surface_to_arc_grid(
    coords_surf: NDArray[np.float64],
    line_connectivity: NDArray[np.int64],
    values_surf: NDArray[np.float64],
    n_grid: int = 512,
) -> NDArray[np.float64]:
    """Interpolate closed surface fields onto a uniform normalized arc-length grid.

    Orders the closed surface polyline via ``surface_arc_length_order(..., close_loop=True)``
    starting at the trailing edge (CCW) and performs periodic linear interpolation onto
    ``s = np.linspace(0.0, 1.0, n_grid, endpoint=False)``.

    Args:
        coords_surf: Surface vertex coordinates of shape ``(A, 2)`` (or ``(A, >=2)``).
        line_connectivity: Closed boundary segment indices of shape ``(S, 2)``.
        values_surf: Surface field values of shape ``(A,)`` or ``(A, C)``.
        n_grid: Number of uniform arc-length query points on ``[0, 1)``.

    Returns:
        Interpolated surface values of shape ``(n_grid, C)`` in ``float64``.
    """
    if n_grid < 1:
        raise ValueError(f"n_grid must be >= 1, got {n_grid}.")

    pts = np.asarray(coords_surf, dtype=np.float64)
    vals = np.asarray(values_surf, dtype=np.float64)
    if vals.ndim == 1:
        vals = vals[:, None]
    if vals.ndim != 2 or vals.shape[0] != pts.shape[0]:
        raise ValueError(
            f"values_surf must have shape ({pts.shape[0]},) or ({pts.shape[0]}, C), "
            f"got {vals.shape}."
        )
    if vals.shape[1] == 0:
        raise ValueError("values_surf must have at least one channel.")

    ordered_closed, s_closed = surface_arc_length_order(
        pts, line_connectivity, close_loop=True
    )
    vals_closed = vals[ordered_closed]
    s_grid = np.linspace(0.0, 1.0, n_grid, endpoint=False, dtype=np.float64)

    out = np.empty((n_grid, vals.shape[1]), dtype=np.float64)
    for ch in range(vals.shape[1]):
        out[:, ch] = np.interp(s_grid, s_closed, vals_closed[:, ch])
    return out


def _interpolate_grid_back_to_coords(
    grid_xy: NDArray[np.float64],
    grid_vals: NDArray[np.float64],
    grid_valid: NDArray[np.bool_],
    target_xy: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Interpolate from ``grid_xy`` back onto ``target_xy`` for roundtrip verification."""
    n_targets = target_xy.shape[0]
    n_channels = grid_vals.shape[1]

    ux = np.unique(grid_xy[:, 0])
    uy = np.unique(grid_xy[:, 1])
    if ux.size >= 2 and uy.size >= 2 and ux.size * uy.size == grid_xy.shape[0]:
        gx, gy = np.meshgrid(ux, uy, indexing="xy")
        expected = np.column_stack((gx.ravel(), gy.ravel()))
        if np.allclose(grid_xy, expected, atol=1e-12, rtol=0.0):
            grid_3d = grid_vals.reshape(uy.size, ux.size, n_channels)
            interpolator = RegularGridInterpolator(
                (uy, ux),
                grid_3d,
                method="linear",
                bounds_error=False,
                fill_value=np.nan,
            )
            back = np.asarray(
                interpolator(target_xy[:, [1, 0]]),
                dtype=np.float64,
            )
            valid_back = np.all(np.isfinite(back), axis=1)
            return back, valid_back

    if not np.any(grid_valid):
        return (
            np.full((n_targets, n_channels), np.nan, dtype=np.float64),
            np.zeros(n_targets, dtype=np.bool_),
        )

    nd_interp = LinearNDInterpolator(
        grid_xy[grid_valid], grid_vals[grid_valid], fill_value=np.nan
    )
    back = np.asarray(nd_interp(target_xy), dtype=np.float64)
    if back.ndim == 1:
        back = back[:, None]
    valid_back = np.all(np.isfinite(back), axis=1)
    return back, valid_back


def measure_remapping_roundtrip_error(
    sample: AirfoilSample,
    grid_xy: NDArray[np.float64],
    n_surf_grid: int = 512,
) -> dict[str, float]:
    """Verify volume and surface identity interpolation plus mesh->grid->mesh roundtrip.

    Args:
        sample: Loaded ``AirfoilSample`` with volume and surface fields/topology.
        grid_xy: Common volume query grid of shape ``(M, 2)``.
        n_surf_grid: Number of uniform surface arc-length points (default ``512``).

    Returns:
        Dictionary of scalar sanity diagnostics covering identity error and
        mesh -> grid -> mesh roundtrip RMSE / relative L2 on volume and surface.
    """
    coords = np.asarray(sample.coords, dtype=np.float64)
    conn = np.asarray(sample.connectivity, dtype=np.int64)
    vol_vals = np.concatenate((sample.u, sample.p), axis=1, dtype=np.float64)

    # 1. Volume identity: interpolate sample onto its own coordinates.
    id_vol, id_valid = interpolate_volume_to_grid(coords, conn, vol_vals, coords)
    id_valid_frac = float(np.mean(id_valid))
    if np.any(id_valid):
        w_id = np.ones(int(np.count_nonzero(id_valid)), dtype=np.float64)
        id_vol_max_abs = float(np.max(np.abs(id_vol[id_valid] - vol_vals[id_valid])))
        id_vol_rmse = weighted_rmse(id_vol[id_valid], vol_vals[id_valid], w_id)
        id_vol_rel_l2 = weighted_rel_l2(id_vol[id_valid], vol_vals[id_valid], w_id)
    else:
        id_vol_max_abs = float("nan")
        id_vol_rmse = float("nan")
        id_vol_rel_l2 = float("nan")

    # 2. Volume mesh -> grid -> mesh roundtrip.
    grid_vals, grid_valid = interpolate_volume_to_grid(coords, conn, vol_vals, grid_xy)
    grid_valid_frac = float(np.mean(grid_valid)) if grid_valid.size else 0.0
    back_vol, back_valid = _interpolate_grid_back_to_coords(
        np.asarray(grid_xy, dtype=np.float64), grid_vals, grid_valid, coords
    )
    rt_vol_valid_frac = float(np.mean(back_valid))
    if np.any(back_valid):
        w_rt = np.ones(int(np.count_nonzero(back_valid)), dtype=np.float64)
        rt_vol_rmse = weighted_rmse(back_vol[back_valid], vol_vals[back_valid], w_rt)
        rt_vol_rel_l2 = weighted_rel_l2(
            back_vol[back_valid], vol_vals[back_valid], w_rt
        )
    else:
        rt_vol_rmse = float("nan")
        rt_vol_rel_l2 = float("nan")

    # 3. Surface identity & mesh -> arc_grid -> mesh roundtrip.
    a2i = np.asarray(sample.aero_to_internal, dtype=np.int64)
    surf_coords = coords[a2i]
    surf_conn = np.asarray(sample.aero_line_connectivity, dtype=np.int64)
    surf_vals = np.concatenate(
        (sample.p[a2i], sample.wss[a2i]), axis=1, dtype=np.float64
    )

    ordered, s_nodes = surface_arc_length_order(
        surf_coords, surf_conn, close_loop=False
    )
    ordered_closed, s_closed = surface_arc_length_order(
        surf_coords, surf_conn, close_loop=True
    )
    surf_ordered_vals = surf_vals[ordered]
    surf_closed_vals = surf_vals[ordered_closed]

    id_surf = np.column_stack(
        [
            np.interp(s_nodes, s_closed, surf_closed_vals[:, ch])
            for ch in range(surf_vals.shape[1])
        ]
    )
    id_surf_max_abs = float(np.max(np.abs(id_surf - surf_ordered_vals)))

    arc_vals = interpolate_surface_to_arc_grid(
        surf_coords, surf_conn, surf_vals, n_grid=n_surf_grid
    )
    s_grid_closed = np.linspace(0.0, 1.0, n_surf_grid + 1, dtype=np.float64)
    arc_vals_closed = np.vstack((arc_vals, arc_vals[:1]))
    back_surf = np.column_stack(
        [
            np.interp(s_nodes, s_grid_closed, arc_vals_closed[:, ch])
            for ch in range(surf_vals.shape[1])
        ]
    )
    w_surf = np.ones(len(ordered), dtype=np.float64)
    rt_surf_rmse = weighted_rmse(back_surf, surf_ordered_vals, w_surf)
    rt_surf_rel_l2 = weighted_rel_l2(back_surf, surf_ordered_vals, w_surf)

    return {
        "identity_volume_valid_fraction": id_valid_frac,
        "identity_volume_max_abs_err": id_vol_max_abs,
        "identity_volume_rmse": id_vol_rmse,
        "identity_volume_rel_l2": id_vol_rel_l2,
        "identity_surface_max_abs_err": id_surf_max_abs,
        "grid_valid_fraction": grid_valid_frac,
        "roundtrip_volume_valid_fraction": rt_vol_valid_frac,
        "roundtrip_volume_rmse": rt_vol_rmse,
        "roundtrip_volume_rel_l2": rt_vol_rel_l2,
        "roundtrip_surface_rmse": rt_surf_rmse,
        "roundtrip_surface_rel_l2": rt_surf_rel_l2,
    }
