"""Mesh-derived physical quadrature weights, weighted norms, and surface ordering."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def triangle_signed_areas(
    coords: NDArray[np.float64],
    connectivity: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute 2D signed areas for triangulated mesh elements.

    Args:
        coords: Node coordinates of shape ``(N, 2)`` (or ``(N, >=2)`` using ``x, y``).
        connectivity: Triangle vertex indices of shape ``(T, 3)``.

    Returns:
        Signed triangle areas of shape ``(T,)``, positive for counterclockwise winding.
    """
    pts = np.asarray(coords, dtype=np.float64)
    tris = np.asarray(connectivity, dtype=np.int64)

    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"coords must have shape (N, >=2), got {pts.shape}.")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"connectivity must have shape (T, 3), got {tris.shape}.")

    if tris.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    n_nodes = pts.shape[0]
    if int(tris.min()) < 0 or int(tris.max()) >= n_nodes:
        raise ValueError(f"connectivity indices out of bounds for {n_nodes} nodes.")

    p0 = pts[tris[:, 0], :2]
    p1 = pts[tris[:, 1], :2]
    p2 = pts[tris[:, 2], :2]

    signed_areas = 0.5 * (
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    )
    return np.asarray(signed_areas, dtype=np.float64)


def nodal_area_weights(
    coords: NDArray[np.float64],
    connectivity: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Compute lumped nodal area weights by distributing ``|area| / 3`` to each vertex.

    Args:
        coords: Node coordinates of shape ``(N, 2)`` (or ``(N, >=2)``).
        connectivity: Triangle vertex indices of shape ``(T, 3)``.

    Returns:
        Nonnegative nodal area weights of shape ``(N,)`` summing to total triangulated area.
    """
    pts = np.asarray(coords, dtype=np.float64)
    tris = np.asarray(connectivity, dtype=np.int64)
    abs_areas = np.abs(triangle_signed_areas(pts, tris))

    weights = np.zeros(pts.shape[0], dtype=np.float64)
    if abs_areas.size > 0:
        contrib = abs_areas / 3.0
        np.add.at(weights, tris[:, 0], contrib)
        np.add.at(weights, tris[:, 1], contrib)
        np.add.at(weights, tris[:, 2], contrib)
    return weights


def sdf_compensated_area_weights(
    coords: NDArray[np.float64],
    connectivity: NDArray[np.int64],
    sdf: NDArray[np.float64],
    beta: float = 1.0,
    delta: float = 1e-4,
) -> NDArray[np.float64]:
    """Compute SDF-compensated nodal area weights ``a_i * (max(sdf_i, 0) + delta)^(-beta)``.

    Args:
        coords: Node coordinates of shape ``(N, 2)`` (or ``(N, >=2)``).
        connectivity: Triangle vertex indices of shape ``(T, 3)``.
        sdf: Signed distance values of shape ``(N,)`` or ``(N, 1)``.
        beta: Nonnegative distance compensation exponent; ``0.0`` recovers raw nodal area.
        delta: Strictly positive regularization floor added to ``max(sdf, 0)``.

    Returns:
        Nonnegative compensated nodal area weights of shape ``(N,)`` in ``float64``.
    """
    if not np.isfinite(delta) or delta <= 0.0:
        raise ValueError(f"delta must be finite and strictly positive, got {delta}.")
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and nonnegative, got {beta}.")

    raw_area = nodal_area_weights(coords, connectivity)
    if beta == 0.0:
        return raw_area

    sdf_arr = np.asarray(sdf, dtype=np.float64)
    sdf_1d = sdf_arr.reshape(-1)
    if sdf_1d.shape != (raw_area.shape[0],):
        raise ValueError(
            f"sdf must have {raw_area.shape[0]} elements matching coords, got shape {sdf_arr.shape}."
        )
    if not np.all(np.isfinite(sdf_1d)):
        raise ValueError("sdf must be finite.")

    return np.asarray(
        raw_area * np.power(np.maximum(sdf_1d, 0.0) + float(delta), -float(beta)),
        dtype=np.float64,
    )


def _validate_weighted_inputs(
    pred: NDArray[np.float64],
    ref: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    pred_arr = np.asarray(pred, dtype=np.float64)
    ref_arr = np.asarray(ref, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)

    if pred_arr.shape != ref_arr.shape:
        raise ValueError(
            f"pred and ref must have matching shapes, got {pred_arr.shape} and {ref_arr.shape}."
        )
    if pred_arr.ndim not in (1, 2):
        raise ValueError(f"pred and ref must be 1D or 2D, got {pred_arr.ndim}D.")
    if w_arr.ndim != 1 or w_arr.shape[0] != pred_arr.shape[0]:
        raise ValueError(
            f"weights must have shape ({pred_arr.shape[0]},), got {w_arr.shape}."
        )
    if not np.all(np.isfinite(w_arr)):
        raise ValueError("weights must be finite.")
    if np.any(w_arr < 0.0):
        raise ValueError("weights must be nonnegative.")

    total_weight = float(np.sum(w_arr))
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError("weights must have a strictly positive sum.")

    return pred_arr, ref_arr, w_arr, total_weight


def weighted_rmse(
    pred: NDArray[np.float64],
    ref: NDArray[np.float64],
    weights: NDArray[np.float64],
) -> float:
    """Compute area-weighted RMSE ``sqrt(sum_i w_i * ||pred_i - ref_i||^2 / sum_i w_i)``.

    Supports scalar fields of shape ``(N,)`` and vector/multi-channel fields of shape ``(N, C)``.
    """
    pred_arr, ref_arr, w_arr, total_weight = _validate_weighted_inputs(
        pred, ref, weights
    )
    diff = pred_arr - ref_arr
    sq_err = diff * diff if diff.ndim == 1 else np.sum(diff * diff, axis=1)
    mse = float(np.sum(w_arr * sq_err)) / total_weight
    return float(np.sqrt(max(mse, 0.0)))


def weighted_rel_l2(
    pred: NDArray[np.float64],
    ref: NDArray[np.float64],
    weights: NDArray[np.float64],
    eps: float = 1e-12,
) -> float:
    """Compute area-weighted relative L2 error with a stable RMS-scale denominator.

    Uses normalized weights ``w_tilde_i = w_i / sum_j w_j`` and evaluates::

        sqrt(sum_i w_tilde_i * ||pred_i - ref_i||^2)
        / max(sqrt(sum_i w_tilde_i * ||ref_i||^2), eps)

    The normalization by ``sum_j w_j`` cancels when the reference RMS exceeds ``eps``,
    while keeping the stability floor ``eps`` invariant to overall weight scaling.
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and strictly positive, got {eps}.")

    pred_arr, ref_arr, w_arr, total_weight = _validate_weighted_inputs(
        pred, ref, weights
    )
    w_norm = w_arr / total_weight

    diff = pred_arr - ref_arr
    err_sq = diff * diff if diff.ndim == 1 else np.sum(diff * diff, axis=1)
    ref_sq = (
        ref_arr * ref_arr if ref_arr.ndim == 1 else np.sum(ref_arr * ref_arr, axis=1)
    )

    num = float(np.sqrt(max(float(np.sum(w_norm * err_sq)), 0.0)))
    den = float(np.sqrt(max(float(np.sum(w_norm * ref_sq)), 0.0)))
    return num / max(den, eps)


def surface_arc_length_order(
    coords_surf: NDArray[np.float64],
    line_connectivity: NDArray[np.int64],
    *,
    close_loop: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Order closed surface polyline vertices by normalized arc length from trailing edge.

    Traces the closed boundary loop starting at the trailing-edge vertex (maximum ``x``,
    breaking ties by maximum ``y``) and oriented counterclockwise (positive signed polygon
    area, traversing the upper surface first and returning along the lower surface).

    Arc length is normalized by the full closed perimeter so corresponding physical
    locations align consistently across different mesh resolutions.

    Args:
        coords_surf: Surface vertex coordinates of shape ``(A, 2)`` (or ``(A, >=2)``).
        line_connectivity: Closed boundary segment indices of shape ``(S, 2)``.
        close_loop: If ``True``, append the starting vertex at ``s = 1.0`` so arrays have
            length ``A_loop + 1``. If ``False`` (default), return each loop vertex once
            with ``s[0] = 0.0`` and ``s[-1] < 1.0``.

    Returns:
        Tuple ``(ordered_indices, s)`` where ``ordered_indices`` has dtype ``int64`` and
        ``s`` has dtype ``float64`` in ``[0, 1]``.
    """
    pts = np.asarray(coords_surf, dtype=np.float64)
    segs = np.asarray(line_connectivity, dtype=np.int64)

    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"coords_surf must have shape (A, >=2), got {pts.shape}.")
    if segs.ndim != 2 or segs.shape[1] != 2:
        raise ValueError(f"line_connectivity must have shape (S, 2), got {segs.shape}.")
    if segs.shape[0] < 3:
        raise ValueError(
            f"Closed surface polyline requires at least 3 segments, got {segs.shape[0]}."
        )

    n_nodes = pts.shape[0]
    if int(segs.min()) < 0 or int(segs.max()) >= n_nodes:
        raise ValueError(
            f"line_connectivity indices out of bounds for {n_nodes} surface nodes."
        )

    adj: dict[int, list[int]] = {}
    seen_edges: set[tuple[int, int]] = set()
    for row in segs:
        u = int(row[0])
        v = int(row[1])
        if u == v:
            raise ValueError(f"Degenerate zero-length self-loop segment at vertex {u}.")
        edge = (u, v) if u < v else (v, u)
        if edge in seen_edges:
            raise ValueError(f"Duplicate segment {edge} in line_connectivity.")
        seen_edges.add(edge)
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    non_manifold = [node for node, nbrs in adj.items() if len(nbrs) != 2]
    if non_manifold:
        raise ValueError(
            "line_connectivity must form a closed 2-regular loop; "
            f"vertices with degree != 2: {non_manifold[:5]}."
        )

    # Start at trailing edge: maximum x, breaking ties by maximum y then smallest index.
    start = min(adj, key=lambda idx: (-float(pts[idx, 0]), -float(pts[idx, 1]), idx))

    ordered_list: list[int] = [start]
    prev = start
    curr = adj[start][0]
    while curr != start:
        ordered_list.append(curr)
        n0, n1 = adj[curr]
        nxt = n1 if n0 == prev else n0
        prev, curr = curr, nxt
        if len(ordered_list) > len(adj):
            raise ValueError("line_connectivity traversal failed to close cleanly.")

    if len(ordered_list) != len(adj):
        raise ValueError(
            "line_connectivity contains disconnected components: "
            f"traced {len(ordered_list)} of {len(adj)} vertices."
        )

    ordered = np.asarray(ordered_list, dtype=np.int64)

    # Enforce counterclockwise winding (upper surface first from trailing edge at max x).
    xy = pts[ordered, :2]
    xy_next = np.roll(xy, -1, axis=0)
    signed_area = 0.5 * float(
        np.sum(xy[:, 0] * xy_next[:, 1] - xy_next[:, 0] * xy[:, 1])
    )
    if signed_area < 0.0 or (
        signed_area == 0.0 and float(pts[ordered[1], 1]) < float(pts[ordered[-1], 1])
    ):
        ordered = np.concatenate((ordered[:1], ordered[1:][::-1]))
        xy = pts[ordered, :2]
        xy_next = np.roll(xy, -1, axis=0)

    seg_lengths = np.linalg.norm(xy_next - xy, axis=1)
    total_length = float(np.sum(seg_lengths))
    if not np.isfinite(total_length) or total_length <= 0.0:
        raise ValueError("Surface polyline has non-positive total arc length.")

    cum_lengths = np.empty(ordered.shape[0] + 1, dtype=np.float64)
    cum_lengths[0] = 0.0
    np.cumsum(seg_lengths, out=cum_lengths[1:])

    s_closed = cum_lengths / total_length
    s_closed[-1] = 1.0

    if close_loop:
        ordered_closed = np.concatenate((ordered, ordered[:1]))
        return ordered_closed, s_closed
    return ordered, s_closed[:-1]
