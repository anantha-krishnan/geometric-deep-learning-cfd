"""SE(2) setup-relative geometric features and wind-frame target normalization."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
import torch
from data.hdf5_io import AirfoilSample
from numpy.typing import NDArray
from torch import Tensor

SE2_FEATURE_DIM: int = 17
SE2_FEATURE_NAMES: tuple[str, ...] = (
    "s_par_le",
    "s_perp_le",
    "log_r_le",
    "log_r_te",
    "log_sdf",
    "dir_le_par",
    "dir_le_perp",
    "dir_te_par",
    "dir_te_perp",
    "dir_surf_par",
    "dir_surf_perp",
    "normal_par",
    "normal_perp",
    "chord_par",
    "chord_perp",
    "u_mag",
    "on_surface",
)
SE2_CONTINUOUS_CHANNEL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 15)

_CONTINUOUS_IDX = np.asarray(SE2_CONTINUOUS_CHANNEL_INDICES, dtype=np.int64)
_STD_FLOOR: float = 1e-12
_DIR_EPS: float = 1e-6
_CLOSEST_SURF_CHUNK_SIZE: int = 128


def _mean_std(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    std = (
        values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros(values.shape[1])
    )
    return values.mean(axis=0), np.maximum(std, _STD_FLOOR)


def detect_airfoil_le_te(
    coords_surf: NDArray[np.float64],
    line_connectivity: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Detect airfoil leading and trailing edges with exact SE(2) invariance.

    For each vertex on the closed 2-regular surface polyline, computes the cosine
    ``dot(e1, e2)`` of the two incident unit edge vectors pointing away from the
    vertex. Smooth curve points have ``cos_angle ~ -1``, whereas the sharp
    trailing edge maximizes ``cos_angle`` (``~ +0.9`` to ``+1.0``). The leading
    edge is then the surface vertex maximizing Euclidean distance from ``x_te``.

    Args:
        coords_surf: Surface vertex coordinates of shape ``(A, 2)`` (or ``(A, >=2)``).
        line_connectivity: Closed surface segment indices of shape ``(S, 2)``.

    Returns:
        Tuple ``(x_le, x_te)`` of ``float64`` arrays each of shape ``(2,)``.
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

    xy = pts[:, :2]
    n_nodes = xy.shape[0]
    if int(segs.min()) < 0 or int(segs.max()) >= n_nodes:
        raise ValueError(
            f"line_connectivity indices out of bounds for {n_nodes} surface nodes."
        )
    if not np.all(np.isfinite(xy)):
        raise ValueError("coords_surf must be finite.")

    adj: dict[int, list[int]] = {}
    seen_edges: set[tuple[int, int]] = set()
    for row in segs:
        u = int(row[0])
        v = int(row[1])
        if u == v:
            raise ValueError(f"Degenerate self-loop segment at surface vertex {u}.")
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

    loop_nodes = np.asarray(sorted(adj.keys()), dtype=np.int64)
    nbr0 = np.asarray([adj[int(v)][0] for v in loop_nodes], dtype=np.int64)
    nbr1 = np.asarray([adj[int(v)][1] for v in loop_nodes], dtype=np.int64)

    p_v = xy[loop_nodes]
    vec0 = xy[nbr0] - p_v
    vec1 = xy[nbr1] - p_v
    len0 = np.linalg.norm(vec0, axis=1)
    len1 = np.linalg.norm(vec1, axis=1)
    if np.any(len0 <= 0.0) or np.any(len1 <= 0.0):
        raise ValueError("Surface polyline contains zero-length segments.")

    e0 = vec0 / len0[:, None]
    e1 = vec1 / len1[:, None]
    cos_angles = np.sum(e0 * e1, axis=1)

    te_pos = int(np.argmax(cos_angles))
    x_te = np.asarray(p_v[te_pos], dtype=np.float64).copy()

    dists_sq = np.sum((p_v - x_te[None, :]) ** 2, axis=1)
    le_pos = int(np.argmax(dists_sq))
    x_le = np.asarray(p_v[le_pos], dtype=np.float64).copy()

    return x_le, x_te


def wind_basis_from_u_in(
    u_in: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float]:
    """Build the orthonormal lab-to-wind rotation matrix and freestream speed.

    Args:
        u_in: Freestream velocity of shape ``(N, 2)`` (constant per mesh) or ``(2,)``.

    Returns:
        Tuple ``(rot_lab_to_wind, u_mag)`` where ``rot_lab_to_wind`` has shape
        ``(2, 2)`` with columns ``[e_par, e_perp]`` so ``v_wind = v_lab @ Q``
        and ``v_lab = v_wind @ Q.T``.
    """
    arr = np.asarray(u_in, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape != (2,):
            raise ValueError(f"1D u_in must have shape (2,), got {arr.shape}.")
        u_vec = arr
    elif arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] != 2:
            raise ValueError(f"2D u_in must have shape (N>=1, 2), got {arr.shape}.")
        u_vec = np.mean(arr, axis=0, dtype=np.float64)
    else:
        raise ValueError(f"u_in must be 1D or 2D, got shape {arr.shape}.")

    if not np.all(np.isfinite(u_vec)):
        raise ValueError("u_in must be finite.")

    u_mag = float(np.linalg.norm(u_vec))
    if not np.isfinite(u_mag) or u_mag <= 0.0:
        raise ValueError(f"u_in magnitude must be strictly positive, got {u_mag}.")

    e_par = u_vec / u_mag
    e_perp = np.array([-e_par[1], e_par[0]], dtype=np.float64)
    rot_lab_to_wind = np.stack((e_par, e_perp), axis=1)
    return rot_lab_to_wind, u_mag


def closest_surface_displacement(
    coords: NDArray[np.float64],
    coords_surf: NDArray[np.float64],
    line_connectivity: NDArray[np.int64],
    on_surface: NDArray[np.float64],
    chunk_size: int = _CLOSEST_SURF_CHUNK_SIZE,
) -> NDArray[np.float64]:
    """Compute exact displacement ``x_i - x_surf*(x_i)`` from the surface polyline.

    Uses chunked vectorized point-to-segment projection so memory remains bounded
    even on fine meshes, and explicitly zeros out surface nodes (``on_surface > 0.5``).

    Args:
        coords: Mesh node coordinates of shape ``(N, 2)`` (or ``(N, >=2)``).
        coords_surf: Surface vertex coordinates of shape ``(A, 2)`` (or ``(A, >=2)``).
        line_connectivity: Surface segment indices of shape ``(S, 2)``.
        on_surface: Binary wall indicator of shape ``(N,)`` or ``(N, 1)``.
        chunk_size: Number of query nodes processed per vectorized chunk.

    Returns:
        Displacement array ``d_surf`` of shape ``(N, 2)`` in ``float64``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    pts = np.asarray(coords, dtype=np.float64)
    surf = np.asarray(coords_surf, dtype=np.float64)
    segs = np.asarray(line_connectivity, dtype=np.int64)
    wall = np.asarray(on_surface, dtype=np.float64).reshape(-1)

    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"coords must have shape (N, >=2), got {pts.shape}.")
    if surf.ndim != 2 or surf.shape[1] < 2:
        raise ValueError(f"coords_surf must have shape (A, >=2), got {surf.shape}.")
    if segs.ndim != 2 or segs.shape[1] != 2 or segs.shape[0] == 0:
        raise ValueError(
            f"line_connectivity must have shape (S>=1, 2), got {segs.shape}."
        )

    n_nodes = pts.shape[0]
    if wall.shape != (n_nodes,):
        raise ValueError(
            f"on_surface must have {n_nodes} elements matching coords, got {on_surface.shape}."
        )
    if int(segs.min()) < 0 or int(segs.max()) >= surf.shape[0]:
        raise ValueError(
            f"line_connectivity indices out of bounds for {surf.shape[0]} surface nodes."
        )

    xy = pts[:, :2]
    surf_xy = surf[:, :2]
    a = surf_xy[segs[:, 0]]
    b = surf_xy[segs[:, 1]]
    ab = b - a
    ab_len_sq = np.sum(ab * ab, axis=1)
    # Guard degenerate zero-length segments cleanly.
    inv_ab_len_sq = np.where(
        ab_len_sq > 0.0, 1.0 / np.where(ab_len_sq > 0.0, ab_len_sq, 1.0), 0.0
    )

    a_x = a[:, 0][None, :]
    a_y = a[:, 1][None, :]
    ab_x = ab[:, 0][None, :]
    ab_y = ab[:, 1][None, :]
    inv_len_sq = inv_ab_len_sq[None, :]

    d_surf = np.zeros((n_nodes, 2), dtype=np.float64)
    off_wall_idx = np.flatnonzero(wall <= 0.5)
    if off_wall_idx.size == 0:
        return d_surf

    n_segs = segs.shape[0]
    buf_rows = min(chunk_size, int(off_wall_idx.size))
    ap_x = np.empty((buf_rows, n_segs), dtype=np.float64)
    ap_y = np.empty((buf_rows, n_segs), dtype=np.float64)
    t_buf = np.empty((buf_rows, n_segs), dtype=np.float64)
    tmp = np.empty((buf_rows, n_segs), dtype=np.float64)

    for start in range(0, off_wall_idx.size, chunk_size):
        idx = off_wall_idx[start : start + chunk_size]
        m = idx.size
        ax = ap_x[:m]
        ay = ap_y[:m]
        tb = t_buf[:m]
        tm = tmp[:m]

        np.subtract(xy[idx, 0:1], a_x, out=ax)
        np.subtract(xy[idx, 1:2], a_y, out=ay)
        np.multiply(ax, ab_x, out=tb)
        np.multiply(ay, ab_y, out=tm)
        tb += tm
        tb *= inv_len_sq
        np.clip(tb, 0.0, 1.0, out=tb)

        np.multiply(tb, ab_x, out=tm)
        ax -= tm  # dx
        np.multiply(tb, ab_y, out=tm)
        ay -= tm  # dy

        np.multiply(ax, ax, out=tb)
        np.multiply(ay, ay, out=tm)
        tb += tm  # dist_sq

        best = np.argmin(tb, axis=1)
        rows = np.arange(m)
        d_surf[idx, 0] = ax[rows, best]
        d_surf[idx, 1] = ay[rows, best]

    d_surf[wall > 0.5] = 0.0
    return d_surf


def build_se2_features(
    sample: AirfoilSample,
    r_anchor_delta: float = 0.01,
    sdf_delta: float = 1e-4,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build the 17-channel SE(2)-invariant setup-relative feature matrix.

    Args:
        sample: Loaded ``AirfoilSample`` with nodal fields and surface topology.
        r_anchor_delta: Positive length scale for ``log1p(r_anchor / r_anchor_delta)``.
        sdf_delta: Positive length scale for ``log1p(max(sdf, 0) / sdf_delta)``.

    Returns:
        Tuple ``(se2_features, rot_lab_to_wind)`` with shapes ``(N, 17)`` and
        ``(2, 2)`` in ``float32``.
    """
    if not np.isfinite(r_anchor_delta) or r_anchor_delta <= 0.0:
        raise ValueError(
            f"r_anchor_delta must be finite and positive, got {r_anchor_delta}."
        )
    if not np.isfinite(sdf_delta) or sdf_delta <= 0.0:
        raise ValueError(f"sdf_delta must be finite and positive, got {sdf_delta}.")

    coords = np.asarray(sample.coords, dtype=np.float64)[:, :2]
    n_nodes = coords.shape[0]
    a2i = np.asarray(sample.aero_to_internal, dtype=np.int64)
    coords_surf = coords[a2i]
    line_conn = np.asarray(sample.aero_line_connectivity, dtype=np.int64)
    on_surface = np.asarray(sample.on_surface, dtype=np.float64).reshape(-1)
    sdf = np.asarray(sample.sdf, dtype=np.float64).reshape(-1)
    normals = np.asarray(sample.normals, dtype=np.float64)[:, :2]
    u_in = np.asarray(sample.u_in, dtype=np.float64)[:, :2]

    x_le, x_te = detect_airfoil_le_te(coords_surf, line_conn)
    rot_q, u_mag = wind_basis_from_u_in(u_in)
    d_surf = closest_surface_displacement(coords, coords_surf, line_conn, on_surface)

    rel_le = coords - x_le[None, :]
    rel_te = coords - x_te[None, :]
    r_le = np.linalg.norm(rel_le, axis=1)
    r_te = np.linalg.norm(rel_te, axis=1)
    d_surf_norm = np.linalg.norm(d_surf, axis=1)

    chord_vec = x_te - x_le
    chord_len = float(np.linalg.norm(chord_vec))
    if not np.isfinite(chord_len) or chord_len <= 0.0:
        raise ValueError("Detected LE and TE anchors coincide (zero chord length).")
    c_hat_wind = (chord_vec / chord_len) @ rot_q

    dir_surf_wind = (d_surf / (d_surf_norm[:, None] + _DIR_EPS)) @ rot_q
    dir_surf_wind[on_surface > 0.5] = 0.0

    feats = np.empty((n_nodes, SE2_FEATURE_DIM), dtype=np.float64)
    feats[:, 0:2] = rel_le @ rot_q
    feats[:, 2] = np.log1p(r_le / float(r_anchor_delta))
    feats[:, 3] = np.log1p(r_te / float(r_anchor_delta))
    feats[:, 4] = np.log1p(np.maximum(sdf, 0.0) / float(sdf_delta))
    feats[:, 5:7] = (rel_le / (r_le[:, None] + _DIR_EPS)) @ rot_q
    feats[:, 7:9] = (rel_te / (r_te[:, None] + _DIR_EPS)) @ rot_q
    feats[:, 9:11] = dir_surf_wind
    feats[:, 11:13] = normals @ rot_q
    feats[:, 13:15] = c_hat_wind[None, :]
    feats[:, 15] = u_mag
    feats[:, 16] = on_surface

    return feats.astype(np.float32), rot_q.astype(np.float32)


def _validate_target_rotation_shapes(
    targets: Tensor,
    rot_lab_to_wind: Tensor,
) -> Tensor:
    if targets.ndim not in (2, 3) or targets.shape[-1] != 5:
        raise ValueError(
            f"targets must have shape (N, 5) or (B, N, 5), got {tuple(targets.shape)}."
        )
    expected_rot_shape = (2, 2) if targets.ndim == 2 else (targets.shape[0], 2, 2)
    if tuple(rot_lab_to_wind.shape) != expected_rot_shape:
        raise ValueError(
            f"rot_lab_to_wind must have shape {expected_rot_shape} for targets "
            f"{tuple(targets.shape)}, got {tuple(rot_lab_to_wind.shape)}."
        )
    return rot_lab_to_wind.to(dtype=targets.dtype, device=targets.device)


@dataclass(frozen=True)
class SE2FeatureNormalizer:
    """Training-split normalizer for 17-ch SE(2) features and wind-frame targets.

    Standardizes continuous non-unit feature channels ``[0, 1, 2, 3, 4, 15]`` with
    z-score scaling (std floored at ``1e-12``) while leaving unit-direction, wall
    normal, chord-orientation, and binary channels ``[5..14, 16]`` unchanged.
    Target statistics are fit on wind-frame targets ``(u @ Q, p, wss @ Q)``.
    """

    feature_mean: NDArray[np.float64]
    feature_std: NDArray[np.float64]
    wind_target_mean: NDArray[np.float64]
    wind_target_std: NDArray[np.float64]
    r_anchor_delta: float = 0.01
    sdf_delta: float = 1e-4

    def __post_init__(self) -> None:
        if self.feature_mean.shape != (SE2_FEATURE_DIM,):
            raise ValueError(
                f"feature_mean must have shape ({SE2_FEATURE_DIM},), got {self.feature_mean.shape}."
            )
        if self.feature_std.shape != (SE2_FEATURE_DIM,):
            raise ValueError(
                f"feature_std must have shape ({SE2_FEATURE_DIM},), got {self.feature_std.shape}."
            )
        if self.wind_target_mean.shape != (5,):
            raise ValueError(
                f"wind_target_mean must have shape (5,), got {self.wind_target_mean.shape}."
            )
        if self.wind_target_std.shape != (5,):
            raise ValueError(
                f"wind_target_std must have shape (5,), got {self.wind_target_std.shape}."
            )

    @classmethod
    def fit(
        cls,
        samples: Sequence[AirfoilSample],
        r_anchor_delta: float = 0.01,
        sdf_delta: float = 1e-4,
    ) -> SE2FeatureNormalizer:
        """Fit feature and wind-frame target statistics over training samples."""
        if not samples or not any(len(sample.coords) for sample in samples):
            raise ValueError(
                "SE2FeatureNormalizer requires at least one training node."
            )

        cont_chunks: list[NDArray[np.float64]] = []
        target_chunks: list[NDArray[np.float64]] = []

        for sample in samples:
            se2_feats, _ = build_se2_features(
                sample,
                r_anchor_delta=r_anchor_delta,
                sdf_delta=sdf_delta,
            )
            rot_q64, _ = wind_basis_from_u_in(np.asarray(sample.u_in, dtype=np.float64))
            u_wind = np.asarray(sample.u, dtype=np.float64) @ rot_q64
            p_wind = np.asarray(sample.p, dtype=np.float64)
            wss_wind = np.asarray(sample.wss, dtype=np.float64) @ rot_q64

            cont_chunks.append(se2_feats[:, _CONTINUOUS_IDX].astype(np.float64))
            target_chunks.append(
                np.concatenate((u_wind, p_wind, wss_wind), axis=1, dtype=np.float64)
            )

        cont_all = np.concatenate(cont_chunks, axis=0)
        targets_all = np.concatenate(target_chunks, axis=0)

        cont_mean, cont_std = _mean_std(cont_all)
        feature_mean = np.zeros(SE2_FEATURE_DIM, dtype=np.float64)
        feature_std = np.ones(SE2_FEATURE_DIM, dtype=np.float64)
        feature_mean[_CONTINUOUS_IDX] = cont_mean
        feature_std[_CONTINUOUS_IDX] = cont_std

        wind_target_mean, wind_target_std = _mean_std(targets_all)
        return cls(
            feature_mean=feature_mean,
            feature_std=feature_std,
            wind_target_mean=wind_target_mean,
            wind_target_std=wind_target_std,
            r_anchor_delta=float(r_anchor_delta),
            sdf_delta=float(sdf_delta),
        )

    @overload
    def normalize_features(
        self, se2_feats: NDArray[np.floating[Any]]
    ) -> NDArray[np.float32]: ...

    @overload
    def normalize_features(self, se2_feats: Tensor) -> Tensor: ...

    def normalize_features(
        self, se2_feats: NDArray[np.floating[Any]] | Tensor
    ) -> NDArray[np.float32] | Tensor:
        """Standardize continuous channels ``[0, 1, 2, 3, 4, 15]`` only."""
        if isinstance(se2_feats, Tensor):
            if se2_feats.shape[-1] != SE2_FEATURE_DIM:
                raise ValueError(
                    f"Expected last dimension {SE2_FEATURE_DIM}, got {tuple(se2_feats.shape)}."
                )
            out = se2_feats.clone()
            idx = torch.as_tensor(
                SE2_CONTINUOUS_CHANNEL_INDICES,
                dtype=torch.long,
                device=se2_feats.device,
            )
            mean = torch.as_tensor(
                self.feature_mean[_CONTINUOUS_IDX],
                dtype=se2_feats.dtype,
                device=se2_feats.device,
            )
            std = torch.as_tensor(
                self.feature_std[_CONTINUOUS_IDX],
                dtype=se2_feats.dtype,
                device=se2_feats.device,
            )
            out[..., idx] = (se2_feats[..., idx] - mean) / std
            return out

        arr = np.asarray(se2_feats, dtype=np.float64)
        if arr.shape[-1] != SE2_FEATURE_DIM:
            raise ValueError(
                f"Expected last dimension {SE2_FEATURE_DIM}, got {arr.shape}."
            )
        out_np = arr.copy()
        out_np[..., _CONTINUOUS_IDX] = (
            arr[..., _CONTINUOUS_IDX] - self.feature_mean[_CONTINUOUS_IDX]
        ) / self.feature_std[_CONTINUOUS_IDX]
        return out_np.astype(np.float32)

    def lab_targets_to_wind_norm(
        self,
        targets_lab: Tensor,
        rot_lab_to_wind: Tensor,
    ) -> Tensor:
        """Rotate lab targets ``(u, p, wss)`` into wind frame and z-score normalize.

        Supports unbatched ``(N, 5)`` with ``rot (2, 2)`` and batched ``(B, N, 5)``
        with ``rot (B, 2, 2)``. Fully differentiable in PyTorch.
        """
        rot = _validate_target_rotation_shapes(targets_lab, rot_lab_to_wind)
        u_wind = torch.matmul(targets_lab[..., 0:2], rot)
        p_wind = targets_lab[..., 2:3]
        wss_wind = torch.matmul(targets_lab[..., 3:5], rot)
        targets_wind = torch.cat((u_wind, p_wind, wss_wind), dim=-1)

        mean = torch.as_tensor(
            self.wind_target_mean,
            dtype=targets_lab.dtype,
            device=targets_lab.device,
        )
        std = torch.as_tensor(
            self.wind_target_std,
            dtype=targets_lab.dtype,
            device=targets_lab.device,
        )
        return (targets_wind - mean) / std

    def denormalize_and_rotate_targets_to_lab(
        self,
        pred_wind_norm: Tensor,
        rot_lab_to_wind: Tensor,
    ) -> Tensor:
        """Denormalize wind-frame predictions and rotate vectors back to lab frame.

        Supports unbatched ``(N, 5)`` with ``rot (2, 2)`` and batched ``(B, N, 5)``
        with ``rot (B, 2, 2)``. Exact inverse of ``lab_targets_to_wind_norm`` and
        strictly SE(2)-equivariant. Fully differentiable in PyTorch.
        """
        rot = _validate_target_rotation_shapes(pred_wind_norm, rot_lab_to_wind)
        mean = torch.as_tensor(
            self.wind_target_mean,
            dtype=pred_wind_norm.dtype,
            device=pred_wind_norm.device,
        )
        std = torch.as_tensor(
            self.wind_target_std,
            dtype=pred_wind_norm.dtype,
            device=pred_wind_norm.device,
        )
        pred_wind = pred_wind_norm * std + mean

        rot_t = rot.transpose(-1, -2)
        u_lab = torch.matmul(pred_wind[..., 0:2], rot_t)
        p_lab = pred_wind[..., 2:3]
        wss_lab = torch.matmul(pred_wind[..., 3:5], rot_t)
        return torch.cat((u_lab, p_lab, wss_lab), dim=-1)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible training statistics."""
        return {
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "wind_target_mean": self.wind_target_mean.tolist(),
            "wind_target_std": self.wind_target_std.tolist(),
            "r_anchor_delta": float(self.r_anchor_delta),
            "sdf_delta": float(self.sdf_delta),
            "continuous_channel_indices": list(SE2_CONTINUOUS_CHANNEL_INDICES),
            "feature_names": list(SE2_FEATURE_NAMES),
        }

    @classmethod
    def from_dict(cls, stats: Mapping[str, Any]) -> SE2FeatureNormalizer:
        """Restore a normalizer from saved JSON statistics."""
        if "mode" in stats or "schema_version" in stats:
            raise ValueError("A schema-tagged normalizer is not a legacy S1 normalizer")
        return cls(
            feature_mean=np.asarray(stats["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(stats["feature_std"], dtype=np.float64),
            wind_target_mean=np.asarray(stats["wind_target_mean"], dtype=np.float64),
            wind_target_std=np.asarray(stats["wind_target_std"], dtype=np.float64),
            r_anchor_delta=float(stats.get("r_anchor_delta", 0.01)),
            sdf_delta=float(stats.get("sdf_delta", 1e-4)),
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load_json(cls, path: str | Path) -> SE2FeatureNormalizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
