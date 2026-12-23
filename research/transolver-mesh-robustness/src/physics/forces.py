"""Surface force integration and pressure gauge-invariance checks for 2D airfoils."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class ForceBreakdown:
    """Decomposed aerodynamic force coefficients, kinematic forces, and boundary diagnostics."""

    cd_total: float
    cl_total: float
    cd_pressure: float
    cl_pressure: float
    cd_viscous: float
    cl_viscous: float
    fx_pressure: float
    fy_pressure: float
    fx_viscous: float
    fy_viscous: float
    normal_balance_x: float
    normal_balance_y: float
    normal_balance_norm: float
    total_surface_length: float


def integrate_airfoil_forces(
    p_internal: NDArray[np.float64],
    wss_internal: NDArray[np.float64],
    aero_to_internal: NDArray[np.int64],
    aero_line_connectivity: NDArray[np.int64],
    aero_line_length: NDArray[np.float64],
    aero_line_normals: NDArray[np.float64],
    u_inf: float,
    aoa_deg: float,
    c_ref: float = 1.0,
    normal_sign: float = 1.0,
    wss_sign: float = -1.0,
) -> ForceBreakdown:
    """Integrate kinematic pressure and wall shear stress along the closed airfoil surface.

    Follows the OpenFOAM / upstream ``airfoil_utils.py`` kinematic convention where
    ``p_internal`` is ``p / rho`` (``m^2/s^2``) and ``wss_internal`` is ``tau_w / rho``
    (``m^2/s^2``), so density cancels against dynamic pressure ``0.5 * rho * u_inf^2``.

    Args:
        p_internal: Internal-mesh kinematic pressure of shape ``(N,)`` or ``(N, 1)``.
        wss_internal: Internal-mesh kinematic wall shear stress of shape ``(N, 2)``.
        aero_to_internal: Mapping from airfoil surface vertices ``(A,)`` to internal nodes.
        aero_line_connectivity: Airfoil surface segment vertex pairs of shape ``(S, 2)``
            indexed into the airfoil surface array ``[0, A)``.
        aero_line_length: Segment lengths of shape ``(S,)``.
        aero_line_normals: Segment unit normals of shape ``(S, 2)``.
        u_inf: Freestream speed magnitude (must be strictly positive).
        aoa_deg: Angle of attack in degrees.
        c_ref: Reference chord length (default ``1.0``, must be strictly positive).
        normal_sign: Sign convention for pressure force integration (default ``+1.0``).
        wss_sign: Sign convention for viscous force integration (default ``-1.0``).

    Returns:
        ``ForceBreakdown`` containing pressure, viscous, and total ``Cd``/``Cl`` along with
        kinematic force components and closed-boundary normal balance diagnostics.
    """
    p_arr = np.asarray(p_internal, dtype=np.float64)
    if p_arr.ndim == 2 and p_arr.shape[1] == 1:
        p_arr = p_arr[:, 0]
    if p_arr.ndim != 1:
        raise ValueError(
            f"p_internal must have shape (N,) or (N, 1), got {p_arr.shape}."
        )

    wss_arr = np.asarray(wss_internal, dtype=np.float64)
    if wss_arr.ndim != 2 or wss_arr.shape != (p_arr.shape[0], 2):
        raise ValueError(
            f"wss_internal must have shape ({p_arr.shape[0]}, 2), got {wss_arr.shape}."
        )

    a2i = np.asarray(aero_to_internal, dtype=np.int64)
    if a2i.ndim != 1 or a2i.shape[0] == 0:
        raise ValueError(
            f"aero_to_internal must be a non-empty 1D array, got shape {a2i.shape}."
        )
    n_internal = p_arr.shape[0]
    if int(a2i.min()) < 0 or int(a2i.max()) >= n_internal:
        raise ValueError(
            f"aero_to_internal indices out of bounds for {n_internal} internal nodes."
        )

    segs = np.asarray(aero_line_connectivity, dtype=np.int64)
    if segs.ndim != 2 or segs.shape[1] != 2 or segs.shape[0] == 0:
        raise ValueError(
            f"aero_line_connectivity must have shape (S, 2) with S > 0, got {segs.shape}."
        )
    n_aero = a2i.shape[0]
    if int(segs.min()) < 0 or int(segs.max()) >= n_aero:
        raise ValueError(
            f"aero_line_connectivity indices out of bounds for {n_aero} airfoil nodes."
        )

    n_segs = segs.shape[0]
    l_seg = np.asarray(aero_line_length, dtype=np.float64)
    if l_seg.ndim != 1 or l_seg.shape[0] != n_segs:
        raise ValueError(
            f"aero_line_length must have shape ({n_segs},), got {l_seg.shape}."
        )
    if np.any(l_seg < 0.0):
        raise ValueError("aero_line_length must be nonnegative.")

    n_seg = np.asarray(aero_line_normals, dtype=np.float64)
    if n_seg.ndim != 2 or n_seg.shape != (n_segs, 2):
        raise ValueError(
            f"aero_line_normals must have shape ({n_segs}, 2), got {n_seg.shape}."
        )

    if not math.isfinite(u_inf) or u_inf <= 0.0:
        raise ValueError(f"u_inf must be finite and strictly positive, got {u_inf}.")
    if not math.isfinite(c_ref) or c_ref <= 0.0:
        raise ValueError(f"c_ref must be finite and strictly positive, got {c_ref}.")
    if not math.isfinite(aoa_deg):
        raise ValueError(f"aoa_deg must be finite, got {aoa_deg}.")

    p_aero = p_arr[a2i]
    wss_aero = wss_arr[a2i]

    v0 = segs[:, 0]
    v1 = segs[:, 1]
    p_seg = 0.5 * (p_aero[v0] + p_aero[v1])
    wss_seg = 0.5 * (wss_aero[v0] + wss_aero[v1])

    f_p = normal_sign * np.sum(p_seg[:, None] * n_seg * l_seg[:, None], axis=0)
    f_v = wss_sign * np.sum(wss_seg * l_seg[:, None], axis=0)

    aoa_rad = math.radians(aoa_deg)
    cos_a = math.cos(aoa_rad)
    sin_a = math.sin(aoa_rad)
    drag_dir = np.array([cos_a, sin_a], dtype=np.float64)
    lift_dir = np.array([-sin_a, cos_a], dtype=np.float64)

    q_ref = 0.5 * u_inf * u_inf * c_ref

    cd_pressure = float(np.dot(f_p, drag_dir)) / q_ref
    cl_pressure = float(np.dot(f_p, lift_dir)) / q_ref
    cd_viscous = float(np.dot(f_v, drag_dir)) / q_ref
    cl_viscous = float(np.dot(f_v, lift_dir)) / q_ref

    normal_balance = np.sum(n_seg * l_seg[:, None], axis=0)
    normal_balance_x = float(normal_balance[0])
    normal_balance_y = float(normal_balance[1])
    normal_balance_norm = float(np.linalg.norm(normal_balance))
    total_surface_length = float(np.sum(l_seg))

    return ForceBreakdown(
        cd_total=cd_pressure + cd_viscous,
        cl_total=cl_pressure + cl_viscous,
        cd_pressure=cd_pressure,
        cl_pressure=cl_pressure,
        cd_viscous=cd_viscous,
        cl_viscous=cl_viscous,
        fx_pressure=float(f_p[0]),
        fy_pressure=float(f_p[1]),
        fx_viscous=float(f_v[0]),
        fy_viscous=float(f_v[1]),
        normal_balance_x=normal_balance_x,
        normal_balance_y=normal_balance_y,
        normal_balance_norm=normal_balance_norm,
        total_surface_length=total_surface_length,
    )


def check_pressure_gauge_invariance(
    p_internal: NDArray[np.float64],
    wss_internal: NDArray[np.float64],
    aero_to_internal: NDArray[np.int64],
    aero_line_connectivity: NDArray[np.int64],
    aero_line_length: NDArray[np.float64],
    aero_line_normals: NDArray[np.float64],
    u_inf: float,
    aoa_deg: float,
    delta_p: float = 1000.0,
    c_ref: float = 1.0,
    normal_sign: float = 1.0,
    wss_sign: float = -1.0,
) -> tuple[float, float]:
    """Verify invariance of integrated ``Cd`` and ``Cl`` to a constant pressure shift.

    Adds ``delta_p`` uniformly to ``p_internal`` and returns
    ``(|Cd_shifted - Cd_orig|, |Cl_shifted - Cl_orig|)``.
    """
    p_arr = np.asarray(p_internal, dtype=np.float64)
    orig = integrate_airfoil_forces(
        p_internal=p_arr,
        wss_internal=wss_internal,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=aero_line_connectivity,
        aero_line_length=aero_line_length,
        aero_line_normals=aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
        c_ref=c_ref,
        normal_sign=normal_sign,
        wss_sign=wss_sign,
    )
    shifted = integrate_airfoil_forces(
        p_internal=p_arr + delta_p,
        wss_internal=wss_internal,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=aero_line_connectivity,
        aero_line_length=aero_line_length,
        aero_line_normals=aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
        c_ref=c_ref,
        normal_sign=normal_sign,
        wss_sign=wss_sign,
    )
    return (
        abs(shifted.cd_total - orig.cd_total),
        abs(shifted.cl_total - orig.cl_total),
    )
