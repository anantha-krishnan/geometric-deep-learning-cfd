"""Pure-CPU Stage 8A |dCd| X-Ray Part 1: surface feature drift & CFD polyline audit.

Runs strictly on CPU with zero CUDA calls, zero model training, and zero confirmatory
test-split exposure. Audits `val` (n=16) and exploratory `high_aoa` (n=10, plus
`high_aoa_unflagged` n=6) across mesh levels `00`, `07`, `09` for:

1. Exact `x_le`, `x_te`, and chord-direction `c_hat` anchor drift across mesh pairs
   (`00_vs_07`, `07_vs_09`, `00_vs_09`).
2. Surface-only (`on_surface == 1`) raw and normalized cross-mesh RMSE of all 17 S1
   SE(2) input channels on a shared 512-point uniform periodic arc-length grid,
   partitioned into 4 physical surface arcs (`LE`, `mid_upper`, `mid_lower`, `TE`)
   plus `all_surface`.
3. CFD-only polyline-geometry discretization error vs pure field-drift baseline for
   `Cd` (`Cd_p`, `Cd_f`, `Cd_total`) and `Cl` (`Cl_p`, `Cl_f`, `Cl_total`) by
   remapping finer-mesh CFD `(p, wss)` onto coarser-mesh surface vertices along
   normalized arc length `s`.

Output:
    `artifacts/stage8_s1/s1_se2_h3_lvl07_seed43/xray_dcd/surface_feature_audit.json`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from eval.metrics import _extract_freestream_conditions
from eval.remapping import interpolate_surface_to_arc_grid
from physics.forces import ForceBreakdown, integrate_airfoil_forces
from physics.quadrature import surface_arc_length_order
from physics.se2_features import (
    SE2_CONTINUOUS_CHANNEL_INDICES,
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    SE2FeatureNormalizer,
    build_se2_features,
    detect_airfoil_le_te,
)
from train.trainer import git_provenance

F64 = NDArray[np.float64]

MANIFEST_PATH = ROOT / "configs" / "stage3_split_manifest.json"
VAL_DATA_DIR = ROOT / "datasets" / "multi-fidelity-airfoil"
OOD_SUMMARY_PATH = (
    ROOT / "artifacts" / "exploratory_ood_seed43_v1_continuation" / "summary.json"
)
OOD_DATA_DIR = ROOT / "artifacts" / "exploratory_cfd_v1" / "hdf5"
RUN_DIR = ROOT / "artifacts" / "stage8_s1" / "s1_se2_h3_lvl07_seed43"
NORMALIZER_PATH = RUN_DIR / "se2_normalizer.json"
OUTPUT_PATH = RUN_DIR / "xray_dcd" / "surface_feature_audit.json"

LEVELS: tuple[str, ...] = ("00", "07", "09")
PAIRS: tuple[tuple[str, str], ...] = (("00", "07"), ("07", "09"), ("00", "09"))
FORCE_PAIRS: tuple[tuple[str, str], ...] = (("07", "09"), ("00", "07"), ("00", "09"))
ARC_REGIONS: tuple[str, ...] = ("LE", "mid_upper", "mid_lower", "TE", "all_surface")
FORCE_COMPONENTS: tuple[str, ...] = (
    "cd_total",
    "cd_pressure",
    "cd_viscous",
    "cl_total",
    "cl_pressure",
    "cl_viscous",
)
N_ARC_GRID = 512
EXPECTED_VAL_COUNT = 16
EXPECTED_HIGH_AOA_COUNT = 10
EXPECTED_HIGH_AOA_UNFLAGGED_COUNT = 6


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _summary_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    arr = np.asarray(finite, dtype=np.float64)
    return {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def _angle_between_unit_vectors_deg(v1: F64, v2: F64) -> float:
    cross_z = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    dot_val = float(v1[0] * v2[0] + v1[1] * v2[1])
    return float(math.degrees(math.atan2(cross_z, dot_val)))


def _partition_arc_regions(xy_arc: F64) -> dict[str, NDArray[np.bool_]]:
    x = xy_arc[:, 0]
    y = xy_arc[:, 1]
    le = x < 0.05
    te = x > 0.90
    mid = (x >= 0.05) & (x <= 0.90)
    mid_upper = mid & (y >= 0.0)
    mid_lower = mid & (y < 0.0)
    all_surface = np.ones(xy_arc.shape[0], dtype=np.bool_)

    union_count = (
        int(np.count_nonzero(le))
        + int(np.count_nonzero(mid_upper))
        + int(np.count_nonzero(mid_lower))
        + int(np.count_nonzero(te))
    )
    if union_count != xy_arc.shape[0]:
        raise RuntimeError(
            f"Arc regions do not partition grid: {union_count} != {xy_arc.shape[0]}."
        )
    return {
        "LE": np.asarray(le, dtype=np.bool_),
        "mid_upper": np.asarray(mid_upper, dtype=np.bool_),
        "mid_lower": np.asarray(mid_lower, dtype=np.bool_),
        "TE": np.asarray(te, dtype=np.bool_),
        "all_surface": all_surface,
    }


def _remap_surface_p_wss_along_arc(
    src_sample: AirfoilSample,
    dst_sample: AirfoilSample,
) -> tuple[F64, F64]:
    """Remap ``src_sample`` surface ``(p, wss)`` along normalized arc length onto ``dst_sample``."""
    src_a2i = np.asarray(src_sample.aero_to_internal, dtype=np.int64)
    src_coords_surf = np.asarray(src_sample.coords, dtype=np.float64)[src_a2i, :2]
    src_conn = np.asarray(src_sample.aero_line_connectivity, dtype=np.int64)

    dst_a2i = np.asarray(dst_sample.aero_to_internal, dtype=np.int64)
    dst_coords_surf = np.asarray(dst_sample.coords, dtype=np.float64)[dst_a2i, :2]
    dst_conn = np.asarray(dst_sample.aero_line_connectivity, dtype=np.int64)

    src_ordered_closed, s_src_closed = surface_arc_length_order(
        src_coords_surf, src_conn, close_loop=True
    )
    dst_ordered, s_dst = surface_arc_length_order(
        dst_coords_surf, dst_conn, close_loop=False
    )
    if dst_ordered.shape[0] != dst_a2i.shape[0]:
        raise ValueError(
            f"Destination surface loop length {dst_ordered.shape[0]} != "
            f"aero_to_internal count {dst_a2i.shape[0]}."
        )

    p_src_surf = np.asarray(src_sample.p, dtype=np.float64)[src_a2i, 0]
    wss_src_surf = np.asarray(src_sample.wss, dtype=np.float64)[src_a2i, :2]

    p_src_closed = p_src_surf[src_ordered_closed]
    wss_src_closed = wss_src_surf[src_ordered_closed]

    p_dst_ordered = np.interp(s_dst, s_src_closed, p_src_closed)
    wss_dst_ordered = np.column_stack(
        [np.interp(s_dst, s_src_closed, wss_src_closed[:, ch]) for ch in range(2)]
    )

    p_dst_surf = np.empty(dst_a2i.shape[0], dtype=np.float64)
    p_dst_surf[dst_ordered] = p_dst_ordered
    wss_dst_surf = np.empty((dst_a2i.shape[0], 2), dtype=np.float64)
    wss_dst_surf[dst_ordered] = wss_dst_ordered

    n_dst_internal = int(dst_sample.coords.shape[0])
    p_internal = np.zeros(n_dst_internal, dtype=np.float64)
    wss_internal = np.zeros((n_dst_internal, 2), dtype=np.float64)
    p_internal[dst_a2i] = p_dst_surf
    wss_internal[dst_a2i] = wss_dst_surf
    return p_internal, wss_internal


def _integrate_on_sample(
    sample: AirfoilSample,
    p_internal: F64,
    wss_internal: F64,
    u_inf: float,
    aoa_deg: float,
) -> ForceBreakdown:
    return integrate_airfoil_forces(
        p_internal=p_internal,
        wss_internal=wss_internal,
        aero_to_internal=np.asarray(sample.aero_to_internal, dtype=np.int64),
        aero_line_connectivity=np.asarray(
            sample.aero_line_connectivity, dtype=np.int64
        ),
        aero_line_length=np.asarray(sample.aero_line_length, dtype=np.float64),
        aero_line_normals=np.asarray(sample.aero_line_normals, dtype=np.float64),
        u_inf=u_inf,
        aoa_deg=aoa_deg,
    )


def _force_val(fb: ForceBreakdown, key: str) -> float:
    return float(getattr(fb, key))


def _load_val_case_specs(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_cases = manifest["partitions"]["val"]
    if len(val_cases) != EXPECTED_VAL_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_VAL_COUNT} val cases, got {len(val_cases)}."
        )
    return [
        {
            "sample_id": str(c["sample_id"]),
            "cohort": "val",
            "high_c_flags": [],
            "data_dir": VAL_DATA_DIR,
            "u_inf_expected": float(c["u_inf"]),
            "aoa_deg_expected": float(c["aoa_deg"]),
        }
        for c in val_cases
    ]


def _load_high_aoa_case_specs(summary_path: Path) -> list[dict[str, Any]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    progress = summary["progress"]
    ha_entries = [p for p in progress if p.get("group") == "high_aoa"]
    if len(ha_entries) != EXPECTED_HIGH_AOA_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_HIGH_AOA_COUNT} high_aoa cases, got {len(ha_entries)}."
        )
    unflagged_count = sum(1 for p in ha_entries if not p.get("high_c_flags"))
    if unflagged_count != EXPECTED_HIGH_AOA_UNFLAGGED_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_HIGH_AOA_UNFLAGGED_COUNT} unflagged high_aoa cases, "
            f"got {unflagged_count}."
        )
    return [
        {
            "sample_id": str(p["sample_id"]),
            "cohort": "high_aoa",
            "high_c_flags": [str(flag) for flag in p.get("high_c_flags", [])],
            "data_dir": OOD_DATA_DIR,
            "u_inf_expected": None,
            "aoa_deg_expected": None,
        }
        for p in ha_entries
    ]


def _audit_case(
    spec: Mapping[str, Any],
    normalizer: SE2FeatureNormalizer,
    verify_remap_identity: bool = False,
) -> dict[str, Any]:
    sample_id = str(spec["sample_id"])
    data_dir = Path(spec["data_dir"])

    samples: dict[str, AirfoilSample] = {}
    x_le_by_lvl: dict[str, F64] = {}
    x_te_by_lvl: dict[str, F64] = {}
    c_hat_by_lvl: dict[str, F64] = {}
    chord_len_by_lvl: dict[str, float] = {}
    raw_arc_by_lvl: dict[str, F64] = {}
    norm_arc_by_lvl: dict[str, F64] = {}
    xy_arc_by_lvl: dict[str, F64] = {}
    native_forces_by_lvl: dict[str, ForceBreakdown] = {}
    n_surface_by_lvl: dict[str, int] = {}

    u_inf_ref: float | None = None
    aoa_deg_ref: float | None = None

    for lvl in LEVELS:
        h5_path = data_dir / sample_id / f"{lvl}.h5"
        sample = load_airfoil_hdf5(h5_path, dtype=np.float64)
        samples[lvl] = sample

        u_inf, aoa_deg = _extract_freestream_conditions(sample)
        if u_inf_ref is None or aoa_deg_ref is None:
            u_inf_ref, aoa_deg_ref = u_inf, aoa_deg
        elif not (
            math.isclose(u_inf, u_inf_ref, rel_tol=0.0, abs_tol=1e-5)
            and math.isclose(aoa_deg, aoa_deg_ref, rel_tol=0.0, abs_tol=1e-5)
        ):
            raise ValueError(
                f"Freestream mismatch across levels for {sample_id}/{lvl}: "
                f"({u_inf}, {aoa_deg}) vs ({u_inf_ref}, {aoa_deg_ref})."
            )
        if spec["u_inf_expected"] is not None and not math.isclose(
            u_inf, float(spec["u_inf_expected"]), rel_tol=0.0, abs_tol=1e-3
        ):
            raise ValueError(f"u_inf mismatch for {sample_id}/{lvl}.")
        if spec["aoa_deg_expected"] is not None and not math.isclose(
            aoa_deg, float(spec["aoa_deg_expected"]), rel_tol=0.0, abs_tol=1e-3
        ):
            raise ValueError(f"aoa_deg mismatch for {sample_id}/{lvl}.")

        coords = np.asarray(sample.coords, dtype=np.float64)[:, :2]
        a2i = np.asarray(sample.aero_to_internal, dtype=np.int64)
        line_conn = np.asarray(sample.aero_line_connectivity, dtype=np.int64)
        on_surface = np.asarray(sample.on_surface, dtype=np.float64).reshape(-1)
        if not np.all(on_surface[a2i] > 0.5):
            raise ValueError(
                f"aero_to_internal includes non-surface nodes for {sample_id}/{lvl}."
            )
        n_surface_by_lvl[lvl] = int(a2i.shape[0])

        coords_surf = coords[a2i]
        x_le, x_te = detect_airfoil_le_te(coords_surf, line_conn)
        chord_vec = x_te - x_le
        chord_len = float(np.linalg.norm(chord_vec))
        c_hat = chord_vec / chord_len

        x_le_by_lvl[lvl] = x_le
        x_te_by_lvl[lvl] = x_te
        c_hat_by_lvl[lvl] = c_hat
        chord_len_by_lvl[lvl] = chord_len

        raw_feats, _ = build_se2_features(
            sample,
            r_anchor_delta=normalizer.r_anchor_delta,
            sdf_delta=normalizer.sdf_delta,
        )
        norm_feats = normalizer.normalize_features(raw_feats)
        if not (np.all(np.isfinite(raw_feats)) and np.all(np.isfinite(norm_feats))):
            raise FloatingPointError(
                f"Non-finite SE(2) features detected for {sample_id}/{lvl}."
            )

        raw_surf = raw_feats[a2i].astype(np.float64)
        norm_surf = norm_feats[a2i].astype(np.float64)

        raw_arc_by_lvl[lvl] = interpolate_surface_to_arc_grid(
            coords_surf, line_conn, raw_surf, n_grid=N_ARC_GRID
        )
        norm_arc_by_lvl[lvl] = interpolate_surface_to_arc_grid(
            coords_surf, line_conn, norm_surf, n_grid=N_ARC_GRID
        )
        xy_arc_by_lvl[lvl] = interpolate_surface_to_arc_grid(
            coords_surf, line_conn, coords_surf, n_grid=N_ARC_GRID
        )

        native_forces_by_lvl[lvl] = _integrate_on_sample(
            sample,
            np.asarray(sample.p, dtype=np.float64),
            np.asarray(sample.wss, dtype=np.float64),
            u_inf=u_inf,
            aoa_deg=aoa_deg,
        )

    assert u_inf_ref is not None and aoa_deg_ref is not None

    if verify_remap_identity:
        p_id, wss_id = _remap_surface_p_wss_along_arc(samples["07"], samples["07"])
        a2i_07 = np.asarray(samples["07"].aero_to_internal, dtype=np.int64)
        p_err = float(
            np.max(
                np.abs(
                    p_id[a2i_07]
                    - np.asarray(samples["07"].p, dtype=np.float64)[a2i_07, 0]
                )
            )
        )
        wss_err = float(
            np.max(
                np.abs(
                    wss_id[a2i_07]
                    - np.asarray(samples["07"].wss, dtype=np.float64)[a2i_07, :2]
                )
            )
        )
        if p_err > 1e-10 or wss_err > 1e-10:
            raise RuntimeError(
                f"Arc-length self-remap identity failed for {sample_id}: "
                f"p_err={p_err}, wss_err={wss_err}"
            )

    # Partition the 512 arc-grid points using finest-level (09) interpolated (x, y)
    # so all 3 mesh pairs share an identical physical surface arc partition per case.
    region_masks = _partition_arc_regions(xy_arc_by_lvl["09"])
    region_counts = {
        reg: int(np.count_nonzero(mask)) for reg, mask in region_masks.items()
    }

    # 1. Anchor drift & 2. Surface-only feature drift across all 3 pairs.
    anchor_drift: dict[str, dict[str, float]] = {}
    feature_drift: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for m1, m2 in PAIRS:
        pair_key = f"{m1}_vs_{m2}"
        d_le = x_le_by_lvl[m1] - x_le_by_lvl[m2]
        d_te = x_te_by_lvl[m1] - x_te_by_lvl[m2]
        xy_diff = xy_arc_by_lvl[m1] - xy_arc_by_lvl[m2]
        xy_dist = np.linalg.norm(xy_diff, axis=1)

        anchor_drift[pair_key] = {
            "norm_dle": float(np.linalg.norm(d_le)),
            "dx_le": float(d_le[0]),
            "abs_dx_le": float(abs(d_le[0])),
            "dy_le": float(d_le[1]),
            "abs_dy_le": float(abs(d_le[1])),
            "norm_dte": float(np.linalg.norm(d_te)),
            "dx_te": float(d_te[0]),
            "abs_dx_te": float(abs(d_te[0])),
            "dy_te": float(d_te[1]),
            "abs_dy_te": float(abs(d_te[1])),
            "c_hat_angle_deg": _angle_between_unit_vectors_deg(
                c_hat_by_lvl[m1], c_hat_by_lvl[m2]
            ),
            "abs_dchord_len": float(abs(chord_len_by_lvl[m1] - chord_len_by_lvl[m2])),
            "arc_xy_rmse": float(np.sqrt(np.mean(xy_dist * xy_dist))),
            "arc_xy_max_err": float(np.max(xy_dist)),
        }

        pair_feat: dict[str, dict[str, dict[str, float]]] = {
            "normalized": {},
            "raw": {},
        }
        diff_norm = norm_arc_by_lvl[m1] - norm_arc_by_lvl[m2]
        diff_raw = raw_arc_by_lvl[m1] - raw_arc_by_lvl[m2]

        for reg in ARC_REGIONS:
            mask = region_masks[reg]
            if not np.any(mask):
                pair_feat["normalized"][reg] = {
                    name: float("nan") for name in SE2_FEATURE_NAMES
                }
                pair_feat["raw"][reg] = {
                    name: float("nan") for name in SE2_FEATURE_NAMES
                }
                continue
            rmse_norm = np.sqrt(np.mean(diff_norm[mask] ** 2, axis=0))
            rmse_raw = np.sqrt(np.mean(diff_raw[mask] ** 2, axis=0))
            pair_feat["normalized"][reg] = {
                name: float(rmse_norm[idx])
                for idx, name in enumerate(SE2_FEATURE_NAMES)
            }
            pair_feat["raw"][reg] = {
                name: float(rmse_raw[idx]) for idx, name in enumerate(SE2_FEATURE_NAMES)
            }
        feature_drift[pair_key] = pair_feat

    # 3. CFD-only polyline-geometry discretization vs field-drift baseline.
    cfd_force_audit: dict[str, dict[str, dict[str, float]]] = {}
    for m_coarse, m_fine in FORCE_PAIRS:
        pair_key = f"{m_coarse}_vs_{m_fine}"
        p_fine_on_coarse, wss_fine_on_coarse = _remap_surface_p_wss_along_arc(
            src_sample=samples[m_fine],
            dst_sample=samples[m_coarse],
        )
        f_fine_on_coarse = _integrate_on_sample(
            samples[m_coarse],
            p_fine_on_coarse,
            wss_fine_on_coarse,
            u_inf=u_inf_ref,
            aoa_deg=aoa_deg_ref,
        )

        # Reverse direction as symmetry cross-check: coarse CFD remapped onto fine polyline.
        p_coarse_on_fine, wss_coarse_on_fine = _remap_surface_p_wss_along_arc(
            src_sample=samples[m_coarse],
            dst_sample=samples[m_fine],
        )
        f_coarse_on_fine = _integrate_on_sample(
            samples[m_fine],
            p_coarse_on_fine,
            wss_coarse_on_fine,
            u_inf=u_inf_ref,
            aoa_deg=aoa_deg_ref,
        )

        f_coarse_native = native_forces_by_lvl[m_coarse]
        f_fine_native = native_forces_by_lvl[m_fine]

        comp_records: dict[str, dict[str, float]] = {}
        for comp in FORCE_COMPONENTS:
            v_cc = _force_val(f_coarse_native, comp)
            v_ff = _force_val(f_fine_native, comp)
            v_fc = _force_val(f_fine_on_coarse, comp)
            v_cf = _force_val(f_coarse_on_fine, comp)

            poly_signed = v_fc - v_ff
            field_signed = v_fc - v_cc
            total_signed = v_ff - v_cc

            # Exact algebraic check: total_signed == field_signed - poly_signed.
            if not math.isclose(
                total_signed, field_signed - poly_signed, rel_tol=0.0, abs_tol=1e-12
            ):
                raise RuntimeError(
                    f"Force decomposition identity violated for {sample_id}/{pair_key}/{comp}."
                )

            poly_abs = abs(poly_signed)
            field_abs = abs(field_signed)
            denom = poly_abs + field_abs
            comp_records[comp] = {
                "cfd_coarse_on_poly_coarse": v_cc,
                "cfd_fine_on_poly_fine": v_ff,
                "cfd_fine_on_poly_coarse": v_fc,
                "cfd_coarse_on_poly_fine": v_cf,
                "total_native_abs_diff": abs(total_signed),
                "total_native_signed_diff": total_signed,
                "pure_polyline_geom_abs_err": poly_abs,
                "pure_polyline_geom_signed_err": poly_signed,
                "pure_field_abs_err": field_abs,
                "pure_field_signed_err": field_signed,
                "reverse_polyline_geom_abs_err": abs(v_cf - v_cc),
                "reverse_field_abs_err": abs(v_ff - v_cf),
                "polyline_share_of_l1_sum": (poly_abs / denom) if denom > 0.0 else 0.0,
            }
        cfd_force_audit[pair_key] = comp_records

    return {
        "sample_id": sample_id,
        "cohort": str(spec["cohort"]),
        "high_c_flags": list(spec["high_c_flags"]),
        "u_inf": u_inf_ref,
        "aoa_deg": aoa_deg_ref,
        "n_surface_vertices": n_surface_by_lvl,
        "arc_region_counts_ref09": region_counts,
        "anchors_by_level": {
            lvl: {
                "x_le": [float(x_le_by_lvl[lvl][0]), float(x_le_by_lvl[lvl][1])],
                "x_te": [float(x_te_by_lvl[lvl][0]), float(x_te_by_lvl[lvl][1])],
                "chord_len": chord_len_by_lvl[lvl],
            }
            for lvl in LEVELS
        },
        "anchor_drift": anchor_drift,
        "surface_feature_drift": feature_drift,
        "cfd_polyline_vs_field_drift": cfd_force_audit,
    }


def _aggregate_cohort(case_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    anchor_keys = (
        "norm_dle",
        "dx_le",
        "abs_dx_le",
        "dy_le",
        "abs_dy_le",
        "norm_dte",
        "dx_te",
        "abs_dx_te",
        "dy_te",
        "abs_dy_te",
        "c_hat_angle_deg",
        "abs_dchord_len",
        "arc_xy_rmse",
        "arc_xy_max_err",
    )

    anchor_summary: dict[str, dict[str, Any]] = {}
    for m1, m2 in PAIRS:
        pair_key = f"{m1}_vs_{m2}"
        anchor_summary[pair_key] = {
            metric: _summary_stats(
                [float(r["anchor_drift"][pair_key][metric]) for r in case_records]
            )
            for metric in anchor_keys
        }

    feature_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for m1, m2 in PAIRS:
        pair_key = f"{m1}_vs_{m2}"
        feature_summary[pair_key] = {}
        for scale in ("normalized", "raw"):
            scale_summary: dict[str, Any] = {}
            for reg in ARC_REGIONS:
                chan_stats: dict[str, dict[str, float | int | None]] = {}
                ranked: list[dict[str, Any]] = []
                for idx, name in enumerate(SE2_FEATURE_NAMES):
                    vals = [
                        float(r["surface_feature_drift"][pair_key][scale][reg][name])
                        for r in case_records
                    ]
                    stats = _summary_stats(vals)
                    chan_stats[name] = stats
                    med = stats["median"]
                    ranked.append(
                        {
                            "channel_index": idx,
                            "channel": name,
                            "median_rmse": med if med is not None else -1.0,
                            "mean_rmse": stats["mean"],
                            "max_rmse": stats["max"],
                        }
                    )
                ranked.sort(key=lambda item: float(item["median_rmse"]), reverse=True)
                top5 = [
                    {
                        "rank": rank_idx + 1,
                        "channel_index": item["channel_index"],
                        "channel": item["channel"],
                        "median_rmse": item["median_rmse"],
                        "mean_rmse": item["mean_rmse"],
                        "max_rmse": item["max_rmse"],
                    }
                    for rank_idx, item in enumerate(ranked[:5])
                ]
                scale_summary[reg] = {
                    "channels": chan_stats,
                    "top5_by_median_rmse": top5,
                }
            feature_summary[pair_key][scale] = scale_summary

    force_metrics = (
        "total_native_abs_diff",
        "pure_polyline_geom_abs_err",
        "pure_field_abs_err",
        "pure_polyline_geom_signed_err",
        "pure_field_signed_err",
        "reverse_polyline_geom_abs_err",
        "reverse_field_abs_err",
        "polyline_share_of_l1_sum",
    )
    force_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for m_coarse, m_fine in FORCE_PAIRS:
        pair_key = f"{m_coarse}_vs_{m_fine}"
        force_summary[pair_key] = {}
        for comp in FORCE_COMPONENTS:
            comp_stats: dict[str, Any] = {
                metric: _summary_stats(
                    [
                        float(r["cfd_polyline_vs_field_drift"][pair_key][comp][metric])
                        for r in case_records
                    ]
                )
                for metric in force_metrics
            }
            med_poly = comp_stats["pure_polyline_geom_abs_err"]["median"]
            med_total = comp_stats["total_native_abs_diff"]["median"]
            med_field = comp_stats["pure_field_abs_err"]["median"]
            comp_stats["ratio_median_poly_to_total"] = (
                float(med_poly / med_total)
                if (med_poly is not None and med_total is not None and med_total > 0.0)
                else None
            )
            comp_stats["ratio_median_poly_to_field"] = (
                float(med_poly / med_field)
                if (med_poly is not None and med_field is not None and med_field > 0.0)
                else None
            )
            force_summary[pair_key][comp] = comp_stats

    arc_region_counts_summary = {
        reg: _summary_stats(
            [float(r["arc_region_counts_ref09"][reg]) for r in case_records]
        )
        for reg in ARC_REGIONS
    }

    return {
        "n_cases": len(case_records),
        "sample_ids": [str(r["sample_id"]) for r in case_records],
        "arc_region_point_counts": arc_region_counts_summary,
        "anchor_drift": anchor_summary,
        "surface_feature_drift": feature_summary,
        "cfd_polyline_vs_field_drift": force_summary,
    }


def run_audit(output_path: Path = OUTPUT_PATH) -> dict[str, Any]:
    t0 = perf_counter()

    normalizer = SE2FeatureNormalizer.load_json(NORMALIZER_PATH)
    val_specs = _load_val_case_specs(MANIFEST_PATH)
    ha_specs = _load_high_aoa_case_specs(OOD_SUMMARY_PATH)

    val_records: list[dict[str, Any]] = []
    for idx, spec in enumerate(val_specs):
        val_records.append(
            _audit_case(spec, normalizer, verify_remap_identity=(idx == 0))
        )

    ha_records: list[dict[str, Any]] = []
    for idx, spec in enumerate(ha_specs):
        ha_records.append(
            _audit_case(spec, normalizer, verify_remap_identity=(idx == 0))
        )

    ha_unflagged_records = [r for r in ha_records if not r["high_c_flags"]]
    if len(ha_unflagged_records) != EXPECTED_HIGH_AOA_UNFLAGGED_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_HIGH_AOA_UNFLAGGED_COUNT} unflagged high_aoa records, "
            f"got {len(ha_unflagged_records)}."
        )

    elapsed_sec = perf_counter() - t0
    payload: dict[str, Any] = {
        "meta": {
            "script": "stage8a_surface_feature_audit.py",
            "created_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_sec": elapsed_sec,
            "execution_device": "cpu",
            "test_split_loaded": False,
            "git_provenance": git_provenance(ROOT),
            "levels": list(LEVELS),
            "pairs": [f"{a}_vs_{b}" for a, b in PAIRS],
            "n_arc_grid": N_ARC_GRID,
            "arc_region_definitions": {
                "reference_xy_source": "level_09_interpolated_arc_grid",
                "LE": "x < 0.05",
                "mid_upper": "(0.05 <= x <= 0.90) & (y >= 0.0)",
                "mid_lower": "(0.05 <= x <= 0.90) & (y < 0.0)",
                "TE": "x > 0.90",
                "all_surface": "all 512 uniform arc-length grid points",
            },
            "normalizer_path": str(NORMALIZER_PATH.relative_to(ROOT)),
            "normalizer_sha256": _sha256_file(NORMALIZER_PATH),
            "r_anchor_delta": normalizer.r_anchor_delta,
            "sdf_delta": normalizer.sdf_delta,
            "feature_dim": SE2_FEATURE_DIM,
            "feature_names": list(SE2_FEATURE_NAMES),
            "continuous_channel_indices": list(SE2_CONTINUOUS_CHANNEL_INDICES),
            "cohorts": {
                "val": {
                    "n": len(val_records),
                    "sample_ids": [r["sample_id"] for r in val_records],
                },
                "high_aoa": {
                    "n": len(ha_records),
                    "sample_ids": [r["sample_id"] for r in ha_records],
                    "flagged_sample_ids": [
                        r["sample_id"] for r in ha_records if r["high_c_flags"]
                    ],
                },
                "high_aoa_unflagged": {
                    "n": len(ha_unflagged_records),
                    "sample_ids": [r["sample_id"] for r in ha_unflagged_records],
                },
            },
        },
        "summary": {
            "val": _aggregate_cohort(val_records),
            "high_aoa": _aggregate_cohort(ha_records),
            "high_aoa_unflagged": _aggregate_cohort(ha_unflagged_records),
        },
        "per_case": {
            "val": val_records,
            "high_aoa": ha_records,
        },
    }

    _write_json_atomic(output_path, payload)
    return payload


def _print_report(payload: Mapping[str, Any]) -> None:
    summary = payload["summary"]
    print(
        f"Stage 8A Surface Feature & CFD Polyline Audit complete "
        f"({payload['meta']['elapsed_sec']:.2f}s, device=cpu)"
    )
    print(f"Saved: {OUTPUT_PATH}")
    for cohort in ("val", "high_aoa", "high_aoa_unflagged"):
        cs = summary[cohort]
        print(f"\n=== COHORT: {cohort} (n={cs['n_cases']}) ===")
        print("1. Anchor drift (median / max):")
        for pair in ("00_vs_07", "07_vs_09", "00_vs_09"):
            ad = cs["anchor_drift"][pair]
            print(
                f"  {pair}: ||d_LE||={ad['norm_dle']['median']:.3e}/{ad['norm_dle']['max']:.3e}, "
                f"|dx_LE|={ad['abs_dx_le']['median']:.3e}/{ad['abs_dx_le']['max']:.3e}, "
                f"|dy_LE|={ad['abs_dy_le']['median']:.3e}/{ad['abs_dy_le']['max']:.3e}, "
                f"||d_TE||={ad['norm_dte']['median']:.3e}/{ad['norm_dte']['max']:.3e}, "
                f"angle(c_hat)={ad['c_hat_angle_deg']['median']:.4f}/{ad['c_hat_angle_deg']['max']:.4f} deg"
            )
        print("2. Top-5 normalized surface feature drift (median RMSE):")
        for pair in ("00_vs_07", "07_vs_09"):
            for reg in ("LE", "all_surface"):
                top5 = cs["surface_feature_drift"][pair]["normalized"][reg][
                    "top5_by_median_rmse"
                ]
                items = ", ".join(
                    f"{t['channel']}={t['median_rmse']:.4f}" for t in top5
                )
                print(f"  {pair} [{reg}]: {items}")
        print("3. CFD polyline-geometry vs field-drift |dCd| (case medians):")
        for pair in ("07_vs_09", "00_vs_07"):
            for comp in ("cd_total", "cd_pressure", "cd_viscous"):
                fs = cs["cfd_polyline_vs_field_drift"][pair][comp]
                print(
                    f"  {pair} {comp}: total={fs['total_native_abs_diff']['median']:.5f}, "
                    f"poly_geom={fs['pure_polyline_geom_abs_err']['median']:.5f}, "
                    f"field={fs['pure_field_abs_err']['median']:.5f}"
                )


def main() -> None:
    payload = run_audit()
    _print_report(payload)


if __name__ == "__main__":
    main()
