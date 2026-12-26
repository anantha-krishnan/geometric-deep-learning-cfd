"""CPU-only validation audit of Stage 8A SE(2) setup-relative features (n=16 val cases).

Audits all 48 validation meshes (16 val cases x levels 00/07/09) with zero test-split
exposure and zero CUDA usage:
1. SE(2)-invariant LE/TE anchor detection accuracy vs canonical (0, 0) / (1, 0).
2. Closest-surface displacement ||d_surf|| agreement with stored HDF5 sdf.
3. Zero NaN/Inf across all 17 feature channels and wind-basis orthogonality.
4. Cross-mesh feature consistency (00_vs_07 and 07_vs_09) on the shared 240x120
   common fluid grid via ``interpolate_volume_to_grid``.

Output:
    ``artifacts/stage8_s1/s1_feature_audit_val.json``
"""

from __future__ import annotations

import json
import math
import sys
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

from data.hdf5_io import load_airfoil_hdf5
from eval.remapping import interpolate_volume_to_grid, make_common_volume_grid
from physics.se2_features import (
    SE2_CONTINUOUS_CHANNEL_INDICES,
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    build_se2_features,
    closest_surface_displacement,
    detect_airfoil_le_te,
)
from train.trainer import git_provenance

MANIFEST_PATH = ROOT / "configs" / "stage3_split_manifest.json"
DATA_DIR = ROOT / "datasets" / "multi-fidelity-airfoil"
OUTPUT_PATH = ROOT / "artifacts" / "stage8_s1" / "s1_feature_audit_val.json"

LEVELS: tuple[str, ...] = ("00", "07", "09")
PAIRS: tuple[tuple[str, str], ...] = (("00", "07"), ("07", "09"))
EXPECTED_VAL_CASES = 16
LE_TE_TOL = 1e-3

# Channels [11, 12] (wall normals) and [16] (on_surface) are supported strictly on
# surface vertices and decay across the first fluid triangle layer; all other 14
# channels are smooth volume fields defined throughout the fluid domain.
WALL_LOCALIZED_CHANNELS: tuple[int, ...] = (11, 12, 16)
VOLUME_CHANNELS: tuple[int, ...] = tuple(
    i for i in range(SE2_FEATURE_DIM) if i not in WALL_LOCALIZED_CHANNELS
)


def _summary_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def run_audit(
    manifest_path: Path = MANIFEST_PATH,
    data_dir: Path = DATA_DIR,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    t0 = perf_counter()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_cases = manifest["partitions"]["val"]
    if len(val_cases) != EXPECTED_VAL_CASES:
        raise ValueError(
            f"Expected {EXPECTED_VAL_CASES} validation cases, got {len(val_cases)}."
        )

    grid_xy, cell_area = make_common_volume_grid(nx=240, ny=120)
    canonical_le = np.array([0.0, 0.0], dtype=np.float64)
    canonical_te = np.array([1.0, 0.0], dtype=np.float64)

    per_mesh: list[dict[str, Any]] = []
    pair_case_records: dict[str, list[dict[str, Any]]] = {
        f"{a}_vs_{b}": [] for a, b in PAIRS
    }
    pair_channel_stats: dict[str, dict[str, dict[str, list[float]]]] = {
        f"{a}_vs_{b}": {
            name: {
                "max_abs_diff": [],
                "mean_abs_diff": [],
                "rmse": [],
                "rel_l2": [],
            }
            for name in SE2_FEATURE_NAMES
        }
        for a, b in PAIRS
    }

    for case in val_cases:
        sample_id = str(case["sample_id"])
        grid_feats_by_level: dict[str, NDArray[np.float64]] = {}
        grid_valid_by_level: dict[str, NDArray[np.bool_]] = {}
        le_by_level: dict[str, NDArray[np.float64]] = {}
        te_by_level: dict[str, NDArray[np.float64]] = {}

        for lvl in LEVELS:
            h5_path = data_dir / sample_id / f"{lvl}.h5"
            sample = load_airfoil_hdf5(h5_path, dtype=np.float64)

            coords = np.asarray(sample.coords, dtype=np.float64)[:, :2]
            a2i = np.asarray(sample.aero_to_internal, dtype=np.int64)
            coords_surf = coords[a2i]
            line_conn = np.asarray(sample.aero_line_connectivity, dtype=np.int64)
            on_surf = np.asarray(sample.on_surface, dtype=np.float64).reshape(-1)
            sdf = np.asarray(sample.sdf, dtype=np.float64).reshape(-1)

            x_le, x_te = detect_airfoil_le_te(coords_surf, line_conn)
            le_by_level[lvl] = x_le
            te_by_level[lvl] = x_te
            le_err = float(np.linalg.norm(x_le - canonical_le))
            xmin_vertex = coords_surf[int(np.argmin(coords_surf[:, 0]))]
            le_err_vs_xmin = float(np.linalg.norm(x_le - xmin_vertex))
            te_err = float(np.linalg.norm(x_te - canonical_te))
            chord_len = float(np.linalg.norm(x_te - x_le))

            d_surf = closest_surface_displacement(
                coords, coords_surf, line_conn, on_surf
            )
            d_surf_norm = np.linalg.norm(d_surf, axis=1)
            signed_diff = d_surf_norm - sdf
            abs_diff = np.abs(signed_diff)
            wall_mask = on_surf > 0.5
            on_surf_d_max = (
                float(np.max(d_surf_norm[wall_mask])) if np.any(wall_mask) else 0.0
            )

            t_build = perf_counter()
            se2_feats, rot_q = build_se2_features(sample)
            build_ms = (perf_counter() - t_build) * 1000.0

            nonfinite_count = int(np.count_nonzero(~np.isfinite(se2_feats)))
            rot_q64 = rot_q.astype(np.float64)
            rot_orth_err = float(np.max(np.abs(rot_q64.T @ rot_q64 - np.eye(2))))
            rot_det = float(np.linalg.det(rot_q64))

            aoa_rad = math.radians(float(case["aoa_deg"]))
            expected_c_hat_wind = np.array(
                [math.cos(aoa_rad), -math.sin(aoa_rad)], dtype=np.float64
            )
            c_hat_wind = se2_feats[0, 13:15].astype(np.float64)
            chord_orient_err = float(np.linalg.norm(c_hat_wind - expected_c_hat_wind))

            per_mesh.append(
                {
                    "sample_id": sample_id,
                    "naca_code": str(case["naca_code"]),
                    "aoa_deg": float(case["aoa_deg"]),
                    "level": lvl,
                    "n_nodes": int(coords.shape[0]),
                    "n_surface_nodes": int(coords_surf.shape[0]),
                    "x_le": [float(x_le[0]), float(x_le[1])],
                    "x_te": [float(x_te[0]), float(x_te[1])],
                    "le_err": le_err,
                    "le_err_vs_xmin": le_err_vs_xmin,
                    "te_err": te_err,
                    "chord_len": chord_len,
                    "d_surf_vs_sdf_max_abs": float(np.max(abs_diff)),
                    "d_surf_vs_sdf_max_signed": float(np.max(signed_diff)),
                    "d_surf_vs_sdf_min_signed": float(np.min(signed_diff)),
                    "d_surf_vs_sdf_rmse": float(np.sqrt(np.mean(signed_diff**2))),
                    "on_surface_d_surf_max": on_surf_d_max,
                    "nonfinite_count": nonfinite_count,
                    "rot_orth_err": rot_orth_err,
                    "rot_det": rot_det,
                    "chord_orient_err": chord_orient_err,
                    "feature_build_ms": build_ms,
                }
            )

            g_vals, g_valid = interpolate_volume_to_grid(
                coords,
                np.asarray(sample.connectivity, dtype=np.int64),
                se2_feats.astype(np.float64),
                grid_xy,
            )
            grid_feats_by_level[lvl] = g_vals
            grid_valid_by_level[lvl] = g_valid

        for lvl_a, lvl_b in PAIRS:
            pair_key = f"{lvl_a}_vs_{lvl_b}"
            shared_mask = grid_valid_by_level[lvl_a] & grid_valid_by_level[lvl_b]
            n_shared = int(np.count_nonzero(shared_mask))
            if n_shared == 0:
                raise RuntimeError(
                    f"No shared valid fluid grid points for {sample_id} {pair_key}."
                )

            va = grid_feats_by_level[lvl_a][shared_mask]
            vb = grid_feats_by_level[lvl_b][shared_mask]
            diff = va - vb

            ch_max_abs: dict[str, float] = {}
            ch_rmse: dict[str, float] = {}
            for ch_idx, ch_name in enumerate(SE2_FEATURE_NAMES):
                d_ch = diff[:, ch_idx]
                abs_d = np.abs(d_ch)
                max_abs = float(np.max(abs_d))
                mean_abs = float(np.mean(abs_d))
                rmse = float(np.sqrt(np.mean(d_ch * d_ch)))
                ref_rms = float(np.sqrt(np.mean(vb[:, ch_idx] ** 2)))
                rel_l2 = rmse / max(ref_rms, 1e-12)

                ch_max_abs[ch_name] = max_abs
                ch_rmse[ch_name] = rmse
                rec = pair_channel_stats[pair_key][ch_name]
                rec["max_abs_diff"].append(max_abs)
                rec["mean_abs_diff"].append(mean_abs)
                rec["rmse"].append(rmse)
                rec["rel_l2"].append(rel_l2)

            vol_names = [SE2_FEATURE_NAMES[i] for i in VOLUME_CHANNELS]
            wall_names = [SE2_FEATURE_NAMES[i] for i in WALL_LOCALIZED_CHANNELS]
            pair_case_records[pair_key].append(
                {
                    "sample_id": sample_id,
                    "le_cross_mesh_drift": float(
                        np.linalg.norm(le_by_level[lvl_a] - le_by_level[lvl_b])
                    ),
                    "te_cross_mesh_drift": float(
                        np.linalg.norm(te_by_level[lvl_a] - te_by_level[lvl_b])
                    ),
                    "shared_valid_points": n_shared,
                    "shared_valid_fraction": float(n_shared / grid_xy.shape[0]),
                    "volume_channels_max_abs_diff": max(
                        ch_max_abs[name] for name in vol_names
                    ),
                    "volume_channels_max_rmse": max(
                        ch_rmse[name] for name in vol_names
                    ),
                    "wall_channels_max_abs_diff": max(
                        ch_max_abs[name] for name in wall_names
                    ),
                    "wall_channels_max_rmse": max(ch_rmse[name] for name in wall_names),
                }
            )

    # Aggregate anchor & d_surf diagnostics.
    all_le_errs = [m["le_err"] for m in per_mesh]
    all_le_xmin_errs = [m["le_err_vs_xmin"] for m in per_mesh]
    all_te_errs = [m["te_err"] for m in per_mesh]
    all_d_abs = [m["d_surf_vs_sdf_max_abs"] for m in per_mesh]
    all_d_max_signed = [m["d_surf_vs_sdf_max_signed"] for m in per_mesh]
    all_d_min_signed = [m["d_surf_vs_sdf_min_signed"] for m in per_mesh]
    all_d_rmse = [m["d_surf_vs_sdf_rmse"] for m in per_mesh]
    all_build_ms = [m["feature_build_ms"] for m in per_mesh]
    total_nonfinite = sum(int(m["nonfinite_count"]) for m in per_mesh)

    by_level_summary: dict[str, Any] = {}
    for lvl in LEVELS:
        subset = [m for m in per_mesh if m["level"] == lvl]
        by_level_summary[lvl] = {
            "n_meshes": len(subset),
            "le_err": _summary_stats([m["le_err"] for m in subset]),
            "te_err": _summary_stats([m["te_err"] for m in subset]),
            "d_surf_vs_sdf_max_abs": _summary_stats(
                [m["d_surf_vs_sdf_max_abs"] for m in subset]
            ),
            "d_surf_vs_sdf_rmse": _summary_stats(
                [m["d_surf_vs_sdf_rmse"] for m in subset]
            ),
            "feature_build_ms": _summary_stats([m["feature_build_ms"] for m in subset]),
        }

    cross_mesh_summary: dict[str, Any] = {}
    for lvl_a, lvl_b in PAIRS:
        pair_key = f"{lvl_a}_vs_{lvl_b}"
        per_ch: dict[str, Any] = {}
        for ch_name in SE2_FEATURE_NAMES:
            stats = pair_channel_stats[pair_key][ch_name]
            per_ch[ch_name] = {
                "max_abs_diff": _summary_stats(stats["max_abs_diff"]),
                "mean_abs_diff": _summary_stats(stats["mean_abs_diff"]),
                "rmse": _summary_stats(stats["rmse"]),
                "rel_l2": _summary_stats(stats["rel_l2"]),
            }
        vol_names = [SE2_FEATURE_NAMES[i] for i in VOLUME_CHANNELS]
        wall_names = [SE2_FEATURE_NAMES[i] for i in WALL_LOCALIZED_CHANNELS]
        cross_mesh_summary[pair_key] = {
            "le_cross_mesh_drift": _summary_stats(
                [r["le_cross_mesh_drift"] for r in pair_case_records[pair_key]]
            ),
            "te_cross_mesh_drift": _summary_stats(
                [r["te_cross_mesh_drift"] for r in pair_case_records[pair_key]]
            ),
            "shared_valid_fraction": _summary_stats(
                [r["shared_valid_fraction"] for r in pair_case_records[pair_key]]
            ),
            "volume_channels_summary": {
                "channel_names": vol_names,
                "max_abs_diff_across_all": max(
                    per_ch[n]["max_abs_diff"]["max"] for n in vol_names
                ),
                "max_rmse_across_all": max(per_ch[n]["rmse"]["max"] for n in vol_names),
                "max_median_rmse_across_channels": max(
                    per_ch[n]["rmse"]["median"] for n in vol_names
                ),
                "max_median_rel_l2_across_channels": max(
                    per_ch[n]["rel_l2"]["median"] for n in vol_names
                ),
            },
            "wall_localized_channels_summary": {
                "channel_names": wall_names,
                "max_abs_diff_across_all": max(
                    per_ch[n]["max_abs_diff"]["max"] for n in wall_names
                ),
                "max_rmse_across_all": max(
                    per_ch[n]["rmse"]["max"] for n in wall_names
                ),
            },
            "per_channel": per_ch,
            "per_case": pair_case_records[pair_key],
        }

    runtime_seconds = float(perf_counter() - t0)
    checks = {
        "all_le_err_lt_1e3": bool(max(all_le_errs) < LE_TE_TOL),
        "all_le_err_vs_xmin_lt_1e3": bool(max(all_le_xmin_errs) < LE_TE_TOL),
        "all_le_cross_mesh_drift_lt_1e3": bool(
            max(
                cross_mesh_summary[f"{a}_vs_{b}"]["le_cross_mesh_drift"]["max"]
                for a, b in PAIRS
            )
            < LE_TE_TOL
        ),
        "all_te_err_lt_1e3": bool(max(all_te_errs) < LE_TE_TOL),
        "zero_nonfinite": bool(total_nonfinite == 0),
        "all_on_surface_d_surf_zero": bool(
            max(m["on_surface_d_surf_max"] for m in per_mesh) == 0.0
        ),
        "all_rot_orthonormal": bool(
            max(m["rot_orth_err"] for m in per_mesh) < 1e-6
            and all(abs(m["rot_det"] - 1.0) < 1e-6 for m in per_mesh)
        ),
    }

    report: dict[str, Any] = {
        "stage": "stage8a_phase_a1_se2_feature_audit",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split": "val",
        "test_split_loaded": False,
        "device": "cpu",
        "n_cases": len(val_cases),
        "levels": list(LEVELS),
        "n_meshes": len(per_mesh),
        "feature_dim": SE2_FEATURE_DIM,
        "feature_names": list(SE2_FEATURE_NAMES),
        "continuous_channel_indices": list(SE2_CONTINUOUS_CHANNEL_INDICES),
        "common_grid": {
            "nx": 240,
            "ny": 120,
            "n_points": int(grid_xy.shape[0]),
            "x_bounds": [-1.9, 3.9],
            "y_bounds": [-1.4, 1.4],
            "cell_area": cell_area,
        },
        "runtime_seconds": runtime_seconds,
        "git_provenance": git_provenance(ROOT),
        "checks": checks,
        "aggregate_anchor_and_surface": {
            "le_err": _summary_stats(all_le_errs),
            "le_err_vs_xmin": _summary_stats(all_le_xmin_errs),
            "te_err": _summary_stats(all_te_errs),
            "d_surf_vs_sdf_max_abs": _summary_stats(all_d_abs),
            "d_surf_vs_sdf_max_signed": _summary_stats(all_d_max_signed),
            "d_surf_vs_sdf_min_signed": _summary_stats(all_d_min_signed),
            "d_surf_vs_sdf_rmse": _summary_stats(all_d_rmse),
            "chord_orient_err": _summary_stats(
                [m["chord_orient_err"] for m in per_mesh]
            ),
            "total_nonfinite_count": total_nonfinite,
            "feature_build_ms": _summary_stats(all_build_ms),
        },
        "by_level": by_level_summary,
        "cross_mesh_consistency": cross_mesh_summary,
        "per_mesh": per_mesh,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    report = run_audit()
    agg = report["aggregate_anchor_and_surface"]
    cm = report["cross_mesh_consistency"]
    print(f"Stage 8A Phase A1 SE(2) Feature Audit (val, {report['n_meshes']} meshes)")
    print(f"  runtime_seconds:         {report['runtime_seconds']:.2f}s")
    print(f"  max LE err vs (0,0):     {agg['le_err']['max']:.3e}")
    print(f"  max TE err vs (1,0):     {agg['te_err']['max']:.3e}")
    print(
        f"  max | ||d_surf||-sdf |:  {agg['d_surf_vs_sdf_max_abs']['max']:.3e} "
        f"(max signed: {agg['d_surf_vs_sdf_max_signed']['max']:.3e}, "
        f"min signed: {agg['d_surf_vs_sdf_min_signed']['min']:.3e})"
    )
    print(f"  total non-finite:        {agg['total_nonfinite_count']}")
    print(
        f"  feature build ms (mean/max): "
        f"{agg['feature_build_ms']['mean']:.2f} / {agg['feature_build_ms']['max']:.2f} ms"
    )
    for pair_key in ("00_vs_07", "07_vs_09"):
        vol = cm[pair_key]["volume_channels_summary"]
        wall = cm[pair_key]["wall_localized_channels_summary"]
        print(
            f"  cross-mesh {pair_key}: "
            f"vol max_abs={vol['max_abs_diff_across_all']:.3e}, "
            f"vol max_rmse={vol['max_rmse_across_all']:.3e}, "
            f"vol max_med_rel_l2={vol['max_median_rel_l2_across_channels']:.3e}; "
            f"wall max_rmse={wall['max_rmse_across_all']:.3e}"
        )
    print(f"  checks: {report['checks']}")
    print(f"  saved:  {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
