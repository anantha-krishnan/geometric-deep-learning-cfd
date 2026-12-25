"""Pure-CPU analytical audit of Transolver Fourier wavelengths and quadrature weights.

Runs strictly on CPU with zero GPU usage, zero model training, and zero test-split
exposure (uses only the pinned 16 validation cases from ``stage3_split_manifest.json``).

Outputs:
    ``artifacts/stage7_h1/h1_quadrature_lvl07_seed43/diag_val/fourier_and_quadrature_math.json``
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.hdf5_io import load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from eval.metrics import PHYSICAL_REGIONS, compute_physical_region_masks
from models.transolver import ContinuousSincosEmbed
from physics.quadrature import nodal_area_weights
from train.trainer import git_provenance

NORMALIZER_PATH = (
    ROOT / "artifacts" / "stage4_baseline" / "baseline_lvl07_seed43" / "normalizer.json"
)
MANIFEST_PATH = ROOT / "configs" / "stage3_split_manifest.json"
DATA_DIR = ROOT / "datasets" / "multi-fidelity-airfoil"
OUTPUT_PATH = (
    ROOT
    / "artifacts"
    / "stage7_h1"
    / "h1_quadrature_lvl07_seed43"
    / "diag_val"
    / "fourier_and_quadrature_math.json"
)

LEVELS: tuple[str, ...] = ("00", "07", "09")
PAIRS: tuple[tuple[str, str], ...] = (("00", "07"), ("07", "09"), ("00", "09"))
COORD_SCALES: tuple[float, ...] = (10.0, 20.0, 50.0, 100.0, 250.0, 500.0, 1000.0)
GAMMAS: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0)

# Nominal interior box (chord units) for clipping crinkled outer-boundary fringes.
NOMINAL_X_MIN = -2.0
NOMINAL_X_MAX = 4.0
NOMINAL_Y_MIN = -1.5
NOMINAL_Y_MAX = 1.5

# Stage 6 07<->09 nearest-neighbor median spacings & Nyquist/curvature thresholds (chord).
DX_NEAR_WALL = 0.00062
DX_WAKE = 0.0065
DX_FAR_FIELD = 0.0094
LAMBDA_ALIAS_WAKE = 0.013  # 2 * 0.0065
LAMBDA_ALIAS_FAR_FIELD = 0.0188  # 2 * 0.0094
LAMBDA_LE_CURVATURE = 0.04  # half-wavelength <= 0.02 chord

F64 = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_all_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite value at {path}: {obj!r}")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            _assert_all_finite(value, f"{path}.{key}")
        return
    if isinstance(obj, Sequence):
        for idx, value in enumerate(obj):
            _assert_all_finite(value, f"{path}[{idx}]")
        return


def _write_json_atomic(data: Mapping[str, Any], path: Path) -> None:
    _assert_all_finite(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _summarize(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D sequence, got shape {arr.shape}.")
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def compute_fourier_audit(normalizer_path: Path) -> dict[str, Any]:
    """Compute exact physical frequencies, wavelengths, and Nyquist phase shifts."""
    norm = AirfoilNormalizer.load_json(normalizer_path)
    coords_min = np.asarray(norm.coords_min, dtype=np.float64)
    coords_max = np.asarray(norm.coords_max, dtype=np.float64)
    spans = coords_max - coords_min
    if spans.shape != (2,) or np.any(spans <= 0.0):
        raise ValueError(f"Invalid coordinate spans: {spans}")

    embed = ContinuousSincosEmbed(
        dim=128, ndim=2, max_wavelength=10000, dtype=torch.float32
    )
    if embed.omega.device.type != "cpu":
        raise RuntimeError(
            f"Expected CPU omega buffer, got {embed.omega.device.type!r}."
        )
    omega_f32 = embed.omega.detach().cpu().numpy()
    if omega_f32.shape != (32,):
        raise ValueError(f"Expected 32 omega bands, got shape {omega_f32.shape}.")
    omega = omega_f32.astype(np.float64)

    omega_analytic_f64 = 1.0 / (
        10000.0 ** (np.arange(0, 64, 2, dtype=np.float64) / 64.0)
    )
    max_omega_f32_diff = float(np.max(np.abs(omega - omega_analytic_f64)))

    axis_spans = {"x": float(spans[0]), "y": float(spans[1])}
    axis_norm_slopes = {
        "x": float(2.0 / spans[0]),
        "y": float(2.0 / spans[1]),
    }

    sweep_rows: list[dict[str, Any]] = []
    for coord_scale in COORD_SCALES:
        per_axis: dict[str, dict[str, Any]] = {}
        for axis in ("x", "y"):
            span_d = axis_spans[axis]
            k_phys = coord_scale * omega * (2.0 / span_d)
            wavelength = (2.0 * math.pi) / k_phys
            half_wavelength = 0.5 * wavelength
            k_phys_max = float(np.max(k_phys))
            k_phys_min = float(np.min(k_phys))
            per_axis[axis] = {
                "span_chord": span_d,
                "k_phys_min_rad_per_chord": k_phys_min,
                "k_phys_max_rad_per_chord": k_phys_max,
                "lambda_min_chord": float(np.min(wavelength)),
                "lambda_max_chord": float(np.max(wavelength)),
                "half_lambda_min_chord": float(np.min(half_wavelength)),
                "half_lambda_max_chord": float(np.max(half_wavelength)),
                "n_bands_total": int(omega.size),
                "n_bands_aliased_wake_lt_0p013": int(
                    np.count_nonzero(wavelength < LAMBDA_ALIAS_WAKE)
                ),
                "n_bands_aliased_far_field_lt_0p0188": int(
                    np.count_nonzero(wavelength < LAMBDA_ALIAS_FAR_FIELD)
                ),
                "n_bands_le_resolving_le_0p04": int(
                    np.count_nonzero(wavelength <= LAMBDA_LE_CURVATURE)
                ),
                "n_bands_le_unaliased_wake": int(
                    np.count_nonzero(
                        (wavelength >= LAMBDA_ALIAS_WAKE)
                        & (wavelength <= LAMBDA_LE_CURVATURE)
                    )
                ),
                "n_bands_le_unaliased_far_field": int(
                    np.count_nonzero(
                        (wavelength >= LAMBDA_ALIAS_FAR_FIELD)
                        & (wavelength <= LAMBDA_LE_CURVATURE)
                    )
                ),
                "delta_theta_max_near_wall_rad": float(k_phys_max * DX_NEAR_WALL),
                "delta_theta_max_wake_rad": float(k_phys_max * DX_WAKE),
                "delta_theta_max_far_field_rad": float(k_phys_max * DX_FAR_FIELD),
                "k_phys_bands_rad_per_chord": [float(v) for v in k_phys],
                "lambda_bands_chord": [float(v) for v in wavelength],
                "half_lambda_bands_chord": [float(v) for v in half_wavelength],
            }

        row = {
            "coord_scale": float(coord_scale),
            "lambda_min_x": per_axis["x"]["lambda_min_chord"],
            "lambda_max_x": per_axis["x"]["lambda_max_chord"],
            "lambda_min_y": per_axis["y"]["lambda_min_chord"],
            "lambda_max_y": per_axis["y"]["lambda_max_chord"],
            "half_lambda_min_x": per_axis["x"]["half_lambda_min_chord"],
            "half_lambda_min_y": per_axis["y"]["half_lambda_min_chord"],
            "n_bands_aliased_wake_x": per_axis["x"]["n_bands_aliased_wake_lt_0p013"],
            "n_bands_aliased_wake_y": per_axis["y"]["n_bands_aliased_wake_lt_0p013"],
            "n_bands_aliased_far_field_x": per_axis["x"][
                "n_bands_aliased_far_field_lt_0p0188"
            ],
            "n_bands_aliased_far_field_y": per_axis["y"][
                "n_bands_aliased_far_field_lt_0p0188"
            ],
            "n_bands_le_resolving_x": per_axis["x"]["n_bands_le_resolving_le_0p04"],
            "n_bands_le_resolving_y": per_axis["y"]["n_bands_le_resolving_le_0p04"],
            "n_bands_le_unaliased_far_field_x": per_axis["x"][
                "n_bands_le_unaliased_far_field"
            ],
            "n_bands_le_unaliased_far_field_y": per_axis["y"][
                "n_bands_le_unaliased_far_field"
            ],
            "delta_theta_max_near_wall_x_rad": per_axis["x"][
                "delta_theta_max_near_wall_rad"
            ],
            "delta_theta_max_near_wall_y_rad": per_axis["y"][
                "delta_theta_max_near_wall_rad"
            ],
            "delta_theta_max_wake_x_rad": per_axis["x"]["delta_theta_max_wake_rad"],
            "delta_theta_max_wake_y_rad": per_axis["y"]["delta_theta_max_wake_rad"],
            "delta_theta_max_far_field_x_rad": per_axis["x"][
                "delta_theta_max_far_field_rad"
            ],
            "delta_theta_max_far_field_y_rad": per_axis["y"][
                "delta_theta_max_far_field_rad"
            ],
            "per_axis": per_axis,
        }
        sweep_rows.append(row)

    return {
        "normalizer_path": str(normalizer_path.relative_to(ROOT)),
        "normalizer_sha256": _sha256_file(normalizer_path),
        "coords_min": [float(v) for v in coords_min],
        "coords_max": [float(v) for v in coords_max],
        "physical_span_chord": axis_spans,
        "normalization_slope_2_over_L": axis_norm_slopes,
        "embed_config": {
            "class": "ContinuousSincosEmbed",
            "dim": 128,
            "ndim": 2,
            "max_wavelength": 10000,
            "n_bands_per_axis": int(omega.size),
            "padding": int(embed.padding),
            "omega_dtype": str(embed.omega.dtype),
            "omega_values": [float(v) for v in omega],
            "omega_max_abs_diff_f32_vs_f64": max_omega_f32_diff,
        },
        "thresholds_chord": {
            "dx_near_wall": DX_NEAR_WALL,
            "dx_wake": DX_WAKE,
            "dx_far_field": DX_FAR_FIELD,
            "lambda_alias_wake": LAMBDA_ALIAS_WAKE,
            "lambda_alias_far_field": LAMBDA_ALIAS_FAR_FIELD,
            "lambda_le_curvature": LAMBDA_LE_CURVATURE,
        },
        "coord_scale_sweep": sweep_rows,
    }


def _evaluate_weights_on_sample(
    weights: F64,
    active: BoolArray,
    region_masks: Mapping[str, BoolArray],
    on_surface: BoolArray,
    outer_fringe_nominal: BoolArray,
) -> dict[str, float]:
    w_active = weights[active]
    total_w = float(np.sum(w_active))
    if not math.isfinite(total_w) or total_w <= 0.0:
        raise ValueError(f"Invalid total active weight: {total_w}")
    w_norm = np.zeros_like(weights, dtype=np.float64)
    w_norm[active] = w_active / total_w
    w_act_norm = w_norm[active]

    n_active = int(np.count_nonzero(active))
    n_full = int(weights.shape[0])
    kish_neff = float(1.0 / np.sum(w_act_norm * w_act_norm))

    share_nw = float(np.sum(w_norm[region_masks["near_wall"]]))
    share_wk = float(np.sum(w_norm[region_masks["wake"]]))
    share_ff = float(np.sum(w_norm[region_masks["far_field"]]))
    if abs((share_nw + share_wk + share_ff) - 1.0) > 1e-10:
        raise AssertionError(
            f"Regional shares do not sum to 1: {share_nw + share_wk + share_ff}"
        )

    return {
        "n_nodes_active": float(n_active),
        "n_nodes_full": float(n_full),
        "kish_neff": kish_neff,
        "kish_neff_over_n": float(kish_neff / n_active),
        "kish_neff_over_n_full": float(kish_neff / n_full),
        "share_near_wall": share_nw,
        "share_wake": share_wk,
        "share_far_field": share_ff,
        "share_on_surface": float(np.sum(w_norm[on_surface])),
        "share_outer_fringe_nominal": float(np.sum(w_norm[outer_fringe_nominal])),
    }


def _aggregate_scheme_across_cases(
    per_case_by_level: Mapping[str, Sequence[Mapping[str, float]]],
) -> dict[str, Any]:
    metric_keys = (
        "kish_neff",
        "kish_neff_over_n",
        "kish_neff_over_n_full",
        "share_near_wall",
        "share_wake",
        "share_far_field",
        "share_on_surface",
        "share_outer_fringe_nominal",
    )
    by_level: dict[str, dict[str, dict[str, float]]] = {}
    for lvl in LEVELS:
        rows = per_case_by_level[lvl]
        by_level[lvl] = {
            key: _summarize([row[key] for row in rows]) for key in metric_keys
        }

    drift_by_pair: dict[str, dict[str, Any]] = {}
    n_cases = len(per_case_by_level[LEVELS[0]])
    for lvl_a, lvl_b in PAIRS:
        rows_a = per_case_by_level[lvl_a]
        rows_b = per_case_by_level[lvl_b]
        per_case_max_drift: list[float] = []
        per_region_abs_drift: dict[str, list[float]] = {r: [] for r in PHYSICAL_REGIONS}
        per_region_signed_drift: dict[str, list[float]] = {
            r: [] for r in PHYSICAL_REGIONS
        }
        for idx in range(n_cases):
            diffs = []
            for r in PHYSICAL_REGIONS:
                key = f"share_{r}"
                signed = rows_a[idx][key] - rows_b[idx][key]
                abs_d = abs(signed)
                per_region_signed_drift[r].append(signed)
                per_region_abs_drift[r].append(abs_d)
                diffs.append(abs_d)
            per_case_max_drift.append(max(diffs))

        drift_of_medians = max(
            abs(
                by_level[lvl_a][f"share_{r}"]["median"]
                - by_level[lvl_b][f"share_{r}"]["median"]
            )
            for r in PHYSICAL_REGIONS
        )
        drift_by_pair[f"{lvl_a}_vs_{lvl_b}"] = {
            "per_case_max_regional_drift": _summarize(per_case_max_drift),
            "drift_of_case_medians": float(drift_of_medians),
            "per_region_abs_drift": {
                r: _summarize(per_region_abs_drift[r]) for r in PHYSICAL_REGIONS
            },
            "per_region_signed_drift_a_minus_b": {
                r: _summarize(per_region_signed_drift[r]) for r in PHYSICAL_REGIONS
            },
        }

    return {
        "by_level": by_level,
        "cross_mesh_regional_drift": drift_by_pair,
    }


def _power_law_weights(areas: F64, active: BoolArray, gamma: float) -> F64:
    w = np.zeros_like(areas, dtype=np.float64)
    if gamma == 0.0:
        w[active] = 1.0
    else:
        act_areas = areas[active]
        if np.any(act_areas <= 0.0):
            raise ValueError("Active nodal areas must be strictly positive.")
        w[active] = np.power(act_areas, gamma)
    return w


def _region_balanced_weights(
    areas: F64,
    active: BoolArray,
    region_masks: Mapping[str, BoolArray],
    within_gamma: float,
) -> F64:
    """Allocate equal 1/3 mass to each physical region with a_i^within_gamma inside."""
    w = np.zeros_like(areas, dtype=np.float64)
    target_mass = 1.0 / float(len(PHYSICAL_REGIONS))
    for r in PHYSICAL_REGIONS:
        mask = active & region_masks[r]
        if not np.any(mask):
            raise ValueError(f"Region {r!r} has zero active nodes.")
        if within_gamma == 0.0:
            raw = np.ones(int(np.count_nonzero(mask)), dtype=np.float64)
        else:
            raw = np.power(areas[mask], within_gamma)
        w[mask] = target_mass * (raw / float(np.sum(raw)))
    return w


def compute_quadrature_sweep(manifest_path: Path, data_dir: Path) -> dict[str, Any]:
    """Run analytical quadrature weighting sweep on the 16 validation cases only."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    val_entries: list[dict[str, Any]] = manifest["partitions"]["val"]
    if len(val_entries) != 16:
        raise ValueError(f"Expected 16 val cases, got {len(val_entries)}.")
    val_ids = [str(entry["sample_id"]) for entry in val_entries]

    # Preload val cases across (00, 07, 09) once.
    loaded: dict[str, dict[str, dict[str, Any]]] = {lvl: {} for lvl in LEVELS}
    mesh_geometry_by_level: dict[str, list[dict[str, float]]] = {
        lvl: [] for lvl in LEVELS
    }

    for sample_id in val_ids:
        for lvl in LEVELS:
            h5_path = data_dir / sample_id / f"{lvl}.h5"
            sample = load_airfoil_hdf5(h5_path, dtype=np.float64)
            coords = np.asarray(sample.coords, dtype=np.float64)
            areas = nodal_area_weights(coords, sample.connectivity)
            if np.any(areas <= 0.0) or not np.all(np.isfinite(areas)):
                raise ValueError(
                    f"Non-positive or non-finite nodal areas in {sample_id}/{lvl}."
                )
            region_masks = compute_physical_region_masks(coords, sample.sdf)
            on_surface = np.asarray(sample.on_surface[:, 0] > 0.5, dtype=np.bool_)
            if int(np.count_nonzero(on_surface)) != int(
                sample.aero_to_internal.shape[0]
            ):
                raise AssertionError(
                    f"Surface mask count mismatch in {sample_id}/{lvl}."
                )
            x = coords[:, 0]
            y = coords[:, 1]
            inside_nominal = np.asarray(
                (x >= NOMINAL_X_MIN)
                & (x <= NOMINAL_X_MAX)
                & (y >= NOMINAL_Y_MIN)
                & (y <= NOMINAL_Y_MAX),
                dtype=np.bool_,
            )
            outer_fringe_nominal = ~inside_nominal
            loaded[lvl][sample_id] = {
                "areas": areas,
                "region_masks": region_masks,
                "on_surface": on_surface,
                "inside_nominal": inside_nominal,
                "outer_fringe_nominal": outer_fringe_nominal,
            }
            total_area = float(np.sum(areas))
            nominal_area = float(np.sum(areas[inside_nominal]))
            fringe_area = float(np.sum(areas[outer_fringe_nominal]))
            mesh_geometry_by_level[lvl].append(
                {
                    "n_nodes_full": float(coords.shape[0]),
                    "n_nodes_inside_nominal": float(np.count_nonzero(inside_nominal)),
                    "outer_fringe_node_fraction": float(
                        np.mean(outer_fringe_nominal.astype(np.float64))
                    ),
                    "total_area": total_area,
                    "nominal_box_area": nominal_area,
                    "outer_fringe_area": fringe_area,
                    "outer_fringe_area_fraction": fringe_area / total_area,
                    "area_min": float(np.min(areas)),
                    "area_median": float(np.median(areas)),
                    "area_max": float(np.max(areas)),
                    "area_max_over_min": float(np.max(areas) / np.min(areas)),
                    "area_p99_over_p01": float(
                        np.percentile(areas, 99) / np.percentile(areas, 1)
                    ),
                }
            )

    mesh_geometry_summary = {
        lvl: {
            key: _summarize([row[key] for row in mesh_geometry_by_level[lvl]])
            for key in mesh_geometry_by_level[lvl][0]
        }
        for lvl in LEVELS
    }

    supports = ("full_mesh", "nominal_box_clipped")
    gamma_sweep: dict[str, dict[str, Any]] = {}
    reference_schemes: dict[str, dict[str, Any]] = {}

    for support in supports:
        gamma_sweep[support] = {}
        for gamma in GAMMAS:
            per_case_by_level: dict[str, list[dict[str, float]]] = {
                lvl: [] for lvl in LEVELS
            }
            for sample_id in val_ids:
                for lvl in LEVELS:
                    item = loaded[lvl][sample_id]
                    areas: F64 = item["areas"]
                    active: BoolArray = (
                        np.ones(areas.shape[0], dtype=np.bool_)
                        if support == "full_mesh"
                        else item["inside_nominal"]
                    )
                    w = _power_law_weights(areas, active, gamma)
                    per_case_by_level[lvl].append(
                        _evaluate_weights_on_sample(
                            w,
                            active,
                            item["region_masks"],
                            item["on_surface"],
                            item["outer_fringe_nominal"],
                        )
                    )
            gamma_key = f"{gamma:.2f}"
            gamma_sweep[support][gamma_key] = {
                "gamma": float(gamma),
                **_aggregate_scheme_across_cases(per_case_by_level),
            }

        reference_schemes[support] = {}
        for scheme_name, within_gamma in (
            ("region_balanced_uniform_gamma0", 0.0),
            ("region_balanced_sqrt_area_gamma05", 0.5),
            ("region_balanced_area_gamma1", 1.0),
        ):
            per_case_by_level_ref: dict[str, list[dict[str, float]]] = {
                lvl: [] for lvl in LEVELS
            }
            for sample_id in val_ids:
                for lvl in LEVELS:
                    item = loaded[lvl][sample_id]
                    areas_ref: F64 = item["areas"]
                    active_ref: BoolArray = (
                        np.ones(areas_ref.shape[0], dtype=np.bool_)
                        if support == "full_mesh"
                        else item["inside_nominal"]
                    )
                    w_ref = _region_balanced_weights(
                        areas_ref, active_ref, item["region_masks"], within_gamma
                    )
                    per_case_by_level_ref[lvl].append(
                        _evaluate_weights_on_sample(
                            w_ref,
                            active_ref,
                            item["region_masks"],
                            item["on_surface"],
                            item["outer_fringe_nominal"],
                        )
                    )
            reference_schemes[support][scheme_name] = {
                "description": (
                    "Equal 1/3 weight per physical region (near_wall, wake, far_field), "
                    f"with a_i^{within_gamma} within each region."
                ),
                "within_region_gamma": float(within_gamma),
                **_aggregate_scheme_across_cases(per_case_by_level_ref),
            }

    return {
        "manifest_path": str(manifest_path.relative_to(ROOT)),
        "manifest_sha256": _sha256_file(manifest_path),
        "partition": "val",
        "n_cases": len(val_ids),
        "val_sample_ids": val_ids,
        "test_cases_loaded": 0,
        "levels": list(LEVELS),
        "nominal_box_chord": {
            "x_min": NOMINAL_X_MIN,
            "x_max": NOMINAL_X_MAX,
            "y_min": NOMINAL_Y_MIN,
            "y_max": NOMINAL_Y_MAX,
        },
        "gammas": [float(g) for g in GAMMAS],
        "mesh_geometry_summary": mesh_geometry_summary,
        "gamma_sweep": gamma_sweep,
        "reference_schemes": reference_schemes,
    }


def _print_concise_tables(report: Mapping[str, Any]) -> None:
    print("=== 1. Fourier Frequency & Wavelength Audit (ContinuousSincosEmbed) ===")
    fa = report["fourier_audit"]
    span = fa["physical_span_chord"]
    print(f"Physical spans: Lx = {span['x']:.6f} chord, Ly = {span['y']:.6f} chord")
    header = (
        f"{'scale':>6} | {'lam_min_x':>9} {'lam_max_x':>9} | "
        f"{'lam_min_y':>9} {'lam_max_y':>9} | "
        f"{'<0.013(x/y)':>11} {'<0.0188(x/y)':>12} {'<=0.04(x/y)':>11} | "
        f"{'dth_nw(x/y)':>13} {'dth_wk(x/y)':>13} {'dth_ff(x/y)':>13}"
    )
    print(header)
    print("-" * len(header))
    for r in fa["coord_scale_sweep"]:
        print(
            f"{r['coord_scale']:6.0f} | "
            f"{r['lambda_min_x']:9.5f} {r['lambda_max_x']:9.2f} | "
            f"{r['lambda_min_y']:9.5f} {r['lambda_max_y']:9.2f} | "
            f"{r['n_bands_aliased_wake_x']:5d}/{r['n_bands_aliased_wake_y']:<5d} "
            f"{r['n_bands_aliased_far_field_x']:5d}/{r['n_bands_aliased_far_field_y']:<6d} "
            f"{r['n_bands_le_resolving_x']:5d}/{r['n_bands_le_resolving_y']:<5d} | "
            f"{r['delta_theta_max_near_wall_x_rad']:6.3f}/{r['delta_theta_max_near_wall_y_rad']:<6.3f} "
            f"{r['delta_theta_max_wake_x_rad']:6.3f}/{r['delta_theta_max_wake_y_rad']:<6.3f} "
            f"{r['delta_theta_max_far_field_x_rad']:6.3f}/{r['delta_theta_max_far_field_y_rad']:<6.3f}"
        )

    print("\n=== 2. Quadrature Weighting Family Sweep (val n=16, case medians) ===")
    qs = report["quadrature_sweep"]
    for support in ("full_mesh", "nominal_box_clipped"):
        print(f"\n--- Support: {support} ---")
        qheader = (
            f"{'gamma':>5} | {'Neff/N (00/07/09)':>21} | "
            f"{'nw% (00/07/09)':>20} | {'wake% (00/07/09)':>20} | "
            f"{'far% (00/07/09)':>20} | {'surf% (00/07/09)':>20} | "
            f"{'fringe% (00/07/09)':>20} | {'drift00-09(med/m2m)':>19}"
        )
        print(qheader)
        print("-" * len(qheader))
        for gamma_key, entry in qs["gamma_sweep"][support].items():
            bl = entry["by_level"]
            dr = entry["cross_mesh_regional_drift"]["00_vs_09"]
            neff = "/".join(
                f"{bl[lvl]['kish_neff_over_n']['median']:.3f}" for lvl in LEVELS
            )
            nw = "/".join(
                f"{100.0 * bl[lvl]['share_near_wall']['median']:5.2f}" for lvl in LEVELS
            )
            wk = "/".join(
                f"{100.0 * bl[lvl]['share_wake']['median']:5.2f}" for lvl in LEVELS
            )
            ff = "/".join(
                f"{100.0 * bl[lvl]['share_far_field']['median']:5.2f}" for lvl in LEVELS
            )
            sf = "/".join(
                f"{100.0 * bl[lvl]['share_on_surface']['median']:5.3f}"
                for lvl in LEVELS
            )
            fr = "/".join(
                f"{100.0 * bl[lvl]['share_outer_fringe_nominal']['median']:5.2f}"
                for lvl in LEVELS
            )
            d_case = 100.0 * dr["per_case_max_regional_drift"]["median"]
            d_m2m = 100.0 * dr["drift_of_case_medians"]
            print(
                f"{gamma_key:>5} | {neff:>21} | {nw:>20} | {wk:>20} | "
                f"{ff:>20} | {sf:>20} | {fr:>20} | {d_case:6.2f}% / {d_m2m:6.2f}%"
            )


def main() -> None:
    t0 = perf_counter()
    fourier_audit = compute_fourier_audit(NORMALIZER_PATH)
    quadrature_sweep = compute_quadrature_sweep(MANIFEST_PATH, DATA_DIR)
    elapsed_s = perf_counter() - t0

    report: dict[str, Any] = {
        "schema_version": "stage7a-fourier-quadrature-audit-v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": "cpu",
        "cuda_used": False,
        "runtime_seconds": float(elapsed_s),
        "git_provenance": git_provenance(ROOT),
        "fourier_audit": fourier_audit,
        "quadrature_sweep": quadrature_sweep,
    }
    _write_json_atomic(report, OUTPUT_PATH)
    _print_concise_tables(report)
    print(f"\nWrote {OUTPUT_PATH} in {elapsed_s:.2f}s (CPU only).")


if __name__ == "__main__":
    main()
