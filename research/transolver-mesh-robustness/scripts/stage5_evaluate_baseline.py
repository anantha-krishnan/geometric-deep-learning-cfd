"""Stage 5 evaluation and diagnostic plotting for a frozen Stage 4 Transolver baseline.

Evaluates a frozen level-07 Transolver checkpoint across all three mesh levels
(``00``, ``07``, ``09``) for every physical case in the selected split partition
(``val`` or ``test``) while holding conditioning fixed at ``fidelity_raw = 0.7``
and reusing the training-split level-07 normalizer without refitting.
S2 checkpoints are val-only and must match the frozen Stage 3 hashes and exact
16-case validation list before any case data is accessed.

Separates:
    - Metric A: native-mesh accuracy vs each mesh's own CFD reference
    - Metric B: cross-mesh prediction differences on the pinned common domain
    - Metric C: cross-mesh CFD reference differences on the pinned common domain
    - vs_finer_ref_09: each level's prediction vs the level-09 CFD reference
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.download import file_sha256_and_size
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from eval.metrics import (
    PHYSICAL_REGIONS,
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    evaluate_native_accuracy,
    sample_physical_targets,
)
from eval.remapping import (
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
)
from models.transolver import (
    AirfoilTransolver,
    TransolverConfig,
    count_parameters,
)
from physics.dimensionless import (
    RE_METADATA_ABS_TOL,
    RE_PHYSICAL_REL_TOL,
    U_INF_METADATA_ABS_TOL,
    S2DimensionlessNormalizer,
    build_dimensionless_features,
    dimensionless_wind_to_lab,
    reynolds_physical_diagnostics,
    reynolds_physics_provenance,
    validate_sample_reynolds,
)
from physics.quadrature import nodal_area_weights
from physics.se2_features import SE2FeatureNormalizer, build_se2_features
from train.trainer import git_provenance, python_source_sha256_map

_GIB = 1024**3
_DEFAULT_RUN_DIR = ROOT / "artifacts" / "stage4_baseline" / "baseline_lvl07_seed43"
_DEFAULT_MANIFEST = ROOT / "configs" / "stage3_split_manifest.json"
_DEFAULT_PROTOCOL = ROOT / "configs" / "stage3_eval_protocol.json"
_S2_FROZEN_MANIFEST_SHA256 = (
    "413a77aa88acc7434650ada52188b4db433c89bfc75b3360e55f654b9872c995"
)
_S2_FROZEN_PROTOCOL_SHA256 = (
    "f34080eeab260e4225a0f766842d6664266173068b33f481b116b9f1fa23866f"
)

_STRUCTURAL_METRIC_A_KEYS = frozenset(
    {
        "n_nodes",
        "n_surface_nodes",
        "region_near_wall_n_nodes",
        "region_wake_n_nodes",
        "region_far_field_n_nodes",
        "region_near_wall_area",
        "region_wake_area",
        "region_far_field_area",
    }
)

_BC_COMPARE_KEYS: tuple[str, ...] = (
    "volume_rmse",
    "volume_rel_l2",
    "surface_rmse",
    "surface_rel_l2",
    "abs_diff_cd",
    "abs_diff_cl",
    "volume_rmse_ux",
    "volume_rel_l2_ux",
    "volume_rmse_uy",
    "volume_rel_l2_uy",
    "volume_rmse_p",
    "volume_rel_l2_p",
    "surface_rmse_p",
    "surface_rel_l2_p",
    "surface_rmse_wss_x",
    "surface_rel_l2_wss_x",
    "surface_rmse_wss_y",
    "surface_rel_l2_wss_y",
)

_REPRESENTATIVE_RULE = (
    "Sort physical cases in the partition by level-07 volume_weighted_rel_l2 "
    "(tie-breaking by sample_id). Select the case closest to the partition median "
    "and the distinct case closest to the 90th percentile (p90); never cherry-pick "
    "best-case examples."
)


def _read_json_with_sha256(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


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
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _write_csv_atomic(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV to {path}.")
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
        _assert_all_finite(row, f"{path.name}")

    pending = path.with_name(path.name + ".tmp")
    try:
        with pending.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _validate_s2_record_checkpoint(
    run_dir: Path,
    run_record: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
) -> Mapping[str, Any]:
    record_config = run_record.get("config", {})
    checkpoint_config = checkpoint.get("config", {})
    record_meta = run_record.get("manifest_meta")
    if (
        run_record.get("run_id") != run_dir.name
        or run_record.get("status") != "completed"
        or not isinstance(record_config, Mapping)
        or not isinstance(checkpoint_config, Mapping)
        or record_config != checkpoint_config
        or run_record.get("model_config") != checkpoint.get("model_config")
        or run_record.get("best_step") != checkpoint.get("step")
        or record_meta != checkpoint.get("manifest_meta")
        or not isinstance(record_meta, Mapping)
        or not record_config.get("use_dimensionless_physics")
        or not record_config.get("use_se2_features")
        or record_config.get("run_id") != run_dir.name
        or record_meta.get("reynolds_physics") != reynolds_physics_provenance()
        or record_meta.get("python_source_sha256") != python_source_sha256_map(ROOT)
        or not isinstance(run_record.get("s2_normalizer_sha256"), str)
        or run_record.get("s2_normalizer_sha256")
        != checkpoint.get("s2_normalizer_sha256")
    ):
        raise ValueError("S2 run record and checkpoint provenance do not match")
    return record_meta


def _load_s2_normalizer_verified(
    normalizer_path: Path,
    run_record: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
) -> tuple[S2DimensionlessNormalizer, str]:
    return S2DimensionlessNormalizer.load_verified_json(
        normalizer_path,
        [
            run_record.get("s2_normalizer_sha256"),
            checkpoint.get("s2_normalizer_sha256"),
        ],
    )


def _validate_s2_val_scope(
    manifest: Mapping[str, Any],
    protocol: Mapping[str, Any],
    manifest_sha: str,
    protocol_sha: str,
    manifest_meta: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if (
        manifest_sha != _S2_FROZEN_MANIFEST_SHA256
        or protocol_sha != _S2_FROZEN_PROTOCOL_SHA256
        or manifest_meta.get("split_manifest_sha256") != manifest_sha
        or manifest_meta.get("eval_protocol_sha256") != protocol_sha
        or manifest_meta.get("val_cases") != 16
        or protocol.get("splits", {}).get("val_cases") != 16
    ):
        raise ValueError("S2 evaluator manifest/protocol provenance is not frozen")
    val_cases = list(manifest["partitions"]["val"])
    val_ids = [str(case["sample_id"]) for case in val_cases]
    checkpoint_val_ids = checkpoint.get("sample_ids", {}).get("val")
    if len(val_ids) != 16 or len(set(val_ids)) != 16 or checkpoint_val_ids != val_ids:
        raise ValueError("S2 evaluation requires the exact recorded val 16 cases")
    return val_cases


def _validate_s2_file_receipts(
    manifest: Mapping[str, Any],
    val_cases: Sequence[Mapping[str, Any]],
    levels: Sequence[str],
) -> None:
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise TypeError("S2 validation requires frozen HDF5 checksum receipts")
    file_index = {
        str(entry.get("relative_path")): entry
        for entry in entries
        if isinstance(entry, Mapping)
    }
    for case in val_cases:
        sample_id = str(case["sample_id"])
        for level in levels:
            relative = f"datasets/multi-fidelity-airfoil/{sample_id}/{level}.h5"
            receipt = file_index.get(relative)
            if (
                not isinstance(receipt, Mapping)
                or not isinstance(receipt.get("sha256"), str)
                or len(receipt["sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in receipt["sha256"])
                or type(receipt.get("bytes")) is not int
                or receipt["bytes"] <= 0
            ):
                raise ValueError(
                    f"S2 validation requires a valid receipt for {relative}"
                )


def _load_verified_sample(
    dataset_root: Path,
    file_index: Mapping[str, Mapping[str, Any]],
    sample_id: str,
    level: str,
    verify_checksums: bool,
) -> AirfoilSample:
    relative = f"datasets/multi-fidelity-airfoil/{sample_id}/{level}.h5"
    path = dataset_root / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing HDF5 mesh file: {path}")

    expected = file_index.get(relative)
    if verify_checksums and expected is not None:
        actual_sha, actual_bytes = file_sha256_and_size(path)
        if (actual_sha, actual_bytes) != (expected["sha256"], expected["bytes"]):
            raise ValueError(f"Checksum/size mismatch against manifest for {path}")

    sample = load_airfoil_hdf5(path)
    if sample.sample_id != sample_id or sample.fidelity_id != level:
        raise ValueError(
            f"Unexpected sample metadata in {path}: "
            f"got ({sample.sample_id}, {sample.fidelity_id}), expected ({sample_id}, {level})."
        )
    if expected is not None and len(sample.coords) != int(expected["n_nodes"]):
        raise ValueError(
            f"Node count mismatch in {path}: got {len(sample.coords)}, "
            f"expected {expected['n_nodes']}."
        )
    return sample


@torch.no_grad()
def predict_physical_fields(
    model: AirfoilTransolver,
    sample: AirfoilSample,
    normalizer: AirfoilNormalizer | SE2FeatureNormalizer | S2DimensionlessNormalizer,
    fixed_fidelity: float,
    device: torch.device,
    autocast_bf16: bool,
    *,
    quadrature_sdf_beta: float = 0.0,
    quadrature_sdf_delta: float = 1e-4,
) -> NDArray[np.float64]:
    """Run full-mesh inference with frozen conditioning and return physical fields ``(N, 5)``."""
    if isinstance(normalizer, S2DimensionlessNormalizer):
        s2_raw = build_dimensionless_features(
            sample,
            r_anchor_delta=normalizer.r_anchor_delta,
            sdf_delta=normalizer.sdf_delta,
        )
        coords = sample.coords.astype(np.float32)
        features = normalizer.normalize_features(s2_raw)
        rot = None
    elif isinstance(normalizer, SE2FeatureNormalizer):
        se2_raw, rot = build_se2_features(
            sample,
            r_anchor_delta=normalizer.r_anchor_delta,
            sdf_delta=normalizer.sdf_delta,
        )
        coords = sample.coords.astype(np.float32)  # S1 does not embed lab coordinates.
        features = normalizer.normalize_features(se2_raw)
    else:
        coords, features, _ = normalizer.normalize_sample(sample)
        rot = None
    coords_t = torch.from_numpy(coords).unsqueeze(0).to(device)
    features_t = torch.from_numpy(features).unsqueeze(0).to(device)
    mask_t = torch.ones((1, coords.shape[0]), dtype=torch.bool, device=device)
    fidelity_t = torch.tensor([[fixed_fidelity]], dtype=torch.float32, device=device)

    model_kwargs = {}
    if getattr(model.config, "use_area_quadrature", False):
        raw = nodal_area_weights(sample.coords, sample.connectivity)
        if quadrature_sdf_beta > 0.0:
            sdf = np.asarray(sample.sdf, dtype=np.float64).reshape(-1)
            raw = raw * np.power(
                np.maximum(sdf, 0.0) + quadrature_sdf_delta, -quadrature_sdf_beta
            )
        total = raw.sum()
        if not np.isfinite(raw).all() or not np.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"Invalid nodal area weights for {sample.sample_id}/{sample.fidelity_id}."
            )
        w_norm = (raw / total).astype(np.float32)
        model_kwargs["node_weights"] = torch.from_numpy(w_norm).unsqueeze(0).to(device)

    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=autocast_bf16 and device.type == "cuda",
    ):
        pred_norm_t: torch.Tensor = model(
            coords_t, features_t, mask_t, fidelity_t, **model_kwargs
        )

    if isinstance(normalizer, S2DimensionlessNormalizer):
        pred_dimensionless = normalizer.denormalize_targets_np(
            pred_norm_t[0].detach().to(dtype=torch.float32, device="cpu").numpy()
        )
        pred_phys = dimensionless_wind_to_lab(sample, pred_dimensionless)
    elif isinstance(normalizer, SE2FeatureNormalizer):
        assert rot is not None
        rot_tensor = torch.from_numpy(rot).to(device)
        pred_phys = (
            normalizer.denormalize_and_rotate_targets_to_lab(
                pred_norm_t[0].float(), rot_tensor
            )
            .cpu()
            .numpy()
        )
    else:
        pred_norm = (
            pred_norm_t[0].detach().to(dtype=torch.float32, device="cpu").numpy()
        )
        pred_phys = normalizer.denormalize_targets_np(pred_norm)
    if not np.all(np.isfinite(pred_phys)):
        raise FloatingPointError(
            f"Non-finite predictions for sample {sample.sample_id} level {sample.fidelity_id}."
        )
    return np.asarray(pred_phys, dtype=np.float64)


def _compute_paired_metric_a_changes(
    rows_target: Sequence[Mapping[str, Any]],
    rows_ref_07: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute paired case-level differences ``target_level - level_07`` and aggregate."""
    ref_by_id = {str(row["sample_id"]): row for row in rows_ref_07}
    delta_rows: list[dict[str, float]] = []

    for row in rows_target:
        sid = str(row["sample_id"])
        ref = ref_by_id[sid]
        delta: dict[str, float] = {}
        for key, val in row.items():
            if key in _STRUCTURAL_METRIC_A_KEYS or isinstance(val, bool):
                continue
            if isinstance(val, (int, float, np.integer, np.floating)):
                ref_val = ref.get(key)
                if isinstance(
                    ref_val, (int, float, np.integer, np.floating)
                ) and not isinstance(ref_val, bool):
                    delta[key] = float(val) - float(ref_val)
        delta_rows.append(delta)

    summary = aggregate_case_metrics(delta_rows)
    for key, stats in summary.items():
        if any(tok in key for tok in ("rmse", "rel_l2", "abs_err")):
            vals = [row[key] for row in delta_rows if key in row]
            stats["fraction_degraded"] = float(
                np.mean(np.asarray(vals, dtype=np.float64) > 0.0)
            )
    return summary


def _compute_paired_b_minus_c(
    rows_b: Sequence[Mapping[str, Any]],
    rows_c: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]]:
    """Compute paired case-level excess cross-mesh discrepancy ``Metric B - Metric C``."""
    c_by_id = {str(row["sample_id_a"]): row for row in rows_c}
    diff_rows: list[dict[str, float]] = []
    for row_b in rows_b:
        sid = str(row_b["sample_id_a"])
        row_c = c_by_id[sid]
        diff_rows.append(
            {key: float(row_b[key]) - float(row_c[key]) for key in _BC_COMPARE_KEYS}
        )
    summary = aggregate_case_metrics(diff_rows)
    for key, stats in summary.items():
        vals = [row[key] for row in diff_rows]
        stats["fraction_exceeding_cfd"] = float(
            np.mean(np.asarray(vals, dtype=np.float64) > 0.0)
        )
    return summary


def select_representative_cases(
    metric_a_07_rows: Sequence[Mapping[str, Any]],
    case_meta_by_id: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically pick the median and p90 cases by level-07 volume_weighted_rel_l2."""
    if not metric_a_07_rows:
        raise ValueError("Cannot select representative cases from empty Metric A rows.")

    ranked = sorted(
        (
            (float(row["volume_weighted_rel_l2"]), str(row["sample_id"]))
            for row in metric_a_07_rows
        ),
        key=lambda item: (item[0], item[1]),
    )
    values = np.asarray([val for val, _ in ranked], dtype=np.float64)
    rank_lookup = {sid: idx + 1 for idx, (_, sid) in enumerate(ranked)}

    median_target = float(np.median(values))
    p90_target = float(np.percentile(values, 90.0))

    median_item = min(
        ranked,
        key=lambda item: (abs(item[0] - median_target), item[0], item[1]),
    )
    selected_specs: list[tuple[str, float, tuple[float, str]]] = [
        ("median", median_target, median_item)
    ]

    if len(ranked) >= 2:
        remaining = [item for item in ranked if item[1] != median_item[1]]
        p90_item = min(
            remaining,
            key=lambda item: (abs(item[0] - p90_target), -item[0], item[1]),
        )
        selected_specs.append(("p90", p90_target, p90_item))

    out: list[dict[str, Any]] = []
    for role, target_val, (actual_val, sid) in selected_specs:
        meta = case_meta_by_id[sid]
        out.append(
            {
                "role": role,
                "sample_id": sid,
                "case_id": str(meta.get("case_id", sid)),
                "naca_code": str(meta.get("naca_code", "")),
                "naca_family": str(meta.get("naca_family", "")),
                "aoa_deg": float(meta.get("aoa_deg", 0.0)),
                "reynolds": float(meta.get("reynolds", 0.0)),
                "level_07_volume_weighted_rel_l2": actual_val,
                "target_percentile_value": target_val,
                "rank_ascending": int(rank_lookup[sid]),
                "n_cases": len(ranked),
            }
        )
    return out


def _plot_metric_abc_overview(
    metric_a: Mapping[str, Mapping[str, Mapping[str, float]]],
    metric_b: Mapping[str, Mapping[str, Mapping[str, float]]],
    metric_c: Mapping[str, Mapping[str, Mapping[str, float]]],
    out_path: Path,
    run_id: str,
    partition: str,
    n_cases: int,
) -> None:
    """Plot grouped Metric A, Metric B, and Metric C overview for primary metrics."""
    panels = (
        ("Volume Rel L2", "volume_weighted_rel_l2", "volume_rel_l2", "Relative L2"),
        ("Surface Rel L2", "surface_weighted_rel_l2", "surface_rel_l2", "Relative L2"),
        ("|Delta Cd|", "abs_err_cd_vs_of", "abs_diff_cd", "|Delta Cd|"),
        ("|Delta Cl|", "abs_err_cl_vs_of", "abs_diff_cl", "|Delta Cl|"),
    )
    levels = ("00", "07", "09")
    pairs = ("00_vs_07", "07_vs_09", "00_vs_09")

    x_positions = np.array([0.0, 1.0, 2.0, 3.6, 4.6, 5.6, 7.2, 8.2, 9.2])
    x_labels = [
        "A: 00",
        "A: 07\n(train)",
        "A: 09",
        "B:\n00-07",
        "B:\n07-09",
        "B:\n00-09",
        "C:\n00-07",
        "C:\n07-09",
        "C:\n00-09",
    ]
    colors = [
        "#3b82f6",
        "#1d4ed8",
        "#60a5fa",
        "#f97316",
        "#ea580c",
        "#fb923c",
        "#14b8a6",
        "#0f766e",
        "#5eead4",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), dpi=180)
    for ax, (title, key_a, key_bc, ylabel) in zip(axes.ravel(), panels, strict=True):
        stats_list = [
            *(metric_a[lvl][key_a] for lvl in levels),
            *(metric_b[pair][key_bc] for pair in pairs),
            *(metric_c[pair][key_bc] for pair in pairs),
        ]
        medians = np.array([s["median"] for s in stats_list], dtype=np.float64)
        means = np.array([s["mean"] for s in stats_list], dtype=np.float64)
        p10s = np.array([s["p10"] for s in stats_list], dtype=np.float64)
        p90s = np.array([s["p90"] for s in stats_list], dtype=np.float64)
        lower_err = np.maximum(medians - p10s, 0.0)
        upper_err = np.maximum(p90s - medians, 0.0)

        bars = ax.bar(
            x_positions,
            medians,
            width=0.72,
            color=colors,
            edgecolor="#1f2937",
            linewidth=0.7,
            alpha=0.9,
            zorder=3,
        )
        ax.errorbar(
            x_positions,
            medians,
            yerr=np.vstack((lower_err, upper_err)),
            fmt="none",
            ecolor="#111827",
            elinewidth=1.1,
            capsize=3.0,
            zorder=4,
        )
        ax.scatter(
            x_positions,
            means,
            marker="D",
            s=28,
            color="#111827",
            facecolor="white",
            linewidth=1.2,
            zorder=5,
            label="Mean",
        )

        ax.axvline(2.8, color="#6b7280", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.axvline(6.4, color="#6b7280", linestyle="--", linewidth=0.9, alpha=0.7)

        ymax = float(np.max(np.concatenate((p90s, means, medians))))
        ymax = max(ymax, 1e-6)
        ax.set_ylim(0.0, ymax * 1.24)
        for bar, med, hi in zip(bars, medians, np.maximum(p90s, means), strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                hi + ymax * 0.025,
                f"{med:.3g}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#111827",
            )

        ax.text(
            1.0,
            ymax * 1.16,
            "Metric A\n(Native vs CFD)",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#1e3a8a",
        )
        ax.text(
            4.6,
            ymax * 1.16,
            "Metric B\n(Pred Cross-Mesh)",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#9a3412",
        )
        ax.text(
            8.2,
            ymax * 1.16,
            "Metric C\n(CFD Ref Floor)",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color="#115e59",
        )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, fontsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    fig.suptitle(
        f"Stage 5 Overview: Metrics A, B, and C | {run_id} | partition={partition} (n={n_cases})\n"
        "Bars = case median, whiskers = [p10, p90], open diamonds = case mean; "
        "Metric A loads vs OpenFOAM",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_region_breakdown(
    metric_a_by_level: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
    run_id: str,
    partition: str,
    n_cases: int,
) -> None:
    """Plot box + strip + paired trajectories of Metric A volume rel L2 by physical region."""
    region_titles = {
        "near_wall": "Near-wall (sdf <= 0.05)",
        "wake": "Wake (x >= 1, |y| <= 0.5, sdf > 0.05)",
        "far_field": "Far-field (remaining domain)",
    }
    levels = ("00", "07", "09")
    level_labels = ["00\n(coarse)", "07\n(train)", "09\n(finer)"]
    level_colors = ["#60a5fa", "#2563eb", "#93c5fd"]

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), dpi=180)

    for ax, region in zip(axes, PHYSICAL_REGIONS, strict=True):
        key = f"region_{region}_weighted_rel_l2"
        series = [
            np.asarray(
                [float(row[key]) for row in metric_a_by_level[lvl]], dtype=np.float64
            )
            for lvl in levels
        ]

        # Paired per-case trajectories across (00, 07, 09).
        n_pts = len(series[0])
        for idx in range(n_pts):
            ax.plot(
                [0, 1, 2],
                [series[0][idx], series[1][idx], series[2][idx]],
                color="#9ca3af",
                linewidth=0.8,
                alpha=0.45,
                zorder=1,
            )

        bp = ax.boxplot(
            series,
            positions=[0, 1, 2],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            tick_labels=level_labels,
            medianprops={"color": "#111827", "linewidth": 1.8},
            whiskerprops={"color": "#374151", "linewidth": 1.1},
            capprops={"color": "#374151", "linewidth": 1.1},
            boxprops={"edgecolor": "#1f2937", "linewidth": 1.0},
            zorder=2,
        )
        for patch, color in zip(bp["boxes"], level_colors, strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        ymax = float(np.max(np.concatenate(series)))
        ymax = max(ymax, 1e-6)
        ax.set_ylim(0.0, ymax * 1.18)

        for pos, vals, color in zip([0, 1, 2], series, level_colors, strict=True):
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(
                np.full(len(vals), float(pos)) + jitter,
                vals,
                s=26,
                color=color,
                edgecolor="#111827",
                linewidth=0.6,
                alpha=0.9,
                zorder=3,
            )
            med = float(np.median(vals))
            ax.text(
                pos,
                float(np.max(vals)) + ymax * 0.03,
                f"med={med:.3g}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#111827",
            )

        ax.set_title(region_titles[region], fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Area-weighted Volume Rel L2", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    fig.suptitle(
        f"Metric A Physical-Region Breakdown | {run_id} | partition={partition} (n={n_cases})\n"
        "Fixed chord-scaled regions; gray lines connect the same physical case across (00, 07, 09)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_representative_fields_and_surface(
    rep_cases: Sequence[Mapping[str, Any]],
    dataset_root: Path,
    file_index: Mapping[str, Mapping[str, Any]],
    verify_checksums: bool,
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer | SE2FeatureNormalizer | S2DimensionlessNormalizer,
    fixed_fidelity: float,
    device: torch.device,
    autocast_bf16: bool,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    nx: int,
    ny: int,
    n_surf_grid: int,
    out_path: Path,
    run_id: str,
    partition: str,
    *,
    quadrature_sdf_beta: float,
    quadrature_sdf_delta: float,
) -> None:
    """Plot shared-colorbar u_x fields, |error| maps, and surface p(s)/wss_x(s) curves."""
    levels = ("00", "07", "09")
    xs = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float64)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="xy")
    grid_xy = np.column_stack((gx.ravel(), gy.ravel()))

    zoom_x = (max(x_bounds[0], -0.5), min(x_bounds[1], 2.5))
    zoom_y = (max(y_bounds[0], -0.8), min(y_bounds[1], 0.8))
    if zoom_x[1] <= zoom_x[0]:
        zoom_x = x_bounds
    if zoom_y[1] <= zoom_y[0]:
        zoom_y = y_bounds

    n_cases_plot = len(rep_cases)
    fig = plt.figure(figsize=(19.0, 6.8 * n_cases_plot + 0.9), dpi=180)
    outer = GridSpec(
        n_cases_plot,
        1,
        figure=fig,
        hspace=0.32,
        top=0.92 if n_cases_plot > 1 else 0.87,
        bottom=0.05,
        left=0.045,
        right=0.975,
    )

    s_grid = np.linspace(0.0, 1.0, n_surf_grid, endpoint=False, dtype=np.float64)
    level_colors = {"00": "#2563eb", "07": "#d97706", "09": "#059669"}

    for case_idx, case_info in enumerate(rep_cases):
        sid = str(case_info["sample_id"])
        samples: dict[str, AirfoilSample] = {}
        preds: dict[str, NDArray[np.float64]] = {}
        gts: dict[str, NDArray[np.float64]] = {}

        for lvl in levels:
            smp = _load_verified_sample(
                dataset_root, file_index, sid, lvl, verify_checksums
            )
            samples[lvl] = smp
            preds[lvl] = predict_physical_fields(
                model,
                smp,
                normalizer,
                fixed_fidelity,
                device,
                autocast_bf16,
                quadrature_sdf_beta=quadrature_sdf_beta,
                quadrature_sdf_delta=quadrature_sdf_delta,
            )
            gts[lvl] = sample_physical_targets(smp)

        # Interpolate u_x onto common volume grid for shared-colorbar panels.
        cfd_ux_2d: dict[str, NDArray[np.float64]] = {}
        pred_ux_2d: dict[str, NDArray[np.float64]] = {}
        err_ux_2d: dict[str, NDArray[np.float64]] = {}
        for lvl in levels:
            smp = samples[lvl]
            gt_g, gt_v = interpolate_volume_to_grid(
                smp.coords, smp.connectivity, gts[lvl][:, :1], grid_xy
            )
            pr_g, pr_v = interpolate_volume_to_grid(
                smp.coords, smp.connectivity, preds[lvl][:, :1], grid_xy
            )
            valid = gt_v & pr_v
            gt_arr = np.where(valid, gt_g[:, 0], np.nan).reshape(ny, nx)
            pr_arr = np.where(valid, pr_g[:, 0], np.nan).reshape(ny, nx)
            cfd_ux_2d[lvl] = gt_arr
            pred_ux_2d[lvl] = pr_arr
            err_ux_2d[lvl] = np.abs(pr_arr - gt_arr)

        all_fields = np.concatenate(
            [
                cfd_ux_2d["07"][np.isfinite(cfd_ux_2d["07"])],
                *(pred_ux_2d[lvl][np.isfinite(pred_ux_2d[lvl])] for lvl in levels),
            ]
        )
        vmin_u = float(np.percentile(all_fields, 1.0))
        vmax_u = float(np.percentile(all_fields, 99.0))
        if vmax_u <= vmin_u + 1e-9:
            vmin_u, vmax_u = float(np.min(all_fields)), float(np.max(all_fields))
            if vmax_u <= vmin_u + 1e-9:
                vmax_u = vmin_u + 1.0

        all_errs = np.concatenate(
            [err_ux_2d[lvl][np.isfinite(err_ux_2d[lvl])] for lvl in levels]
        )
        vmax_err = float(np.percentile(all_errs, 99.0))
        if vmax_err <= 1e-9:
            vmax_err = max(float(np.max(all_errs)), 1e-6)

        # Interpolate surface p(s) and wss_x(s) onto uniform arc-length grid.
        cfd_surf: dict[str, NDArray[np.float64]] = {}
        pred_surf: dict[str, NDArray[np.float64]] = {}
        for lvl in levels:
            smp = samples[lvl]
            a2i = np.asarray(smp.aero_to_internal, dtype=np.int64)
            surf_coords = smp.coords[a2i]
            cfd_surf[lvl] = interpolate_surface_to_arc_grid(
                surf_coords,
                smp.aero_line_connectivity,
                gts[lvl][a2i, 2:5],
                n_grid=n_surf_grid,
            )
            pred_surf[lvl] = interpolate_surface_to_arc_grid(
                surf_coords,
                smp.aero_line_connectivity,
                preds[lvl][a2i, 2:5],
                n_grid=n_surf_grid,
            )

        case_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[case_idx], hspace=0.30, height_ratios=[1.0, 1.05]
        )
        row_fields = GridSpecFromSubplotSpec(
            1,
            5,
            subplot_spec=case_gs[0],
            wspace=0.14,
            width_ratios=[1.0, 1.0, 1.0, 1.0, 0.055],
        )
        row_bottom = GridSpecFromSubplotSpec(
            1,
            6,
            subplot_spec=case_gs[1],
            wspace=0.22,
            width_ratios=[1.0, 1.0, 1.0, 0.055, 1.25, 1.25],
        )

        field_panels = (
            ("CFD u_x (lvl 07)", cfd_ux_2d["07"]),
            ("Pred u_x (lvl 00)", pred_ux_2d["00"]),
            ("Pred u_x (lvl 07)", pred_ux_2d["07"]),
            ("Pred u_x (lvl 09)", pred_ux_2d["09"]),
        )
        pcm_field = None
        for col_idx, (panel_title, arr_2d) in enumerate(field_panels):
            ax = fig.add_subplot(row_fields[0, col_idx])
            ax.set_facecolor("#e5e7eb")
            pcm_field = ax.pcolormesh(
                gx,
                gy,
                arr_2d,
                cmap="viridis",
                vmin=vmin_u,
                vmax=vmax_u,
                shading="auto",
            )
            ax.set_xlim(zoom_x)
            ax.set_ylim(zoom_y)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(panel_title, fontsize=9.5, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel("y / c", fontsize=8.5)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7.5)
            if col_idx == 0:
                role_label = str(case_info["role"]).upper()
                ax.text(
                    0.0,
                    1.19,
                    (
                        f"[{role_label} CASE] sample={sid} | NACA {case_info['naca_code']} | "
                        f"AoA={case_info['aoa_deg']:.2f} deg | Re={case_info['reynolds']:.2e} | "
                        f"lvl-07 vol rel L2={case_info['level_07_volume_weighted_rel_l2']:.4f} "
                        f"(rank {case_info['rank_ascending']}/{case_info['n_cases']})"
                    ),
                    transform=ax.transAxes,
                    fontsize=10.0,
                    fontweight="bold",
                    color="#111827",
                )
        if pcm_field is not None:
            cax_f = fig.add_subplot(row_fields[0, 4])
            cb_f = fig.colorbar(pcm_field, cax=cax_f)
            cb_f.set_label("u_x [m/s]", fontsize=8.5)
            cb_f.ax.tick_params(labelsize=7.5)

        pcm_err = None
        for col_idx, lvl in enumerate(levels):
            ax = fig.add_subplot(row_bottom[0, col_idx])
            ax.set_facecolor("#e5e7eb")
            pcm_err = ax.pcolormesh(
                gx,
                gy,
                err_ux_2d[lvl],
                cmap="magma",
                vmin=0.0,
                vmax=vmax_err,
                shading="auto",
            )
            ax.set_xlim(zoom_x)
            ax.set_ylim(zoom_y)
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(
                f"|Pred - CFD| u_x (lvl {lvl})", fontsize=9.5, fontweight="bold"
            )
            ax.set_xlabel("x / c", fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel("y / c", fontsize=8.5)
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=7.5)
        if pcm_err is not None:
            cax_e = fig.add_subplot(row_bottom[0, 3])
            cb_e = fig.colorbar(pcm_err, cax=cax_e)
            cb_e.set_label("|Err u_x| [m/s]", fontsize=8.5)
            cb_e.ax.tick_params(labelsize=7.5)

        # Surface p(s) and wss_x(s) curves across (00, 07, 09).
        surf_specs = (
            (4, 0, "Surface p(s) [m^2/s^2]", "p"),
            (5, 1, "Surface wss_x(s) [m^2/s^2]", "wss_x"),
        )
        for col_idx, ch_idx, title, ylabel in surf_specs:
            ax = fig.add_subplot(row_bottom[0, col_idx])
            for lvl in levels:
                ax.plot(
                    s_grid,
                    cfd_surf[lvl][:, ch_idx],
                    linestyle="--",
                    linewidth=1.1,
                    color=level_colors[lvl],
                    alpha=0.75,
                    label=f"CFD {lvl}",
                )
                ax.plot(
                    s_grid,
                    pred_surf[lvl][:, ch_idx],
                    linestyle="-",
                    linewidth=1.4,
                    color=level_colors[lvl],
                    alpha=0.95,
                    label=f"Pred {lvl}",
                )
            ax.set_title(title, fontsize=9.5, fontweight="bold")
            ax.set_xlabel(
                "Normalized arc length s (TE -> upper -> LE -> lower -> TE)",
                fontsize=8.0,
            )
            ax.set_ylabel(ylabel, fontsize=8.5)
            ax.set_xlim(0.0, 1.0)
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.tick_params(labelsize=7.5)
            if col_idx == 4:
                ax.legend(ncol=3, fontsize=7.0, loc="best", framealpha=0.85)

    fig.suptitle(
        f"Representative Cases (Deterministic Median & P90 by lvl-07 Volume Rel L2) | "
        f"{run_id} | partition={partition}",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_load_scatter(
    metric_a_by_level: Mapping[str, Sequence[Mapping[str, Any]]],
    out_path: Path,
    run_id: str,
    partition: str,
    n_cases: int,
) -> None:
    """Plot predicted vs OpenFOAM Cd and Cl scatter across levels (00, 07, 09)."""
    levels = ("00", "07", "09")
    styles = {
        "00": {"color": "#2563eb", "marker": "o", "label": "lvl 00 (coarse)"},
        "07": {"color": "#d97706", "marker": "s", "label": "lvl 07 (train)"},
        "09": {"color": "#059669", "marker": "^", "label": "lvl 09 (finer)"},
    }
    load_specs = (
        ("Cd (Drag Coefficient)", "cd_of", "cd_pred", "abs_err_cd_vs_of"),
        ("Cl (Lift Coefficient)", "cl_of", "cl_pred", "abs_err_cl_vs_of"),
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=180)
    for ax, (title, ref_key, pred_key, err_key) in zip(axes, load_specs, strict=True):
        all_vals: list[float] = []
        for lvl in levels:
            rows = metric_a_by_level[lvl]
            x = np.asarray([float(r[ref_key]) for r in rows], dtype=np.float64)
            y = np.asarray([float(r[pred_key]) for r in rows], dtype=np.float64)
            med_err = float(np.median([float(r[err_key]) for r in rows]))
            all_vals.extend(x.tolist())
            all_vals.extend(y.tolist())
            st = styles[lvl]
            ax.scatter(
                x,
                y,
                s=42,
                color=st["color"],
                marker=st["marker"],
                edgecolor="#111827",
                linewidth=0.5,
                alpha=0.85,
                label=f"{st['label']} (med |err|={med_err:.3g})",
                zorder=3,
            )

        lo = float(np.min(all_vals))
        hi = float(np.max(all_vals))
        span = max(hi - lo, 1e-4)
        pad = 0.08 * span
        lims = (lo - pad, hi + pad)
        ax.plot(
            lims,
            lims,
            linestyle="--",
            color="#374151",
            linewidth=1.1,
            label="y = x",
            zorder=2,
        )
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.set_xlabel("OpenFOAM Reference", fontsize=9.5)
        ax.set_ylabel("Predicted (Native Surface Integration)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5, zorder=0)
        ax.legend(fontsize=8.3, loc="upper left", framealpha=0.9)

    fig.suptitle(
        f"Integrated Aerodynamic Loads vs OpenFOAM | {run_id} | partition={partition} (n={n_cases})",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_stage5_evaluation(
    run_dir: Path,
    partition: str = "val",
    out_dir: Path | None = None,
    device: str = "cuda",
    use_bf16: bool = True,
    manifest_path: Path = _DEFAULT_MANIFEST,
    protocol_path: Path = _DEFAULT_PROTOCOL,
    dataset_root: Path = ROOT,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    """Execute Stage 5 evaluation and return the persisted summary dictionary."""
    if partition not in ("val", "test"):
        raise ValueError(f"partition must be 'val' or 'test', got {partition!r}.")

    started = perf_counter()
    timestamp_utc = datetime.now(UTC).isoformat()

    run_dir = run_dir.resolve()
    checkpoint_path = run_dir / "best_checkpoint.pt"
    run_record_path = run_dir / "run_record.json"
    for req_path in (checkpoint_path, run_record_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"Missing required Stage 4 artifact: {req_path}")
    run_record = json.loads(run_record_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    run_id = str(run_record.get("run_id") or run_dir.name)
    record_config = run_record.get("config", {})
    checkpoint_config = checkpoint.get("config", {})
    s2_flag = (
        isinstance(record_config, Mapping)
        and bool(record_config.get("use_dimensionless_physics"))
    ) or (
        isinstance(checkpoint_config, Mapping)
        and bool(checkpoint_config.get("use_dimensionless_physics"))
    )
    s2_manifest_meta = None
    if s2_flag:
        s2_manifest_meta = _validate_s2_record_checkpoint(
            run_dir, run_record, checkpoint
        )
        if partition != "val":
            raise ValueError(
                "S2 checkpoints are val-only; test evaluation is prohibited"
            )
        if not verify_checksums:
            raise ValueError("S2 validation requires checksum verification")
        requested_device = torch.device(device)
        if requested_device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "S2 validation requested CUDA but CUDA is unavailable"
                )
            if not use_bf16 or not torch.cuda.is_bf16_supported(
                including_emulation=False
            ):
                raise RuntimeError("S2 validation requires native CUDA bf16")

    manifest, manifest_sha = _read_json_with_sha256(manifest_path)
    protocol, protocol_sha = _read_json_with_sha256(protocol_path)

    levels = tuple(str(lv) for lv in protocol["mesh_levels"]["triplet"])
    if levels != ("00", "07", "09"):
        raise ValueError(f"Expected triplet ('00', '07', '09'), got {levels}.")
    pairs = tuple(
        (str(a), str(b)) for a, b in protocol["mesh_levels"]["cross_mesh_pairs"]
    )
    if pairs != (("00", "07"), ("07", "09"), ("00", "09")):
        raise ValueError(f"Unexpected cross-mesh pairs in protocol: {pairs}.")

    cond_cfg = protocol["conditioning"]
    if cond_cfg["strategy"] != "fixed_at_training_level":
        raise ValueError(
            f"Unsupported conditioning strategy: {cond_cfg['strategy']!r}."
        )
    fixed_fidelity = float(cond_cfg["fixed_fidelity_raw"])
    if not math.isclose(fixed_fidelity, 0.7, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Expected fixed_fidelity_raw == 0.7, got {fixed_fidelity}.")

    vol_cfg = protocol["common_domain"]["volume_grid"]
    x_bounds = (float(vol_cfg["x_bounds"][0]), float(vol_cfg["x_bounds"][1]))
    y_bounds = (float(vol_cfg["y_bounds"][0]), float(vol_cfg["y_bounds"][1]))
    nx = int(vol_cfg["nx"])
    ny = int(vol_cfg["ny"])
    n_surf_grid = int(protocol["common_domain"]["surface_arc_grid"]["n_grid"])
    grid_xy, grid_cell_area = make_common_volume_grid(
        x_bounds=x_bounds, y_bounds=y_bounds, nx=nx, ny=ny
    )

    resolved_out_dir = (
        out_dir.resolve()
        if out_dir is not None
        else (ROOT / "artifacts" / "stage5_eval" / run_id / partition).resolve()
    )
    if s2_flag and resolved_out_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite S2 evaluation outputs: {resolved_out_dir}"
        )

    training_config = {**run_record.get("config", {}), **checkpoint.get("config", {})}
    quadrature_sdf_beta = float(training_config.get("quadrature_sdf_beta", 0.0))
    quadrature_sdf_delta = float(training_config.get("quadrature_sdf_delta", 1e-4))
    use_dimensionless_physics = bool(
        training_config.get("use_dimensionless_physics", False)
    )
    # Stage 4 checkpoints without quadrature keys use the unweighted config defaults.
    model_config = TransolverConfig(**checkpoint["model_config"])
    use_se2_features = bool(model_config.use_se2_features)
    if use_dimensionless_physics and not use_se2_features:
        raise ValueError("S2 checkpoint must also use the frozen SE(2) features")
    normalizer_filename = (
        "s2_normalizer.json"
        if use_dimensionless_physics
        else "se2_normalizer.json"
        if use_se2_features
        else "normalizer.json"
    )
    normalizer_path = run_dir / normalizer_filename
    if not normalizer_path.is_file():
        raise FileNotFoundError(f"Missing required Stage 4 artifact: {normalizer_path}")
    if s2_flag:
        if s2_manifest_meta is None:
            raise ValueError("S2 evaluation requires run-record provenance")
        partition_cases = _validate_s2_val_scope(
            manifest,
            protocol,
            manifest_sha,
            protocol_sha,
            s2_manifest_meta,
            checkpoint,
        )
        _validate_s2_file_receipts(manifest, partition_cases, levels)
    # Load frozen train-level-07 statistics without refitting.
    if use_dimensionless_physics:
        normalizer, normalizer_sha256 = _load_s2_normalizer_verified(
            normalizer_path, run_record, checkpoint
        )
    elif use_se2_features:
        normalizer = SE2FeatureNormalizer.load_json(normalizer_path)
    else:
        normalizer = AirfoilNormalizer.load_json(normalizer_path)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)
    model = AirfoilTransolver(model_config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    torch_device = torch.device(device)
    on_cuda = torch_device.type == "cuda"
    if on_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested (--device cuda) but torch.cuda.is_available() is False; "
                "pass --device cpu."
            )
        if torch_device.index is None:
            torch_device = torch.device("cuda", torch.cuda.current_device())
        vram_frac = float(
            protocol.get("training_budget", {}).get(
                "cuda_per_process_memory_fraction", 0.80
            )
        )
        torch.cuda.set_per_process_memory_fraction(vram_frac, torch_device)
        torch.cuda.reset_peak_memory_stats(torch_device)
    autocast_bf16 = bool(use_bf16 and on_cuda)
    model.to(torch_device)

    if not s2_flag:
        partition_cases = list(manifest["partitions"][partition])
    if not partition_cases:
        raise ValueError(f"Partition {partition!r} contains zero physical cases.")
    expected_count = protocol.get("splits", {}).get(f"{partition}_cases")
    if expected_count is not None and len(partition_cases) != int(expected_count):
        raise ValueError(
            f"Manifest partition {partition!r} has {len(partition_cases)} cases, "
            f"but protocol expects {expected_count}."
        )

    file_index: dict[str, Mapping[str, Any]] = {
        str(entry["relative_path"]): entry for entry in manifest.get("files", [])
    }
    case_meta_by_id: dict[str, Mapping[str, Any]] = {
        str(case["sample_id"]): case for case in partition_cases
    }

    metric_a_by_level: dict[str, list[dict[str, Any]]] = {lvl: [] for lvl in levels}
    metric_b_by_pair: dict[str, list[dict[str, Any]]] = {
        f"{a}_vs_{b}": [] for a, b in pairs
    }
    metric_c_by_pair: dict[str, list[dict[str, Any]]] = {
        f"{a}_vs_{b}": [] for a, b in pairs
    }
    vs_finer_ref_by_key: dict[str, list[dict[str, Any]]] = {
        f"pred_{lvl}_vs_cfd_09": [] for lvl in levels
    }

    metric_a_csv_rows: list[dict[str, Any]] = []
    metric_bc_csv_rows: list[dict[str, Any]] = []
    re_metadata_validation: list[dict[str, Any]] = []

    print(
        f"Stage 5 eval: run_id={run_id}, partition={partition} ({len(partition_cases)} cases), "
        f"device={torch_device}, precision={'bf16' if autocast_bf16 else 'fp32'}, "
        f"fixed_fidelity={fixed_fidelity}",
        flush=True,
    )

    for idx, case_meta in enumerate(partition_cases, start=1):
        sid = str(case_meta["sample_id"])
        meta_cols = {
            "partition": partition,
            "sample_id": sid,
            "case_id": str(case_meta.get("case_id", sid)),
            "naca_code": str(case_meta.get("naca_code", "")),
            "naca_family": str(case_meta.get("naca_family", "")),
            "reynolds": float(case_meta.get("reynolds", 0.0)),
            "aoa_deg": float(case_meta.get("aoa_deg", 0.0)),
            "u_inf": float(case_meta.get("u_inf", 0.0)),
        }

        samples: dict[str, AirfoilSample] = {}
        preds: dict[str, NDArray[np.float64]] = {}
        gts: dict[str, NDArray[np.float64]] = {}

        for lvl in levels:
            smp = _load_verified_sample(
                dataset_root, file_index, sid, lvl, verify_checksums
            )
            if use_dimensionless_physics:
                metadata_re, speed = validate_sample_reynolds(
                    smp,
                    expected_reynolds=float(case_meta["reynolds"]),
                    expected_u_inf=float(case_meta["u_inf"]),
                )
                physical = reynolds_physical_diagnostics(metadata_re, speed)
                re_metadata_validation.append(
                    {
                        "partition": partition,
                        "sample_id": sid,
                        "level": lvl,
                        "manifest_reynolds": float(case_meta["reynolds"]),
                        "metadata_reynolds": metadata_re,
                        **physical,
                        "u_inf_from_u_in": speed,
                        "manifest_u_inf": float(case_meta["u_inf"]),
                    }
                )
            samples[lvl] = smp
            preds[lvl] = predict_physical_fields(
                model,
                smp,
                normalizer,
                fixed_fidelity,
                torch_device,
                autocast_bf16,
                quadrature_sdf_beta=quadrature_sdf_beta,
                quadrature_sdf_delta=quadrature_sdf_delta,
            )
            gts[lvl] = sample_physical_targets(smp)

        # Metric A: native-mesh accuracy on each level.
        for lvl in levels:
            m_a = evaluate_native_accuracy(samples[lvl], preds[lvl])
            metric_a_by_level[lvl].append(m_a)
            metric_a_csv_rows.append({**meta_cols, "level": lvl, **m_a})

        # Metric B (predictions) & Metric C (CFD ground truth) on common domain.
        for lvl_a, lvl_b in pairs:
            pair_key = f"{lvl_a}_vs_{lvl_b}"
            m_b = compare_pair_on_common_domain(
                samples[lvl_a],
                preds[lvl_a],
                samples[lvl_b],
                preds[lvl_b],
                grid_xy,
                n_surf_grid=n_surf_grid,
            )
            metric_b_by_pair[pair_key].append(m_b)
            metric_bc_csv_rows.append(
                {
                    **meta_cols,
                    "metric_group": "metric_b_pred_consistency",
                    "pair": pair_key,
                    **m_b,
                }
            )

            m_c = compare_pair_on_common_domain(
                samples[lvl_a],
                gts[lvl_a],
                samples[lvl_b],
                gts[lvl_b],
                grid_xy,
                n_surf_grid=n_surf_grid,
            )
            metric_c_by_pair[pair_key].append(m_c)
            metric_bc_csv_rows.append(
                {
                    **meta_cols,
                    "metric_group": "metric_c_cfd_reference_diff",
                    "pair": pair_key,
                    **m_c,
                }
            )

        # Separate finest-reference fidelity: pred_{00,07,09} vs CFD_09 on common domain.
        for lvl in levels:
            ref_key = f"pred_{lvl}_vs_cfd_09"
            m_ref = compare_pair_on_common_domain(
                samples[lvl],
                preds[lvl],
                samples["09"],
                gts["09"],
                grid_xy,
                n_surf_grid=n_surf_grid,
            )
            vs_finer_ref_by_key[ref_key].append(m_ref)
            metric_bc_csv_rows.append(
                {
                    **meta_cols,
                    "metric_group": "vs_finer_ref_09",
                    "pair": ref_key,
                    **m_ref,
                }
            )

        if idx == len(partition_cases) or idx % 4 == 0:
            print(
                f"  Evaluated {idx}/{len(partition_cases)} cases (latest: {sid})",
                flush=True,
            )

    # Aggregate all metrics per physical case first.
    agg_metric_a = {
        lvl: aggregate_case_metrics(metric_a_by_level[lvl]) for lvl in levels
    }
    agg_paired_a_vs_07 = {
        "00_minus_07": _compute_paired_metric_a_changes(
            metric_a_by_level["00"], metric_a_by_level["07"]
        ),
        "09_minus_07": _compute_paired_metric_a_changes(
            metric_a_by_level["09"], metric_a_by_level["07"]
        ),
    }
    agg_metric_b = {
        pair_key: aggregate_case_metrics(rows)
        for pair_key, rows in metric_b_by_pair.items()
    }
    agg_metric_c = {
        pair_key: aggregate_case_metrics(rows)
        for pair_key, rows in metric_c_by_pair.items()
    }
    agg_paired_b_minus_c = {
        pair_key: _compute_paired_b_minus_c(
            metric_b_by_pair[pair_key], metric_c_by_pair[pair_key]
        )
        for pair_key in metric_b_by_pair
    }
    agg_vs_finer_ref_09 = {
        ref_key: aggregate_case_metrics(rows)
        for ref_key, rows in vs_finer_ref_by_key.items()
    }

    rep_cases = select_representative_cases(metric_a_by_level["07"], case_meta_by_id)

    # Persist per-case CSVs.
    csv_a_path = resolved_out_dir / "per_case_metric_a.csv"
    csv_bc_path = resolved_out_dir / "per_case_metric_bc.csv"
    _write_csv_atomic(metric_a_csv_rows, csv_a_path)
    _write_csv_atomic(metric_bc_csv_rows, csv_bc_path)

    # Generate diagnostic figures.
    fig_abc_path = resolved_out_dir / "metric_abc_overview.png"
    fig_region_path = resolved_out_dir / "region_breakdown_metric_a.png"
    fig_rep_path = resolved_out_dir / "representative_fields_and_surface.png"
    fig_loads_path = resolved_out_dir / "load_scatter_cd_cl.png"

    _plot_metric_abc_overview(
        agg_metric_a,
        agg_metric_b,
        agg_metric_c,
        fig_abc_path,
        run_id=run_id,
        partition=partition,
        n_cases=len(partition_cases),
    )
    _plot_region_breakdown(
        metric_a_by_level,
        fig_region_path,
        run_id=run_id,
        partition=partition,
        n_cases=len(partition_cases),
    )
    _plot_representative_fields_and_surface(
        rep_cases=rep_cases,
        dataset_root=dataset_root,
        file_index=file_index,
        verify_checksums=verify_checksums,
        model=model,
        normalizer=normalizer,
        fixed_fidelity=fixed_fidelity,
        device=torch_device,
        autocast_bf16=autocast_bf16,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        nx=nx,
        ny=ny,
        n_surf_grid=n_surf_grid,
        out_path=fig_rep_path,
        run_id=run_id,
        partition=partition,
        quadrature_sdf_beta=quadrature_sdf_beta,
        quadrature_sdf_delta=quadrature_sdf_delta,
    )
    _plot_load_scatter(
        metric_a_by_level,
        fig_loads_path,
        run_id=run_id,
        partition=partition,
        n_cases=len(partition_cases),
    )

    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated(torch_device)) / _GIB if on_cuda else 0.0
    )
    eval_seconds = perf_counter() - started

    summary: dict[str, Any] = {
        "stage": "stage5_baseline_evaluation",
        "timestamp_utc": timestamp_utc,
        "run_id": run_id,
        "partition": partition,
        "n_cases": len(partition_cases),
        "sample_ids": [str(case["sample_id"]) for case in partition_cases],
        "provenance": {
            "protocol_version": str(protocol.get("protocol_version", "")),
            "stage3_split_manifest_path": str(manifest_path.resolve()),
            "stage3_split_manifest_sha256": manifest_sha,
            "stage3_eval_protocol_path": str(protocol_path.resolve()),
            "stage3_eval_protocol_sha256": protocol_sha,
            "dataset_repo": str(manifest.get("dataset_repo", "")),
            "dataset_revision": str(manifest.get("dataset_revision", "")),
            "split_seed": int(manifest.get("split_seed", 0)),
            "run_dir": str(run_dir),
            "checkpoint_path": str(checkpoint_path),
            "normalizer_path": str(normalizer_path),
            **({"use_se2_features": True} if use_se2_features else {}),
            **(
                {
                    "use_dimensionless_physics": True,
                    "s2_normalizer_sha256": normalizer_sha256,
                    "reynolds_physics": reynolds_physics_provenance(),
                    "re_metadata_validation": {
                        "sample_levels": re_metadata_validation,
                        "re_absolute_tolerance": RE_METADATA_ABS_TOL,
                        "u_inf_absolute_tolerance": U_INF_METADATA_ABS_TOL,
                        "re_physical_relative_tolerance": RE_PHYSICAL_REL_TOL,
                        "physical_model": reynolds_physics_provenance(),
                    },
                }
                if use_dimensionless_physics
                else {}
            ),
            "run_record_path": str(run_record_path),
            "checkpoint_step": int(checkpoint.get("step", 0)),
            "checkpoint_best_step": int(checkpoint.get("best_step", 0)),
            "checkpoint_best_val_loss": float(checkpoint.get("best_val_loss", 0.0)),
            "model_config": dict(checkpoint["model_config"]),
            "quadrature_sdf_beta": quadrature_sdf_beta,
            "quadrature_sdf_delta": quadrature_sdf_delta,
            "trainable_parameters": count_parameters(model),
            "git": git_provenance(),
        },
        "conditioning": {
            "decision_id": str(cond_cfg.get("decision_id", "D010")),
            "strategy": str(cond_cfg["strategy"]),
            "fixed_fidelity_raw": fixed_fidelity,
            "levels_evaluated": list(levels),
        },
        "common_domain": {
            "volume_grid": {
                "x_bounds": list(x_bounds),
                "y_bounds": list(y_bounds),
                "nx": nx,
                "ny": ny,
                "cell_area": grid_cell_area,
            },
            "surface_arc_grid": {"n_grid": n_surf_grid},
        },
        "runtime": {
            "device": str(torch_device),
            "precision": "bf16" if autocast_bf16 else "fp32",
            "eval_seconds": eval_seconds,
            "peak_vram_gib": peak_vram_gib,
        },
        "metric_a_native_accuracy": agg_metric_a,
        "metric_a_paired_changes_vs_07": agg_paired_a_vs_07,
        "metric_b_cross_mesh_pred_consistency": agg_metric_b,
        "metric_c_cfd_reference_differences": agg_metric_c,
        "paired_b_minus_c": agg_paired_b_minus_c,
        "vs_finer_ref_09": agg_vs_finer_ref_09,
        "representative_cases": {
            "selection_rule": _REPRESENTATIVE_RULE,
            "cases": rep_cases,
        },
        "artifacts": {
            "summary_json": str(resolved_out_dir / "stage5_summary.json"),
            "per_case_metric_a_csv": str(csv_a_path),
            "per_case_metric_bc_csv": str(csv_bc_path),
            "metric_abc_overview_png": str(fig_abc_path),
            "region_breakdown_metric_a_png": str(fig_region_path),
            "representative_fields_and_surface_png": str(fig_rep_path),
            "load_scatter_cd_cl_png": str(fig_loads_path),
        },
    }

    summary_path = resolved_out_dir / "stage5_summary.json"
    _write_json_atomic(summary, summary_path)
    print(
        f"Stage 5 complete in {eval_seconds:.1f}s -> {resolved_out_dir}",
        flush=True,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=_DEFAULT_RUN_DIR,
        help="Path to Stage 4 run directory containing best_checkpoint.pt, run_record.json, and the training normalizer.",
    )
    parser.add_argument(
        "--partition",
        choices=("val", "test"),
        default="val",
        help="Split partition to evaluate (default: val; run confirmatory test only after baseline protocol is fixed).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: artifacts/stage5_eval/<run_id>/<partition>).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Compute device for inference (default: cuda).",
    )
    parser.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use bf16 autocast on CUDA (default: True on CUDA; ignored on CPU).",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=_DEFAULT_MANIFEST,
        help="Path to frozen Stage 3 split manifest JSON.",
    )
    parser.add_argument(
        "--protocol-path",
        type=Path,
        default=_DEFAULT_PROTOCOL,
        help="Path to frozen Stage 3 evaluation protocol JSON.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT,
        help="Root directory containing datasets/multi-fidelity-airfoil/.",
    )
    parser.add_argument(
        "--verify-checksums",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify HDF5 SHA-256 and byte sizes against the Stage 3 manifest (default: True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_stage5_evaluation(
        run_dir=args.run_dir,
        partition=args.partition,
        out_dir=args.out_dir,
        device=args.device,
        use_bf16=args.bf16,
        manifest_path=args.manifest_path,
        protocol_path=args.protocol_path,
        dataset_root=args.dataset_root,
        verify_checksums=args.verify_checksums,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
