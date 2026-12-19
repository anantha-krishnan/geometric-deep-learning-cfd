"""Audit all saved ShapeNet-Car predictions without training or inference."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from vtkmodules.util.numpy_support import vtk_to_numpy

from benchmarks.shapenet_car.compare_reference import check_matching_cases
from benchmarks.shapenet_car.data import _read_case_files, _read_grid
from benchmarks.shapenet_car.training import field_scores, pressure_force_scores


def zone_masks(positions, surface, underbody_height=0.15, body_surface=None):
    body = surface if body_surface is None else body_surface
    wall = positions[body]
    low, high = wall.min(axis=0), wall.max(axis=0)
    underbody = body & (positions[:, 1] < low[1] + underbody_height)
    downstream = ~surface & (positions[:, 2] > high[2])
    wake_box = downstream & (positions[:, 0] >= low[0])
    wake_box &= (positions[:, 0] <= high[0]) & (positions[:, 1] >= low[1])
    wake_box &= positions[:, 1] <= high[1]
    return {
        "wall": surface,
        "body_wall": body,
        "unreferenced_surface": surface & ~body,
        "underbody": underbody,
        "upper_body": body & ~underbody,
        "front_wall": body & (positions[:, 2] < (low[2] + high[2]) / 2),
        "rear_wall": body & (positions[:, 2] >= (low[2] + high[2]) / 2),
        "exterior": ~surface,
        "downstream": downstream,
        "wake_box": wake_box,
        "outside_wake": ~surface & ~wake_box,
        "rear_quarter_exterior": ~surface
        & (positions[:, 2] >= low[2] + 0.75 * (high[2] - low[2])),
    }


def force_components(actual, prediction, area_z):
    error = (prediction - actual) * area_z
    result = {}
    for label, mask in (("positive", area_z > 0), ("negative", area_z < 0)):
        result[f"{label}_actual"] = float(np.sum(actual[mask] * area_z[mask]))
        result[f"{label}_prediction"] = float(np.sum(prediction[mask] * area_z[mask]))
        result[f"{label}_error"] = float(error[mask].sum())
    total = float(error.sum())
    absolute_parts = abs(result["positive_error"]) + abs(result["negative_error"])
    result["total_error"] = total
    result["cancellation_fraction"] = (
        max(0.0, 1 - abs(total) / absolute_parts) if absolute_parts else 0.0
    )
    return result


def tail_trend(history):
    valid = [row for row in history if "validation_loss" in row]
    if not valid:
        return {}
    best = min(valid, key=lambda row: row["validation_loss"])
    tail = [row for row in valid if 100 <= row["epoch"] <= 150]
    result = {
        "best_epoch": best["epoch"],
        "best_loss": best["validation_loss"],
        "last_loss": valid[-1]["validation_loss"],
        "last_minus_best": valid[-1]["validation_loss"] - best["validation_loss"],
        "tail": tail,
    }
    if len(tail) >= 2:
        epochs = np.array([row["epoch"] for row in tail], dtype=float)
        values = np.array([row["validation_loss"] for row in tail])
        result.update(
            slope_per_epoch=float(np.polyfit(epochs, values, 1)[0]),
            first_tail_loss=float(values[0]),
            last_tail_loss=float(values[-1]),
            tail_relative_change=float(values[-1] / values[0] - 1),
        )
    return result


def discover_runs(root):
    runs = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        if not any(word in str(metrics_path).lower() for word in ("shapenet", "car")):
            continue
        evaluation = metrics_path.parent
        files = sorted(evaluation.glob("*.npz"))
        if not files:
            continue
        run = evaluation.parent if evaluation.name == "evaluation" else evaluation
        config_path = run / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        if "domain_pilots" in str(run):
            label = f"pilot_{run.name}"
        elif "domain_ablation" in str(run):
            label = run.name
        elif "full_transolver_evaluation" in str(run):
            label = "full_transolver"
        elif "small_transolver_evaluation" in str(run):
            label = "small_transolver"
        elif "geom_norm_bodyframe" in str(run):
            label = "geometry_norm_bodyframe"
        elif "step1b" in str(run):
            label = "step1b"
        elif "step2" in str(run):
            label = "step2_force"
        elif "150epoch" in str(run):
            label = "hybrid_control"
        else:
            label = run.name
        metrics = json.loads(metrics_path.read_text())
        runs.append(
            {
                "label": label,
                "run": str(run),
                "evaluation": str(evaluation),
                "config": config,
                "saved_summary": metrics["summary"],
                "case_count": len(files),
            }
        )
    if len({run["label"] for run in runs}) != len(runs):
        raise ValueError("Run labels must be unique.")
    return runs


def run_history(run, results_root):
    path = Path(run["run"]) / "final.pt"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["state_dict"]
        return {
            "parameters": sum(value.numel() for value in state.values()),
            "epoch": checkpoint["epoch"],
            "peak_gpu_bytes": checkpoint.get("peak_gpu_bytes"),
            "elapsed_seconds": checkpoint["history"][-1].get("elapsed_seconds"),
            "training_loss": checkpoint["history"][-1]["training_loss"],
            "validation": tail_trend(checkpoint["history"]),
            "history": checkpoint["history"],
        }
    if run["label"] not in ("full_transolver", "small_transolver"):
        return {"history_missing": True}
    token = (
        "full_ transolver"
        if run["label"] == "full_transolver"
        else "shapenet_transolver_small"
    )
    paths = [path for path in results_root.rglob("log_150.json") if token in str(path)]
    if len(paths) != 1:
        raise ValueError(f"Expected one upstream log for {run['label']}.")
    log = json.loads(paths[0].read_text())
    return {
        "parameters": int(log["nb_parameters"]),
        "epoch": log["hparams"]["nb_epochs"],
        "elapsed_seconds": log["time_elapsed"],
        "history_missing": True,
        "upstream_swapped_objective_final": log["val_loss"],
        "log": str(paths[0]),
    }


def mesh_geometry(data, name, positions, surface):
    grid = _read_grid(
        _read_case_files(data / "test_data", f"param0/{name}")["quadpress_smpl.vtk"]
    )
    points = vtk_to_numpy(grid.GetPoints().GetData()).astype(np.float64)
    cells = vtk_to_numpy(grid.GetCells().GetConnectivityArray()).reshape(-1, 4)
    if not np.all(np.diff(vtk_to_numpy(grid.GetCells().GetOffsetsArray())) == 4):
        raise ValueError("Expected surface quads.")
    lookup = {tuple(point): index for index, point in enumerate(positions)}
    mapping = np.array([lookup[tuple(point)] for point in points])
    nodes = mapping[cells]
    vectors = 0.5 * np.cross(
        points[cells[:, 2]] - points[cells[:, 0]],
        points[cells[:, 3]] - points[cells[:, 1]],
    )
    centers = points[cells].mean(axis=1)
    signed_volume = np.sum((centers - points.mean(axis=0)) * vectors) / 3
    weights = np.zeros_like(positions, dtype=np.float64)
    np.add.at(weights, nodes.ravel(), np.repeat(vectors / 4, 4, axis=0))
    areas = np.zeros(len(positions))
    np.add.at(areas, nodes.ravel(), np.repeat(np.linalg.norm(vectors, axis=1) / 4, 4))
    np.testing.assert_allclose(vectors.sum(axis=0), 0, atol=1e-6)
    if np.any(~surface[nodes]):
        raise ValueError("Surface faces reference exterior nodes.")
    return {
        "nodes": nodes,
        "vectors": vectors,
        "weights": weights,
        "areas": areas,
        "centers": centers,
        "signed_volume": float(signed_volume),
        "closure_norm": float(np.linalg.norm(vectors.sum(axis=0))),
    }


def morphology(positions, surface):
    points = positions[surface]
    low, high = points.min(axis=0), points.max(axis=0)
    width, height, length = high - low
    roof = []
    center_x = (low[0] + high[0]) / 2
    central = np.abs(points[:, 0] - center_x) < width * 0.25
    bins = np.linspace(low[2] + 0.6 * length, high[2], 9)
    for start, stop in itertools.pairwise(bins):
        mask = central & (points[:, 2] >= start) & (points[:, 2] <= stop)
        if mask.sum() >= 3:
            roof.append(
                (float((start + stop) / 2), float(np.quantile(points[mask, 1], 0.95)))
            )
    slope = (
        float(np.polyfit(np.array(roof)[:, 0], np.array(roof)[:, 1], 1)[0])
        if len(roof) >= 3
        else None
    )
    return {
        "width": float(width),
        "height": float(height),
        "length": float(length),
        "height_length": float(height / length),
        "width_length": float(width / length),
        "surface_y_min": float(low[1]),
        "domain_y_min": float(positions[:, 1].min()),
        "ground_gap_proxy": float(low[1] - positions[:, 1].min()),
        "rear_roof_slope_degrees_proxy": float(np.degrees(np.arctan(-slope)))
        if slope is not None
        else None,
        "rear_roof_profile": roof,
    }


def region_stats(case, masks, areas):
    error = np.asarray(case["prediction"], dtype=np.float64) - case["actual"]
    result = {}
    for zone, mask in masks.items():
        pressure = zone in (
            "wall",
            "body_wall",
            "unreferenced_surface",
            "underbody",
            "upper_body",
            "front_wall",
            "rear_wall",
        )
        values = error[:, 3] if pressure else error[:, :3]
        targets = case["actual"][:, 3] if pressure else case["actual"][:, :3]
        square = values**2 if pressure else np.sum(values**2, axis=1)
        target_square = targets**2 if pressure else np.sum(targets**2, axis=1)
        squared_error = float(square[mask].sum())
        norm = float(target_square[mask].sum())
        stats = {
            "nodes": int(mask.sum()),
            "sse": squared_error,
            "target_squared": norm,
            "relative_l2": float(np.sqrt(squared_error / norm)) if norm else None,
            "rmse": float(np.sqrt(square[mask].mean())) if mask.any() else None,
        }
        if pressure:
            area = float(areas[mask].sum())
            stats["area"] = area
            stats["area_sse"] = float(np.sum(areas[mask] * square[mask]))
            stats["area_target_squared"] = float(
                np.sum(areas[mask] * target_square[mask])
            )
            stats["area_rmse"] = (
                float(np.sqrt(stats["area_sse"] / area)) if area else None
            )
        result[zone] = stats
    result["velocity_axis_sse"] = np.sum(
        error[masks["exterior"], :3] ** 2, axis=0
    ).tolist()
    result["velocity_axis_target_squared"] = np.sum(
        case["actual"][masks["exterior"], :3].astype(float) ** 2, axis=0
    ).tolist()
    return result


def case_diagnostics(case, mesh):
    positions, surface = case["positions"], case["surface"]
    body = mesh["areas"] > 0
    masks = zone_masks(positions, surface, body_surface=body)
    actual = case["actual"].astype(np.float64)
    prediction = case["prediction"].astype(np.float64)
    true_faces = actual[mesh["nodes"], 3].mean(axis=1)
    pred_faces = prediction[mesh["nodes"], 3].mean(axis=1)
    true_force = (true_faces[:, None] * mesh["vectors"]).sum(axis=0)
    pred_force = (pred_faces[:, None] * mesh["vectors"]).sum(axis=0)
    for values, expected in ((actual, true_force), (prediction, pred_force)):
        np.testing.assert_allclose(
            (values[:, 3:4] * mesh["weights"]).sum(axis=0),
            expected,
            atol=1e-8,
            rtol=1e-9,
        )
    if "force_weights" in case:
        np.testing.assert_allclose(
            case["force_weights"], mesh["weights"], atol=1e-8, rtol=1e-6
        )
    parts = force_components(true_faces, pred_faces, mesh["vectors"][:, 2])
    denominator = abs(float(true_force[2]))
    for key in ("positive_error", "negative_error", "total_error"):
        parts[f"{key}_over_total_drag"] = (
            parts[key] / denominator if denominator else None
        )
    parts["actual_vector"] = true_force.tolist()
    parts["predicted_vector"] = pred_force.tolist()
    parts["face_absolute_error_integral"] = float(
        np.sum(np.abs((pred_faces - true_faces) * mesh["vectors"][:, 2]))
    )
    parts["absolute_error_budget_over_drag"] = (
        parts["face_absolute_error_integral"] / denominator if denominator else None
    )
    parts["signed_volume"] = mesh["signed_volume"]
    positive = mesh["vectors"][:, 2] > 0
    front = mesh["centers"][:, 2] < np.mean(
        [positions[body, 2].min(), positions[body, 2].max()]
    )
    parts["positive_area_z_in_geometric_front_fraction"] = float(
        np.abs(mesh["vectors"][positive & front, 2]).sum()
        / np.abs(mesh["vectors"][positive, 2]).sum()
    )
    return {
        **field_scores(prediction, actual, surface),
        **pressure_force_scores(prediction, actual, mesh["weights"]),
        "regions": region_stats(case, masks, mesh["areas"]),
        "force": parts,
    }


def summarize_rows(rows):
    keys = (
        "pressure_relative_l2",
        "velocity_relative_l2",
        "pressure_drag_relative_error",
        "pressure_force_relative_l2",
    )
    summary: dict[str, Any] = {}
    for key in keys:
        values = np.array([row[key] for row in rows])
        summary[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "worst": float(values.max()),
            "top5": sorted(rows, key=lambda row: row[key], reverse=True)[:5],
        }
        summary[key]["top5"] = [
            {"case": row["case"], "value": row[key]} for row in summary[key]["top5"]
        ]
    summary["regions"] = {}
    for zone in rows[0]["regions"]:
        if zone.startswith("velocity_axis"):
            continue
        regions = [row["regions"][zone] for row in rows]
        pooled = {
            key: sum(region[key] for region in regions)
            for key in ("sse", "target_squared", "nodes")
        }
        pooled["relative_l2"] = (
            float(np.sqrt(pooled["sse"] / pooled["target_squared"]))
            if pooled["target_squared"]
            else None
        )
        pooled["rmse"] = (
            float(np.sqrt(pooled["sse"] / pooled["nodes"])) if pooled["nodes"] else None
        )
        case_values = [
            region["relative_l2"]
            for region in regions
            if region["relative_l2"] is not None
        ]
        pooled["mean_case_relative_l2"] = (
            float(np.mean(case_values)) if case_values else None
        )
        if "area" in regions[0]:
            area = sum(region["area"] for region in regions)
            pooled["area_rmse"] = (
                float(np.sqrt(sum(region["area_sse"] for region in regions) / area))
                if area
                else None
            )
        summary["regions"][zone] = pooled
    exterior = summary["regions"]["exterior"]
    for zone in ("downstream", "wake_box", "rear_quarter_exterior"):
        summary["regions"][zone]["exterior_sse_share"] = (
            summary["regions"][zone]["sse"] / exterior["sse"]
            if summary["regions"][zone]["nodes"]
            else None
        )
        summary["regions"][zone]["exterior_node_share"] = (
            summary["regions"][zone]["nodes"] / exterior["nodes"]
        )
    axis_sse = np.sum([row["regions"]["velocity_axis_sse"] for row in rows], axis=0)
    axis_target = np.sum(
        [row["regions"]["velocity_axis_target_squared"] for row in rows], axis=0
    )
    summary["velocity_axis_relative_l2"] = np.sqrt(axis_sse / axis_target).tolist()
    summary["velocity_axis_sse_share"] = (axis_sse / axis_sse.sum()).tolist()
    summary["force"] = {
        key: float(np.mean([row["force"][key] for row in rows]))
        for key in (
            "cancellation_fraction",
            "absolute_error_budget_over_drag",
            "positive_area_z_in_geometric_front_fraction",
        )
    }
    for part in ("positive", "negative"):
        summary["force"][f"mean_abs_{part}_error_over_drag"] = float(
            np.mean(
                [abs(row["force"][f"{part}_error_over_total_drag"]) for row in rows]
            )
        )
    return summary


def paired_results(results):
    paired = {}
    for reference, ref_rows in results.items():
        for candidate, cand_rows in results.items():
            if candidate == reference:
                continue
            by_name = {row["case"]: row for row in cand_rows}
            comparison = {}
            for key in (
                "pressure_relative_l2",
                "velocity_relative_l2",
                "pressure_drag_relative_error",
            ):
                before = np.array([row[key] for row in ref_rows])
                after = np.array([by_name[row["case"]][key] for row in ref_rows])
                delta = after - before
                comparison[key] = {
                    "wins": int((delta < 0).sum()),
                    "ties": int((delta == 0).sum()),
                    "mean_delta": float(delta.mean()),
                    "median_delta": float(np.median(delta)),
                    "wilcoxon_p_uncorrected": float(wilcoxon(delta).pvalue)
                    if np.any(delta)
                    else 1.0,
                    "win_cases": [
                        row["case"]
                        for row, difference in zip(ref_rows, delta)
                        if difference < 0
                    ],
                }
            paired[f"{candidate}_vs_{reference}"] = comparison
    return paired


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report_tables(payload, output):
    summaries = payload["summary"]
    lines = [
        "# ShapeNet-Car Diagnostic Tables",
        "",
        "Generated from saved fields; no training or inference.",
        "",
        "## Full-Budget Runs",
        "",
        "| Run | Parameters | Pressure mean / median | Velocity mean / median | Pressure-drag error mean / median (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    inventory = {run["label"]: run for run in payload["inventory"]}
    for label, summary in summaries.items():
        metrics = [
            summary[key]
            for key in (
                "pressure_relative_l2",
                "velocity_relative_l2",
                "pressure_drag_relative_error",
            )
        ]
        cells = [
            f"{metric['mean'] * factor:.5f} / {metric['median'] * factor:.5f}"
            for metric, factor in zip(metrics, (1, 1, 100))
        ]
        lines.append(
            f"| {label} | {inventory[label]['training']['parameters']:,} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        "## Spatial Zones",
        "",
        "Bounds use only quad-connected car vertices. RMSE is pooled across nodes, in dataset pressure units.",
        "",
        "| Run | Body-only mean rel.L2 | Underbody RMSE | Upper RMSE | Front RMSE | Rear RMSE | Wake-box velocity SSE (%) | All downstream SSE (%) | Unreferenced pressure SSE (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, summary in summaries.items():
        zones = summary["regions"]
        values = [
            zones["body_wall"]["mean_case_relative_l2"],
            *[
                zones[zone]["rmse"]
                for zone in ("underbody", "upper_body", "front_wall", "rear_wall")
            ],
            zones["wake_box"]["exterior_sse_share"] * 100,
            zones["downstream"]["exterior_sse_share"] * 100,
            zones["unreferenced_surface"]["sse"] / zones["wall"]["sse"] * 100,
        ]
        lines.append(
            f"| {label} | " + " | ".join(f"{value:.5f}" for value in values) + " |"
        )
    lines += [
        "",
        "## Signed Pressure-Force Error",
        "",
        "Outward normals: negative-z is mostly upstream-facing; positive-z is mostly downstream-facing. Errors are normalized by each car's absolute CFD net pressure drag, then averaged.",
        "",
        "| Run | Upstream-facing mean abs.error (%) | Downstream-facing mean abs.error (%) | Two-group cancellation (%) | Integral of absolute face error / drag (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, summary in summaries.items():
        force = summary["force"]
        values = [
            force["mean_abs_negative_error_over_drag"],
            force["mean_abs_positive_error_over_drag"],
            force["cancellation_fraction"],
            force["absolute_error_budget_over_drag"],
        ]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{100 * value:.4f}" for value in values)
            + " |"
        )
    lines += [
        "",
        "## Validation Tails",
        "",
        "Each slope fits the six recorded checks from epoch 101 through 150, not every epoch. Upstream models have endpoint logs only.",
        "",
        "| Run | Best epoch | Best loss | Final loss | Tail slope / epoch | 141 to 150 change (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in summaries:
        validation = inventory[label]["training"].get("validation", {})
        tail = validation.get("tail", [])
        if tail:
            change = 100 * (
                tail[-1]["validation_loss"] / tail[-2]["validation_loss"] - 1
            )
            lines.append(
                f"| {label} | {validation['best_epoch']} | {validation['best_loss']:.7f} | {validation['last_loss']:.7f} | {validation['slope_per_epoch']:.7f} | {change:.4f} |"
            )
        else:
            lines.append(
                f"| {label} | unavailable | unavailable | different logged formula | unavailable | unavailable |"
            )
    lines += [
        "",
        "## Paired Wins Against Hybrid Control",
        "",
        "| Candidate | Pressure wins | Velocity wins | Pressure-drag wins |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label in summaries:
        if label == "hybrid_control":
            continue
        pair = payload["paired"][f"{label}_vs_hybrid_control"]
        lines.append(
            f"| {label} | "
            + " | ".join(
                str(pair[metric]["wins"])
                for metric in (
                    "pressure_relative_l2",
                    "velocity_relative_l2",
                    "pressure_drag_relative_error",
                )
            )
            + " |"
        )
    lines += [
        "",
        "## Five Worst Cars for Every Full Run",
        "",
        "Morphology uses connected-shell bounds. The roof angle is a fitted rear 40% upper-envelope proxy, not a measured CAD rear-window angle. y_min is not verified ground clearance.",
    ]
    outliers = []
    for label, summary in summaries.items():
        lines += [
            "",
            f"### {label}",
            "",
            "| Metric | Rank | Case ID | Error | H/L | W/L | Shell y_min | Rear-roof proxy (deg) |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for metric in (
            "velocity_relative_l2",
            "pressure_drag_relative_error",
            "pressure_relative_l2",
        ):
            for rank, item in enumerate(summary[metric]["top5"], 1):
                shape = payload["morphology"][item["case"]]
                values = [
                    shape[key]
                    for key in (
                        "height_length",
                        "width_length",
                        "surface_y_min",
                        "rear_roof_slope_degrees_proxy",
                    )
                ]
                lines.append(
                    f"| {metric} | {rank} | {item['case']} | {item['value']:.6f} | "
                    + " | ".join(
                        f"{value:.4f}" if value is not None else "unavailable"
                        for value in values
                    )
                    + " |"
                )
                outliers.append(
                    {
                        "run": label,
                        "metric": metric,
                        "rank": rank,
                        **item,
                        **{
                            key: value
                            for key, value in shape.items()
                            if key != "rear_roof_profile"
                        },
                    }
                )
    lines += [
        "",
        "## All Saved Evaluations Including Pilots",
        "",
        "| Label | Test cases | Epochs | Run directory |",
        "| --- | ---: | ---: | --- |",
    ]
    for run in payload["inventory"]:
        lines.append(
            f"| {run['label']} | {run['case_count']} | {run['training'].get('epoch', 'unknown')} | {run['run']} |"
        )
    (output / "tables.md").write_text("\n".join(lines) + "\n")
    write_csv(output / "ranked_outliers.csv", outliers)


def plot_velocity_case(cases, body, name, output):
    reference = cases["step1b"]
    positions, surface = reference["positions"], reference["surface"]
    wall = positions[body]
    center_x = (wall[:, 0].min() + wall[:, 0].max()) / 2
    mask = ~surface & (np.abs(positions[:, 0] - center_x) < np.ptp(wall[:, 0]) * 0.15)
    labels = ["step1b", "geometry_norm_bodyframe"]
    actual_speed = np.linalg.norm(reference["actual"][:, :3], axis=1)
    speed_limit = float(actual_speed[mask].max())
    errors = [
        np.linalg.norm(
            cases[label]["prediction"][:, :3] - reference["actual"][:, :3], axis=1
        )
        for label in labels
    ]
    error_limit = max(
        float(np.quantile(np.concatenate([error[mask] for error in errors]), 0.99)),
        1e-8,
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for column, (label, values) in enumerate(
        [("CFD", reference["actual"])]
        + [(label, cases[label]["prediction"]) for label in labels]
    ):
        image = axes[0, column].scatter(
            positions[mask, 2],
            positions[mask, 1],
            c=np.linalg.norm(values[mask, :3], axis=1),
            s=2,
            cmap="viridis",
            vmin=0,
            vmax=speed_limit,
            rasterized=True,
        )
        axes[0, column].set_title(f"{label}: speed")
    fig.colorbar(image, ax=axes[0], label="Speed (dataset units); common CFD range")
    axes[1, 0].set_visible(False)
    for column, (label, error) in enumerate(zip(labels, errors), 1):
        image = axes[1, column].scatter(
            positions[mask, 2],
            positions[mask, 1],
            c=error[mask],
            s=2,
            cmap="magma",
            vmin=0,
            vmax=error_limit,
            rasterized=True,
        )
        axes[1, column].set_title(f"{label}: velocity vector error norm")
    fig.colorbar(
        image, ax=list(axes[1, 1:]), label="Velocity error; shared 99th-percentile clip"
    )
    for axis in axes.flat:
        axis.set(xlabel="z (+flow)", ylabel="y (+up)")
        axis.set_aspect("equal")
    fig.suptitle(f"Held-out {name}: central 30%-width slab; projections overlap")
    fig.savefig(output / f"{name}_velocity.png", dpi=140)
    plt.close(fig)


def plot_case(name, runs, output, data):
    cases = {}
    for run in runs:
        with np.load(Path(run["evaluation"]) / f"{name}.npz") as saved:
            cases[run["label"]] = dict(saved)
    first = next(iter(cases.values()))
    surface, positions = first["surface"], first["positions"]
    mesh = mesh_geometry(data, name, positions, surface)
    body = mesh["areas"] > 0
    plot_velocity_case(cases, body, name, output)
    center = positions[body].mean(axis=0)
    visible = body & (positions[:, 0] >= center[0])
    low, high = (
        float(first["actual"][body, 3].min()),
        float(first["actual"][body, 3].max()),
    )
    fields = [("CFD", first["actual"])] + [
        (label, case["prediction"]) for label, case in cases.items()
    ]
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
    for axis, (label, values) in zip(axes.flat, fields):
        image = axis.scatter(
            positions[visible, 2],
            positions[visible, 1],
            c=values[visible, 3],
            s=3,
            cmap="coolwarm",
            vmin=low,
            vmax=high,
            rasterized=True,
        )
        error = field_scores(values, first["actual"], surface)["pressure_relative_l2"]
        axis.set(
            title=f"{label}\nwall rel.L2 {error:.4f}",
            xlabel="z (+flow)",
            ylabel="y (+up)",
        )
        axis.set_aspect("equal")
    for axis in list(axes.flat)[len(fields) :]:
        axis.set_visible(False)
    fig.colorbar(
        image, ax=axes, label="Wall pressure (dataset units); common CFD range"
    )
    fig.suptitle(f"Held-out {name}: visible x half-shell; projection may overlap")
    fig.savefig(output / f"{name}_all_pressure.png", dpi=130)
    plt.close(fig)
    labels = ["step1b", "geometry_norm_bodyframe"]
    masks = zone_masks(positions, surface, body_surface=body)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for row, mask in enumerate((masks["underbody"], masks["upper_body"] & visible)):
        for column, (label, values) in enumerate(
            [("CFD", first["actual"])]
            + [(label, cases[label]["prediction"]) for label in labels]
        ):
            axis = axes[row, column]
            horizontal, vertical = (2, 0) if row == 0 else (2, 1)
            image = axis.scatter(
                positions[mask, horizontal],
                positions[mask, vertical],
                c=values[mask, 3],
                s=4,
                cmap="coolwarm",
                vmin=low,
                vmax=high,
                rasterized=True,
            )
            axis.set(
                title=f"{label}: {'underbody' if row == 0 else 'upper side'}",
                xlabel="z (+flow)",
                ylabel="x" if row == 0 else "y",
            )
            axis.set_aspect("equal")
    fig.colorbar(image, ax=axes, label="Wall pressure (dataset units); shared range")
    fig.suptitle(
        f"Held-out {name}; underbody threshold y_min + 0.15 dataset length units"
    )
    fig.savefig(output / f"{name}_zones_pressure.png", dpi=140)
    plt.close(fig)


def plot_overview(results, inventory, output):
    labels = list(results)
    names = [row["case"] for row in results[labels[0]]]
    fig, axes = plt.subplots(1, 3, figsize=(20, 14), constrained_layout=True)
    for axis, metric, title in zip(
        axes,
        (
            "pressure_relative_l2",
            "velocity_relative_l2",
            "pressure_drag_relative_error",
        ),
        (
            "Wall pressure rel.L2",
            "Exterior velocity rel.L2",
            "Pressure drag abs.rel.error",
        ),
    ):
        values = np.array(
            [[row[metric] for row in results[label]] for label in labels]
        ).T
        image = axis.imshow(values, aspect="auto", cmap="magma", vmin=0)
        axis.set_xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=8)
        axis.set_yticks(range(len(names)), [name[:10] for name in names], fontsize=8)
        axis.set_title(title)
        fig.colorbar(image, ax=axis, shrink=0.7)
    fig.savefig(output / "fleet_error_heatmap.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for run in inventory:
        if run["case_count"] != 40:
            continue
        history = run["training"].get("history", [])
        valid = [
            row
            for row in history
            if "validation_loss" in row and 100 <= row["epoch"] <= 150
        ]
        if valid:
            axis = axes[
                1
                if run["label"] in ("step1b", "geometry_norm_bodyframe", "step2_force")
                else 0
            ]
            axis.plot(
                [row["epoch"] for row in valid],
                [row["validation_loss"] for row in valid],
                ".-",
                label=run["label"],
            )
    for axis in axes:
        axis.set(
            xlim=(100, 150), xlabel="Epoch", ylabel="Recorded validation objective"
        )
        axis.legend(fontsize=8)
    axes[0].set_title("Historical unweighted objective")
    axes[1].set_title("Variance-weighted objective (Step 2 also adds force)")
    fig.savefig(output / "validation_tails.png", dpi=160)
    plt.close(fig)


def geometry_associations(results, shapes):
    associations = {}
    features = (
        "height_length",
        "width_length",
        "surface_y_min",
        "ground_gap_proxy",
        "rear_roof_slope_degrees_proxy",
    )
    for label, rows in results.items():
        associations[label] = {}
        for metric in (
            "velocity_relative_l2",
            "pressure_relative_l2",
            "pressure_drag_relative_error",
        ):
            associations[label][metric] = {}
            for feature in features:
                values = np.array(
                    [shapes[row["case"]][feature] for row in rows], dtype=float
                )
                errors = np.array([row[metric] for row in rows])
                finite = np.isfinite(values)
                if finite.sum() < 3 or np.ptp(values[finite]) == 0:
                    associations[label][metric][feature] = None
                else:
                    correlation = spearmanr(values[finite], errors[finite])
                    associations[label][metric][feature] = {
                        "rho": float(correlation.statistic),
                        "p_uncorrected": float(correlation.pvalue),
                    }
    return associations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("volume_results"))
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("public_benchmarks/shapenet_car_reduced_96_16_40"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new diagnostic output directory.")
    inventory = discover_runs(args.results_root)
    for run in inventory:
        run["training"] = run_history(run, args.results_root)
    full_runs = [run for run in inventory if run["case_count"] == 40]
    expected = {path.stem for path in Path(full_runs[0]["evaluation"]).glob("*.npz")}
    manifest = json.loads(
        Path("benchmarks/shapenet_car/reduced_splits_96_16_40.json").read_text()
    )["splits"]
    if expected != {name.split("/")[-1] for name in manifest["test"]}:
        raise ValueError("Saved test cases differ from the fixed manifest.")
    for run in full_runs:
        if {path.stem for path in Path(run["evaluation"]).glob("*.npz")} != expected:
            raise ValueError(f"Mismatched test set: {run['label']}")
        original = run["config"].get("original_splits")
        if original is not None and original != manifest:
            raise ValueError(f"Mismatched split: {run['label']}")
    results = {run["label"]: [] for run in full_runs}
    shapes = {}
    for name in sorted(expected):
        reference = None
        mesh = None
        for run in full_runs:
            with np.load(Path(run["evaluation"]) / f"{name}.npz") as saved:
                case = dict(saved)
            if reference is None:
                reference = case
                mesh = mesh_geometry(
                    args.data, name, case["positions"], case["surface"]
                )
                shapes[name] = morphology(case["positions"], mesh["areas"] > 0)
            else:
                check_matching_cases(reference, case)
            if mesh is None:
                raise ValueError("Missing surface mesh.")
            row = {"case": name, **case_diagnostics(case, mesh)}
            results[run["label"]].append(row)
        print(f"Audited {name}", flush=True)
    summaries = {label: summarize_rows(rows) for label, rows in results.items()}
    for run in full_runs:
        for metric in ("pressure_relative_l2", "velocity_relative_l2"):
            np.testing.assert_allclose(
                summaries[run["label"]][metric]["mean"],
                run["saved_summary"][metric],
                atol=1e-7,
                rtol=1e-6,
            )
    args.output.mkdir(parents=True, exist_ok=False)
    payload = {
        "inventory": inventory,
        "summary": summaries,
        "cases": results,
        "morphology": shapes,
        "paired": paired_results(results),
        "geometry_associations": geometry_associations(results, shapes),
    }
    (args.output / "diagnostics.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    write_report_tables(payload, args.output)
    write_csv(
        args.output / "all_cases.csv",
        [
            {
                "run": label,
                "case": row["case"],
                **{
                    key: row[key]
                    for key in (
                        "pressure_relative_l2",
                        "velocity_relative_l2",
                        "pressure_drag_relative_error",
                        "pressure_force_relative_l2",
                    )
                },
                **{
                    key: value
                    for key, value in shapes[row["case"]].items()
                    if key != "rear_roof_profile"
                },
                "cancellation_fraction": row["force"]["cancellation_fraction"],
            }
            for label, rows in results.items()
            for row in rows
        ],
    )
    plot_overview(results, inventory, args.output)
    selected = set()
    for label in ("step1b", "geometry_norm_bodyframe"):
        for metric in ("velocity_relative_l2", "pressure_drag_relative_error"):
            selected.update(row["case"] for row in summaries[label][metric]["top5"][:3])
    for name in sorted(selected):
        plot_case(name, full_runs, args.output, args.data)
    print(
        json.dumps(
            {
                label: {
                    metric: values[metric]["mean"]
                    for metric in (
                        "pressure_relative_l2",
                        "velocity_relative_l2",
                        "pressure_drag_relative_error",
                    )
                }
                for label, values in summaries.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
