"""Audit the pinned Stage 1 pilot HDF5 exports and plot their native fields."""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, TypedDict

import h5py
import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import PILOT_LEVELS, file_sha256_and_size
from src.data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from src.physics.forces import check_pressure_gauge_invariance, integrate_airfoil_forces
from src.physics.quadrature import (
    nodal_area_weights,
    surface_arc_length_order,
    triangle_signed_areas,
    weighted_rel_l2,
)

MANIFEST = PROJECT_ROOT / "configs" / "stage1_pilot_manifest.json"
OUTPUT = PROJECT_ROOT / "artifacts" / "stage1_audit"
ZOOM = (-0.3, 1.4, -0.5, 0.5)
CHANNELS = {
    "coords": [0, 1],
    "u_in": [2, 3],
    "sdf": [4],
    "normals": [5, 6],
    "on_surface": [7],
    "u": [8, 9],
    "p": [10],
    "wss": [11, 12],
}
GROUPS = {"channels", "cond", "data", "mesh", "reference"}
ROOT_ATTRIBUTES = {"metadata_json", "coeff_ref_json"}
GAUGE_SHIFT = 1000.0
GAUGE_ATOL = 1e-8
AREA_RTOL = 1e-12
RESULTS = (
    "native_meshes_01875.png",
    "reference_fields_00560.png",
    "surface_curves_all_pilots.png",
    "force_reintegration_audit.png",
)

Key = tuple[str, str]
# Raw metadata and the report deliberately preserve heterogeneous JSON objects.
Record = dict[str, Any]


class PinnedFile(TypedDict):
    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Surface:
    s: NDArray[np.float64]
    fields: NDArray[np.float64]  # p, wss_x, wss_y; includes the closed seam


def verified_path(entry: PinnedFile) -> Path:
    path = (PROJECT_ROOT / entry["path"]).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError(f"Manifest path escapes project: {path}")
    if file_sha256_and_size(path) != (entry["sha256"], entry["bytes"]):
        raise ValueError(f"Content does not match the manifest: {path}")
    return path


def read_csv(path: Path, keys: set[Key]) -> dict[Key, dict[str, str]]:
    selected = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["sample_id"], row["fidelity_id"])
            if key in keys:
                if key in selected:
                    raise ValueError(f"Duplicate CSV entry: {key}")
                selected[key] = row
    if selected.keys() != keys:
        raise ValueError(f"Missing CSV entries: {sorted(keys - selected.keys())}")
    return selected


def inspect_schema(path: Path, csv_row: dict[str, str]) -> Record:
    datasets: dict[str, Record] = {}
    groups: set[str] = set()
    indices: dict[str, list[int]] = {}
    with h5py.File(path, "r") as h5:
        attrs = {key: str(h5.attrs.get_id(key).dtype) for key in h5.attrs}

        def visit(key: str, item: h5py.Dataset | h5py.Group) -> None:
            if isinstance(item, h5py.Group):
                groups.add(key)
                return
            values = np.asarray(item[()])
            numeric = values.dtype.kind in "biufc"
            datasets[key] = {
                "shape": list(item.shape),
                "dtype": str(item.dtype),
                "nan_count": int(np.count_nonzero(np.isnan(values)))
                if numeric
                else None,
                "inf_count": int(np.count_nonzero(np.isinf(values)))
                if numeric
                else None,
            }
            if key.startswith("channels/"):
                indices[key.removeprefix("channels/")] = values.tolist()
            if key == "data/edge_index":
                datasets[key]["indices_in_bounds"] = bool(
                    np.all((values >= 0) & (values < int(csv_row["n_nodes"])))
                )

        h5.visititems(visit)

    n = int(csv_row["n_nodes"])
    t, s, a, e = (
        datasets[k]["shape"][axis]
        for k, axis in (
            ("mesh/connectivity", 0),
            ("mesh/aero_line_connectivity", 0),
            ("mesh/aero_to_internal", 0),
            ("data/edge_index", 1),
        )
    )
    expected = {
        **{
            f"channels/{name}": ([len(columns)], "int64")
            for name, columns in CHANNELS.items()
        },
        "cond/fidelity_raw": ([], "float64"),
        "data/edge_index": ([2, e], "int64"),
        "data/fields": ([n, 13], "float64"),
        "mesh/connectivity": ([t, 3], "int32"),
        "mesh/aero_line_connectivity": ([s, 2], "int64"),
        "mesh/aero_line_length": ([s], "float64"),
        "mesh/aero_line_normals": ([s, 2], "float64"),
        "mesh/aero_to_internal": ([a], "int64"),
        "reference/cd_openfoam": ([], "float64"),
        "reference/cl_openfoam": ([], "float64"),
    }
    layout = {key: (info["shape"], info["dtype"]) for key, info in datasets.items()}
    exact = (
        layout == expected
        and indices == CHANNELS
        and groups == GROUPS
        and attrs.keys() == ROOT_ATTRIBUTES
    )
    finite = all(
        info["nan_count"] == info["inf_count"] == 0 for info in datasets.values()
    )
    return {
        "datasets": datasets,
        "groups": sorted(groups),
        "root_attribute_dtypes": attrs,
        "channel_indices": indices,
        "exact_pinned_schema": exact,
        "all_finite": finite,
    }


def bbox(coords: NDArray) -> list[float]:
    x, y = coords.T
    return [float(x.min()), float(x.max()), float(y.min()), float(y.max())]


def containment_margin(inner: list[float], outer: list[float]) -> float:
    return min(
        inner[0] - outer[0],
        outer[1] - inner[1],
        inner[2] - outer[2],
        outer[3] - inner[3],
    )


def inspect_mesh(sample: AirfoilSample) -> tuple[Record, Record, Surface]:
    mask = sample.on_surface[:, 0]
    sdf = sample.sdf[:, 0]
    mapping = sample.aero_to_internal
    edges = sample.aero_line_connectivity
    wall = np.flatnonzero(mask > 0.5)
    mask_only = np.setdiff1d(wall, mapping)
    mapping_only = np.setdiff1d(mapping, wall)
    wall_coords = sample.coords[mapping]
    ordered, s = surface_arc_length_order(wall_coords, edges, close_loop=True)
    wall_nodes = mapping[ordered]
    tangent = np.diff(sample.coords[wall_nodes], axis=0)
    length = np.linalg.norm(tangent, axis=1)
    outward = np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]
    # Match each stored segment to its orientation-independent edge in the CCW loop.
    ccw_edge = {tuple(sorted(pair)): i for i, pair in enumerate(pairwise(ordered))}
    edge_order = np.array([ccw_edge[tuple(sorted(pair))] for pair in edges])
    outward_dot = np.sum(outward[edge_order] * sample.aero_line_normals, axis=1)

    triangles = sample.connectivity
    areas = triangle_signed_areas(sample.coords, triangles)
    weights = nodal_area_weights(sample.coords, triangles)
    fluid_area = float(np.abs(areas).sum())
    weight_sum = float(weights.sum())
    # A complete, unclipped wall ring must coincide with one-sided triangle edges.
    mesh_edges = np.sort(
        np.concatenate(
            (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
        ),
        axis=1,
    )
    unique_edges, counts = np.unique(mesh_edges, axis=0, return_counts=True)
    boundary_edges = {tuple(pair) for pair in unique_edges[counts == 1]}
    mapped_edges = {tuple(sorted(pair)) for pair in mapping[edges]}
    body_box, domain_box = bbox(wall_coords), bbox(sample.coords)
    margin = containment_margin(body_box, domain_box)
    all_wall_edges_on_boundary = mapped_edges <= boundary_edges
    surface = {
        "on_surface_gt_half_count": int(wall.size),
        "mapping_count": int(mapping.size),
        "segment_count": len(edges),
        "counts_match": wall.size == mapping.size == len(edges),
        "unique_mapping_count": int(np.unique(mapping).size),
        "mask_only_indices": mask_only.tolist(),
        "mapping_only_indices": mapping_only.tolist(),
        "symmetric_difference_count": int(mask_only.size + mapping_only.size),
        "mask_unique_values": np.unique(mask).tolist(),
        "max_abs_sdf_on_mask_one": float(np.abs(sdf[mask == 1]).max()),
        "min_sdf_on_mask_zero": float(sdf[mask == 0].min()),
        "max_wss_norm_on_mask_zero": float(
            np.linalg.norm(sample.wss[mask == 0], axis=1).max()
        ),
        "body_bbox": body_box,
        "min_body_bbox_clearance": margin,
        "closed_loop_covers_all_wall_vertices": ordered.size == mapping.size + 1,
        "all_wall_edges_on_triangle_boundary": all_wall_edges_on_boundary,
        "wall_wholly_inside_clipping_bbox": margin > 0
        and all_wall_edges_on_boundary
        and ordered.size == mapping.size + 1,
        "total_surface_length": float(sample.aero_line_length.sum()),
        "coordinate_perimeter": float(length.sum()),
        "max_abs_segment_length_error": float(
            np.abs(length[edge_order] - sample.aero_line_length).max()
        ),
        "max_abs_normal_norm_error": float(
            np.abs(np.linalg.norm(sample.aero_line_normals, axis=1) - 1).max()
        ),
        "stored_vs_body_outward_normal_dot_range": [
            float(outward_dot.min()),
            float(outward_dot.max()),
        ],
    }
    mesh = {
        "domain_bbox": domain_box,
        "nodes": len(sample.coords),
        "triangles": len(triangles),
        "min_signed_area": float(areas.min()),
        "max_signed_area": float(areas.max()),
        "negative_signed_area_count": int(np.count_nonzero(areas < 0)),
        "zero_signed_area_count": int(np.count_nonzero(areas == 0)),
        "total_fluid_area": fluid_area,
        "nodal_weight_sum": weight_sum,
        "weight_sum_abs_error": abs(weight_sum - fluid_area),
        "min_nodal_weight": float(weights.min()),
        "negative_nodal_weight_count": int(np.count_nonzero(weights < 0)),
        "nonnegative_nodal_weights": bool(np.all(weights >= 0)),
        "weights_sum_to_fluid_area": math.isclose(
            weight_sum, fluid_area, rel_tol=AREA_RTOL
        ),
    }
    return (
        surface,
        mesh,
        Surface(s, np.column_stack((sample.p[wall_nodes], sample.wss[wall_nodes]))),
    )


def inspect_metadata(
    sample: AirfoilSample, row: dict[str, str], case: Record
) -> Record:
    meta = sample.metadata_json
    coeff = sample.coeff_ref_json or {}
    params = meta.get("simulation_params", {})
    aoa = math.radians(float(case["aoa_deg"]))
    expected_inlet = float(case["u_inf"]) * np.array([math.cos(aoa), math.sin(aoa)])
    return {
        "inlet_field_max_abs_error": float(np.abs(sample.u_in - expected_inlet).max()),
        "metadata_json_keys": sorted(meta),
        "coeff_ref_json_keys": sorted(coeff),
        "simulation_params_keys": sorted(params),
        "metadata_json": meta,
        "coeff_ref_json": sample.coeff_ref_json,
        "conditions_match_manifest_and_csv": all(
            float(params[h5_key])
            == float(case[manifest_key])
            == float(row[manifest_key])
            for h5_key, manifest_key in (
                ("Uinf", "u_inf"),
                ("aoa", "aoa_deg"),
                ("reynolds", "reynolds"),
            )
        ),
        "fidelity_raw_matches_csv": sample.fidelity_raw == float(row["fidelity_raw"]),
        "iterations": {
            "n_iter": params.get("n_iter"),
            "solver_last_time": meta.get("solver_last_time"),
            "coeff_ref_time": coeff.get("Time"),
        },
        "csv_rel_residual": row["rel_residual"] or None,
    }


def inspect_forces(sample: AirfoilSample, case: Record, row: dict[str, str]) -> Record:
    args = (
        sample.p,
        sample.wss,
        sample.aero_to_internal,
        sample.aero_line_connectivity,
        sample.aero_line_length,
        sample.aero_line_normals,
        float(case["u_inf"]),
        float(case["aoa_deg"]),
    )
    base = integrate_airfoil_forces(*args, normal_sign=1.0, wss_sign=-1.0)
    gauge_cd, gauge_cl = check_pressure_gauge_invariance(
        *args, delta_p=GAUGE_SHIFT, normal_sign=1.0, wss_sign=-1.0
    )
    cd, cl = sample.cd_openfoam, sample.cl_openfoam
    trials = []
    for normal_sign, wss_sign in ((1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (-1.0, 1.0)):
        f = (
            base
            if (normal_sign, wss_sign) == (1.0, -1.0)
            else integrate_airfoil_forces(
                *args, normal_sign=normal_sign, wss_sign=wss_sign
            )
        )
        trials.append(
            {
                "normal_sign": normal_sign,
                "wss_sign": wss_sign,
                "cd": f.cd_total,
                "cl": f.cl_total,
                "abs_err_cd": abs(f.cd_total - cd),
                "abs_err_cl": abs(f.cl_total - cl),
                "coefficient_residual_norm": math.hypot(
                    f.cd_total - cd, f.cl_total - cl
                ),
            }
        )
    coeff = sample.coeff_ref_json or {}
    return {
        "cd_reint": base.cd_total,
        "cd_of": cd,
        "abs_err_cd": abs(base.cd_total - cd),
        "rel_err_cd": abs(base.cd_total - cd) / abs(cd) if cd else None,
        "signed_err_cd": base.cd_total - cd,
        "cl_reint": base.cl_total,
        "cl_of": cl,
        "abs_err_cl": abs(base.cl_total - cl),
        "rel_err_cl": abs(base.cl_total - cl) / abs(cl) if cl else None,
        "signed_err_cl": base.cl_total - cl,
        "cd_pressure": base.cd_pressure,
        "cd_viscous": base.cd_viscous,
        "cl_pressure": base.cl_pressure,
        "cl_viscous": base.cl_viscous,
        "normal_balance_norm": base.normal_balance_norm,
        "gauge_invariance_cd": gauge_cd,
        "gauge_invariance_cl": gauge_cl,
        "gauge_invariance_pass": max(gauge_cd, gauge_cl) <= GAUGE_ATOL,
        "reference_coefficient_sources_agree": (
            cd
            == float(row["cd_openfoam"])
            == sample.metadata_json.get("cd")
            == coeff.get("Cd")
            and cl
            == float(row["cl_openfoam"])
            == sample.metadata_json.get("cl")
            == coeff.get("Cl")
        ),
        "sign_trials": trials,
        "default_signs_best_joint_match": min(
            trials, key=lambda trial: trial["coefficient_residual_norm"]
        )
        == trials[0],
    }


def surface_errors(curve: Surface, ref: Surface, row: dict[str, str]) -> Record:
    # Interpolate with both seam endpoints, but use each level-10 node once in the norm.
    s10 = ref.s[:-1]
    interp = np.column_stack(
        [np.interp(s10, curve.s, column) for column in curve.fields.T]
    )
    weights = np.ones_like(s10)
    target = ref.fields[:-1]
    results = {}
    for name, col in (("p", 0), ("wss", slice(1, None)), ("wss_x", 1)):
        error = weighted_rel_l2(interp[:, col], target[:, col], weights)
        results[f"surface_rel_l2_error_{name}"] = error
        if name != "wss_x":
            csv_error = float(row[f"rel_l2_error_{name}"])
            results[f"csv_rel_l2_error_{name}"] = csv_error
            results[f"surface_minus_csv_{name}"] = error - csv_error
            results[f"csv_to_surface_ratio_{name}"] = (
                csv_error / error if error else None
            )
    magnitude_error = weighted_rel_l2(
        np.linalg.norm(interp[:, 1:], axis=1),
        np.linalg.norm(target[:, 1:], axis=1),
        weights,
    )
    results["surface_rel_l2_error_wss_magnitude"] = magnitude_error
    csv_wss = results["csv_rel_l2_error_wss"]
    results["surface_minus_csv_wss_magnitude"] = magnitude_error - csv_wss
    results["csv_to_surface_ratio_wss_magnitude"] = (
        csv_wss / magnitude_error if magnitude_error else None
    )
    return results


def new_figure(
    rows: int, columns: int, size: tuple[float, float]
) -> tuple[Figure, NDArray]:
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, np.asarray(fig.subplots(rows, columns, squeeze=False))


def native_triangles(sample: AirfoilSample) -> Triangulation:
    # Matplotlib expects CCW triangles; reverse only for plotting, not for the audit.
    triangles = sample.connectivity.copy()
    clockwise = triangle_signed_areas(sample.coords, triangles) < 0
    triangles[clockwise] = triangles[clockwise, ::-1]
    return Triangulation(*sample.coords.T, triangles=triangles)


def plot_meshes(samples: dict[Key, AirfoilSample]) -> None:
    fig, axes = new_figure(2, 2, (11, 7.5))
    fig.suptitle("01875: native meshes near the airfoil (AoA 11.038 degrees)")
    xmin, xmax, ymin, ymax = ZOOM
    for ax, level in zip(axes.flat, PILOT_LEVELS, strict=True):
        sample = samples["01875", level]
        tri = native_triangles(sample)
        x, y = sample.coords[tri.triangles].transpose(2, 0, 1)
        tri.set_mask(
            (x.max(1) < xmin)
            | (x.min(1) > xmax)
            | (y.max(1) < ymin)
            | (y.min(1) > ymax)
        )
        ax.triplot(tri, color="#264653", lw=0.25)
        ax.set(
            xlim=(xmin, xmax),
            ylim=(ymin, ymax),
            aspect="equal",
            xlabel="x",
            ylabel="y",
            title=f"{level}: {len(sample.coords):,} nodes, {len(sample.connectivity):,} triangles",
        )
    fig.savefig(OUTPUT / RESULTS[0], dpi=160)


def plot_fields(samples: dict[Key, AirfoilSample]) -> Record:
    fig, axes = new_figure(2, 4, (15, 6))
    fig.suptitle(
        "00560: native reference fields (airfoil zoom; shared full-mesh limits)"
    )
    levels = [samples["00560", level] for level in PILOT_LEVELS]
    tris = [native_triangles(sample) for sample in levels]
    limits = {}
    for i, (field, label, cmap) in enumerate(
        (("u_x", "$u_x$ [m/s]", "viridis"), ("p", "$p$ [m$^2$/s$^2$]", "coolwarm"))
    ):
        fields = [
            sample.u[:, 0] if field == "u_x" else sample.p[:, 0] for sample in levels
        ]
        low, high = (
            min(float(arr.min()) for arr in fields),
            max(float(arr.max()) for arr in fields),
        )
        limits[field] = [low, high]
        norm = Normalize(vmin=low, vmax=high)
        for ax, tri, array, level in zip(
            axes[i], tris, fields, PILOT_LEVELS, strict=True
        ):
            ax.tripcolor(tri, array, shading="gouraud", cmap=cmap, norm=norm)
            ax.set(xlim=ZOOM[:2], ylim=ZOOM[2:], aspect="equal", xlabel="x", ylabel="y")
            if i == 0:
                ax.set_title(f"Level {level}")
        fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
            ax=axes[i].tolist(),
            label=label,
        )
    fig.savefig(OUTPUT / RESULTS[1], dpi=160)
    return limits


def plot_surfaces(case_ids: list[str], curves: dict[Key, Surface]) -> None:
    fig, axes = new_figure(len(case_ids), 2, (11, 10.5))
    fig.suptitle(
        "Surface fields: normalized arc length, counterclockwise from trailing edge"
    )
    for i, case_id in enumerate(case_ids):
        for j, label in enumerate(("p", "wss_x")):
            ax = axes[i, j]
            for level in PILOT_LEVELS:
                curve = curves[case_id, level]
                ax.plot(curve.s, curve.fields[:, j], lw=1.1, label=level)
            ax.set(xlim=(0, 1), ylabel=f"{label} [m$^2$/s$^2$]", title=case_id)
            ax.grid(alpha=0.2)
            if i == len(case_ids) - 1:
                ax.set_xlabel("Normalized arc length s")
    axes[0, 0].legend(title="Level", ncol=len(PILOT_LEVELS), fontsize="small")
    fig.savefig(OUTPUT / RESULTS[2], dpi=160)


def plot_forces(case_ids: list[str], reports: dict[Key, Record]) -> None:
    fig, axes = new_figure(len(case_ids), 2, (11.5, 11))
    fig.suptitle("OpenFOAM vs. nodal reintegration (normal = +1, WSS = -1)")
    for i, case_id in enumerate(case_ids):
        values = [reports[case_id, level]["forces"] for level in PILOT_LEVELS]
        for j, coefficient in enumerate(("cd", "cl")):
            ax = axes[i, j]
            for suffix, fmt, label in (
                ("of", "ko", "OpenFOAM"),
                ("reint", "C0x-", "Reintegrated"),
                ("pressure", "C1s--", "Pressure"),
                ("viscous", "C2^:", "Viscous"),
            ):
                ax.plot(
                    PILOT_LEVELS,
                    [f[f"{coefficient}_{suffix}"] for f in values],
                    fmt,
                    lw=1.05,
                    label=label,
                )
            ax.set(ylabel=f"$C_{coefficient[-1]}$", title=case_id)
            ax.grid(alpha=0.2)
            ax.text(
                0.98,
                0.96,
                f"max |residual| = {max(f[f'abs_err_{coefficient}'] for f in values):.2e}",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize="small",
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
            ax.margins(y=0.18)
            if i == len(case_ids) - 1:
                ax.set_xlabel("Fidelity level")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4)
    fig.savefig(OUTPUT / RESULTS[3], dpi=160)


def summarize(reports: dict[Key, Record], common_box: list[float]) -> Record:
    entries = list(reports.values())
    nonref = [
        record["surface_errors_vs_10"]
        for (_, level), record in reports.items()
        if level != "10"
    ]
    return {
        "hdf5_files_audited": len(entries),
        "all_exact_pinned_schema_and_finite": all(
            r["schema"]["exact_pinned_schema"] and r["schema"]["all_finite"]
            for r in entries
        ),
        "all_masks_match_mapping": all(
            r["surface"]["counts_match"]
            and not r["surface"]["symmetric_difference_count"]
            for r in entries
        ),
        "all_wall_rings_complete_and_inside_clipping_bbox": all(
            r["surface"]["wall_wholly_inside_clipping_bbox"] for r in entries
        ),
        "min_body_clearance_to_common_bbox": min(
            containment_margin(r["surface"]["body_bbox"], common_box) for r in entries
        ),
        "all_weights_nonnegative_and_sum_to_area": all(
            r["mesh"]["nonnegative_nodal_weights"]
            and r["mesh"]["weights_sum_to_fluid_area"]
            for r in entries
        ),
        "all_default_force_signs_best_joint_match": all(
            r["forces"]["default_signs_best_joint_match"] for r in entries
        ),
        "all_gauge_invariance_checks_pass": all(
            r["forces"]["gauge_invariance_pass"] for r in entries
        ),
        "all_reintegrated_cd_above_openfoam": all(
            r["forces"]["signed_err_cd"] > 0 for r in entries
        ),
        "nonreference_csv_to_surface_wss_magnitude_ratio_range": [
            min(r["csv_to_surface_ratio_wss_magnitude"] for r in nonref),
            max(r["csv_to_surface_ratio_wss_magnitude"] for r in nonref),
        ],
    }


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cases = {item["sample_id"]: item for item in manifest["pilot_cases"]}
    expected = {(case_id, level) for case_id in cases for level in PILOT_LEVELS}
    if (
        len(cases) != 4
        or tuple(manifest["pilot_levels"]) != PILOT_LEVELS
        or len(manifest["files"]) != 16
    ):
        raise ValueError("Expected the four-case, 16-file Stage 1 pilot manifest")
    rows = read_csv(verified_path(manifest["metadata_file"]), expected)
    samples: dict[Key, AirfoilSample] = {}
    curves: dict[Key, Surface] = {}
    reports: dict[Key, Record] = {}
    for entry in manifest["files"]:
        path = verified_path(entry)
        key = (path.parent.name, path.stem)
        if key not in expected or key in reports:
            raise ValueError(f"Unexpected or duplicate pilot file {path}")
        case, row = cases[key[0]], rows[key]
        schema = inspect_schema(path, row)
        if not schema["exact_pinned_schema"] or not schema["all_finite"]:
            raise ValueError(f"Invalid pinned HDF5 schema or data in {path}: {schema}")
        sample = load_airfoil_hdf5(path)
        if (sample.sample_id, sample.fidelity_id) != key:
            raise ValueError(f"HDF5 ID does not match manifest path: {path}")
        surface, mesh, curves[key] = inspect_mesh(sample)
        reports[key] = {
            "sample_id": key[0],
            "fidelity_id": key[1],
            "file": entry,
            "schema": schema,
            "surface": surface,
            "mesh": mesh,
            "metadata": inspect_metadata(sample, row, case),
            "forces": inspect_forces(sample, case, row),
        }
        if key[0] in {"00560", "01875"}:
            samples[key] = sample
        print(
            f"Audited {key[0]}/{key[1]}: {mesh['nodes']:,} nodes, {mesh['triangles']:,} triangles",
            flush=True,
        )
    if reports.keys() != expected:
        raise ValueError(f"Missing pilot files: {sorted(expected - reports.keys())}")
    for key, record in reports.items():
        record["surface_errors_vs_10"] = surface_errors(
            curves[key], curves[key[0], "10"], rows[key]
        )

    bbox_columns = list(
        zip(
            *(record["mesh"]["domain_bbox"] for record in reports.values()), strict=True
        )
    )
    common_box = [
        max(bbox_columns[0]),
        min(bbox_columns[1]),
        max(bbox_columns[2]),
        min(bbox_columns[3]),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_meshes(samples)
    limits = plot_fields(samples)
    plot_surfaces(list(cases), curves)
    plot_forces(list(cases), reports)
    upstream = "https://github.com/psetinek/multi-fidelity-neural-surrogates/blob/f5a5f77111aabb11cf93dbebbf87bf0d4d98742c/mesh/data_generation/airfoil/"
    report = {
        "report_version": 1,
        "dataset_repo": manifest["dataset_repo"],
        "dataset_revision": manifest["dataset_revision"],
        "manifest": MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
        "metadata_csv": manifest["metadata_file"],
        "pilot_cases": list(cases.values()),
        "pilot_levels": PILOT_LEVELS,
        "summary": summarize(reports, common_box),
        "common_domain_bbox": common_box,
        "method": {
            "bbox_order": ["x_min", "x_max", "y_min", "y_max"],
            "common_domain_bbox": "Exact intersection of realized mesh bounding boxes, not an exact polygonal overlap or a guarantee of fluid coverage.",
            "upstream_nominal_clipping_bbox": [-2, 4, -1.5, 1.5],
            "upstream_export_source": upstream + "postprocessing_parallel.py",
            "upstream_csv_errors_source": upstream
            + "postprocessing_parallel_error_calculation.py",
            "surface_error": "Linear interpolation on the closed CCW normalized arc-length loop from the trailing edge. Evaluate at distinct level-10 wall vertices with a uniform-nodal relative L2 norm (not arc-length weighted). WSS is compared as a two-component vector and as the magnitude of the interpolated vector.",
            "csv_error": "Upstream probes candidate raw internal VTU on valid reference points (volume for p; near-zero reference velocity for WSS magnitude), not along the wall loop. Off-wall zero WSS makes volume interpolation liable to attenuation near a mismatched wall; no raw VTU replay was performed.",
            "force_integration": "Kinematic pressure and WSS; nodal endpoint averages along the closed line mesh, unit reference chord, stored normals (+1), stored WSS (-1). OpenFOAM forceCoeffs uses original wall faces; point export and line quadrature can account for residuals but cannot be decomposed without face data.",
            "force_sign_score": "Euclidean norm of the joint (Cd, Cl) residual; all four signs tested, no absolute agreement tolerance assumed.",
            "pressure_gauge_shift": GAUGE_SHIFT,
            "pressure_gauge_abs_tolerance": GAUGE_ATOL,
            "nodal_area_sum_rel_tolerance": AREA_RTOL,
        },
        "figures": list(RESULTS),
        "reference_field_color_limits": limits,
        "files": list(reports.values()),
    }
    path = OUTPUT / "stage1_audit_report.json"
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {path} and {len(RESULTS)} figures")


if __name__ == "__main__":
    main()
