"""CPU-only end-to-end unit tests for the Stage 5 baseline evaluation script."""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra_dir in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    extra_str = str(extra_dir)
    if extra_str not in sys.path:
        sys.path.insert(0, extra_str)

import stage5_evaluate_baseline
from data.download import file_sha256_and_size
from data.hdf5_io import load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from models.transolver import AirfoilTransolver, TransolverConfig
from physics.forces import integrate_airfoil_forces

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _write_synthetic_airfoil_h5(
    path: Path,
    *,
    level: str,
    fidelity_raw: float,
    n_theta: int,
    n_rings: int,
    u_inf: float,
    aoa_deg: float,
    case_offset: float,
    level_perturbation: float,
) -> tuple[int, int, float, float]:
    """Create a valid multi-ring airfoil-like mesh HDF5 covering all 3 physical regions."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    # Radial interpolation fractions: ring 0 on wall, ring 1 inside near_wall (sdf <= 0.05),
    # remaining rings spanning wake (x >= 1.0, |y| <= 0.5) and far_field.
    radii = np.concatenate(
        (
            np.array([0.0, 0.012], dtype=np.float64),
            np.geomspace(0.06, 1.0, n_rings - 1, dtype=np.float64),
        )
    )
    total_rings = len(radii)

    inner_x = 0.5 + 0.45 * np.cos(angles)
    inner_y = 0.08 * np.sin(angles)
    outer_x = 1.0 + 3.4 * np.cos(angles)
    outer_y = 1.9 * np.sin(angles)

    ring_coords = []
    for t in radii:
        rx = (1.0 - t) * inner_x + t * outer_x
        ry = (1.0 - t) * inner_y + t * outer_y
        ring_coords.append(np.column_stack((rx, ry)))
    coords = np.vstack(ring_coords)
    n_nodes = coords.shape[0]

    # Build clean non-overlapping triangulation between consecutive concentric rings.
    tris = []
    for r in range(total_rings - 1):
        base = r * n_theta
        nxt_base = (r + 1) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            # Use clockwise winding to exercise CCW orientation enforcement.
            tris.append([base + i, nxt_base + j, nxt_base + i])
            tris.append([base + i, base + j, nxt_base + j])
    connectivity = np.asarray(tris, dtype=np.int64)

    aero_to_internal = np.arange(n_theta, dtype=np.int64)
    aero_line_connectivity = np.column_stack(
        (np.arange(n_theta, dtype=np.int64), (np.arange(n_theta) + 1) % n_theta)
    )
    wall_coords = coords[aero_to_internal]
    edges = (
        wall_coords[aero_line_connectivity[:, 1]]
        - wall_coords[aero_line_connectivity[:, 0]]
    )
    aero_line_length = np.linalg.norm(edges, axis=1)
    # Inward-pointing normals matching real OpenFOAM dataset convention.
    aero_line_normals = (
        np.column_stack((-edges[:, 1], edges[:, 0])) / aero_line_length[:, None]
    )

    on_surface = np.zeros((n_nodes, 1), dtype=np.float64)
    on_surface[aero_to_internal, 0] = 1.0

    # Euclidean distance to the inner airfoil polyline vertices (exact 0 on wall).
    dists = np.linalg.norm(coords[:, None, :] - wall_coords[None, :, :], axis=-1)
    sdf = np.min(dists, axis=1, keepdims=True)
    sdf[aero_to_internal, 0] = 0.0

    normals = np.zeros((n_nodes, 2), dtype=np.float64)
    normals[aero_to_internal] = aero_line_normals

    aoa_rad = math.radians(aoa_deg)
    u_in_vec = np.array(
        [u_inf * math.cos(aoa_rad), u_inf * math.sin(aoa_rad)], dtype=np.float64
    )
    u_in = np.tile(u_in_vec, (n_nodes, 1))

    x = coords[:, 0]
    y = coords[:, 1]
    u_x = (
        u_inf * math.cos(aoa_rad)
        + 1.8 * np.sin(0.8 * x + case_offset)
        - 0.7 * y
        + level_perturbation * (0.4 + 0.15 * x)
    )
    u_y = (
        u_inf * math.sin(aoa_rad)
        + 0.9 * np.cos(0.7 * x - case_offset)
        + 0.5 * y
        - level_perturbation * 0.25
    )
    p = (
        12.0
        + 4.5 * x
        - 3.8 * y
        + 1.5 * case_offset
        + level_perturbation * (1.2 - 0.5 * y)
    )[:, None]
    wss = np.zeros((n_nodes, 2), dtype=np.float64)
    wss[aero_to_internal, 0] = (
        -2.2 - 0.4 * wall_coords[:, 0] - 0.2 * case_offset + level_perturbation * 0.15
    )
    wss[aero_to_internal, 1] = 0.3 + 0.6 * wall_coords[:, 1]

    gt_forces = integrate_airfoil_forces(
        p_internal=p[:, 0],
        wss_internal=wss,
        aero_to_internal=aero_to_internal,
        aero_line_connectivity=aero_line_connectivity,
        aero_line_length=aero_line_length,
        aero_line_normals=aero_line_normals,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
    )
    cd_of = float(gt_forces.cd_total + 0.0002 * (1.0 + level_perturbation))
    cl_of = float(gt_forces.cl_total - 0.0015 * (1.0 + level_perturbation))

    fields = np.concatenate(
        (coords, u_in, sdf, normals, on_surface, np.column_stack((u_x, u_y)), p, wss),
        axis=1,
    ).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("data/fields", data=fields)
        h5.create_dataset("channels/coords", data=np.array([0, 1], dtype=np.int64))
        h5.create_dataset("channels/u_in", data=np.array([2, 3], dtype=np.int64))
        h5.create_dataset("channels/sdf", data=np.array([4], dtype=np.int64))
        h5.create_dataset("channels/normals", data=np.array([5, 6], dtype=np.int64))
        h5.create_dataset("channels/on_surface", data=np.array([7], dtype=np.int64))
        h5.create_dataset("channels/u", data=np.array([8, 9], dtype=np.int64))
        h5.create_dataset("channels/p", data=np.array([10], dtype=np.int64))
        h5.create_dataset("channels/wss", data=np.array([11, 12], dtype=np.int64))
        h5.create_dataset("cond/fidelity_raw", data=np.float64(fidelity_raw))
        h5.create_dataset("mesh/connectivity", data=connectivity)
        h5.create_dataset("mesh/aero_line_connectivity", data=aero_line_connectivity)
        h5.create_dataset("mesh/aero_line_length", data=aero_line_length)
        h5.create_dataset("mesh/aero_line_normals", data=aero_line_normals)
        h5.create_dataset("mesh/aero_to_internal", data=aero_to_internal)
        h5.create_dataset("reference/cd_openfoam", data=np.float64(cd_of))
        h5.create_dataset("reference/cl_openfoam", data=np.float64(cl_of))
        h5.attrs["metadata_json"] = json.dumps(
            {
                "fidelity_id": level,
                "simulation_params": {"Uinf": u_inf, "aoa": aoa_deg},
            }
        )

    return n_nodes, n_theta, cd_of, cl_of


def _assert_finite_tree(obj: Any, path: str = "root") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite number at {path}: {obj!r}"
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{path}.{k}")
        return
    if isinstance(obj, Sequence):
        for idx, v in enumerate(obj):
            _assert_finite_tree(v, f"{path}[{idx}]")


def _run_end_to_end_cpu_check(tmp_path: Path) -> None:
    """Verify full Stage 5 pipeline on CPU with 2 synthetic cases x 3 mesh levels."""
    dataset_root = tmp_path / "workspace"
    run_dir = tmp_path / "run_baseline_cpu"
    out_dir = tmp_path / "stage5_out"
    run_dir.mkdir(parents=True, exist_ok=True)

    case_specs = [
        {
            "sample_id": "90001",
            "case_id": "synth_case_90001_naca2412",
            "naca_code": "2412",
            "naca_family": "4-digit",
            "reynolds": 3.2e6,
            "aoa_deg": 4.0,
            "u_inf": 48.0,
            "offset": 0.2,
        },
        {
            "sample_id": "90002",
            "case_id": "synth_case_90002_naca23015",
            "naca_code": "23015",
            "naca_family": "5-digit",
            "reynolds": 4.7e6,
            "aoa_deg": 9.5,
            "u_inf": 64.0,
            "offset": 0.85,
        },
    ]
    level_specs = {
        "00": {"fidelity_raw": 0.0, "n_theta": 16, "n_rings": 4, "perturb": 0.45},
        "07": {"fidelity_raw": 0.7, "n_theta": 20, "n_rings": 5, "perturb": 0.10},
        "09": {"fidelity_raw": 0.9, "n_theta": 24, "n_rings": 6, "perturb": 0.00},
    }

    file_entries: list[dict[str, Any]] = []
    lvl07_samples = []
    for case in case_specs:
        sid = str(case["sample_id"])
        for lvl, lspec in level_specs.items():
            rel = f"datasets/multi-fidelity-airfoil/{sid}/{lvl}.h5"
            h5_path = dataset_root / rel
            n_nodes, n_surf, cd_of, cl_of = _write_synthetic_airfoil_h5(
                h5_path,
                level=lvl,
                fidelity_raw=float(lspec["fidelity_raw"]),
                n_theta=int(lspec["n_theta"]),
                n_rings=int(lspec["n_rings"]),
                u_inf=float(case["u_inf"]),
                aoa_deg=float(case["aoa_deg"]),
                case_offset=float(case["offset"]),
                level_perturbation=float(lspec["perturb"]),
            )
            sha, n_bytes = file_sha256_and_size(h5_path)
            file_entries.append(
                {
                    "relative_path": rel,
                    "bytes": n_bytes,
                    "sha256": sha,
                    "n_nodes": n_nodes,
                    "n_surface_nodes": n_surf,
                    "cd_openfoam": cd_of,
                    "cl_openfoam": cl_of,
                }
            )
            if lvl == "07":
                lvl07_samples.append(load_airfoil_hdf5(h5_path))

    # Build tiny synthetic Stage 4 artifacts (normalizer, frozen checkpoint, run_record).
    normalizer = AirfoilNormalizer.fit(lvl07_samples)
    normalizer.save_json(run_dir / "normalizer.json")

    torch.manual_seed(123)
    model_cfg = TransolverConfig(
        num_layers=2,
        hidden_dim=16,
        num_heads=2,
        slice_num=8,
        pos_embed_dim=16,
        cond_dim=8,
        gradient_checkpointing=False,
    )
    model = AirfoilTransolver(model_cfg)
    checkpoint = {
        "config": {"run_id": "synth_baseline_seed43", "seed": 43, "device": "cpu"},
        "model_config": asdict(model_cfg),
        "model": model.state_dict(),
        "step": 100,
        "best_step": 100,
        "best_val_loss": 0.25,
        "manifest_meta": {"split_seed": 202603},
    }
    torch.save(checkpoint, run_dir / "best_checkpoint.pt")
    (run_dir / "run_record.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "run_id": "synth_baseline_seed43",
                "best_step": 100,
                "best_val_loss": 0.25,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest_path = tmp_path / "stage3_split_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "dataset_repo": "psetinek/multi-fidelity-airfoil",
                "dataset_revision": "bd26bb81374b828cc35bc5b18a1bd5165148c9f3",
                "split_seed": 202603,
                "levels": {
                    "coarse": "00",
                    "medium": "07",
                    "finer": "09",
                    "train": "07",
                },
                "partitions": {
                    "val": [
                        {k: v for k, v in case.items() if k != "offset"}
                        for case in case_specs
                    ],
                    "test": [],
                },
                "files": file_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    protocol_path = tmp_path / "stage3_eval_protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "protocol_version": "stage3-eval-v1",
                "mesh_levels": {
                    "triplet": ["00", "07", "09"],
                    "coarse": "00",
                    "medium_train": "07",
                    "finer": "09",
                    "cross_mesh_pairs": [["00", "07"], ["07", "09"], ["00", "09"]],
                },
                "conditioning": {
                    "decision_id": "D010",
                    "strategy": "fixed_at_training_level",
                    "fixed_fidelity_raw": 0.7,
                    "applied_to_eval_levels": ["00", "07", "09"],
                },
                "splits": {"val_cases": 2, "test_cases": 0},
                "common_domain": {
                    "volume_grid": {
                        "x_bounds": [-1.9, 3.9],
                        "y_bounds": [-1.4, 1.4],
                        "nx": 30,
                        "ny": 16,
                    },
                    "surface_arc_grid": {"n_grid": 64},
                },
                "training_budget": {"cuda_per_process_memory_fraction": 0.8},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Track fidelity conditioning passed to model.forward and forbid normalizer refit.
    observed_fidelities: list[float] = []
    orig_forward = AirfoilTransolver.forward

    def spy_forward(
        self: AirfoilTransolver,
        coords: torch.Tensor,
        features: torch.Tensor,
        node_mask: torch.Tensor,
        fidelity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert fidelity is not None
        observed_fidelities.extend(
            float(v) for v in fidelity.detach().cpu().reshape(-1).tolist()
        )
        return orig_forward(self, coords, features, node_mask, fidelity)

    with (
        patch.object(
            AirfoilNormalizer,
            "fit",
            side_effect=AssertionError("normalizer must never be refit"),
        ),
        patch.object(AirfoilTransolver, "forward", spy_forward),
    ):
        exit_code = stage5_evaluate_baseline.main(
            [
                "--run-dir",
                str(run_dir),
                "--partition",
                "val",
                "--out-dir",
                str(out_dir),
                "--device",
                "cpu",
                "--no-bf16",
                "--manifest-path",
                str(manifest_path),
                "--protocol-path",
                str(protocol_path),
                "--dataset-root",
                str(dataset_root),
            ]
        )

    assert exit_code == 0

    # Conditioning held fixed at 0.7 for every forward pass (all 3 levels).
    assert len(observed_fidelities) >= 6
    assert all(math.isclose(f, 0.7, abs_tol=1e-6) for f in observed_fidelities)

    # Verify all required output files exist and are non-empty.
    summary_path = out_dir / "stage5_summary.json"
    csv_a_path = out_dir / "per_case_metric_a.csv"
    csv_bc_path = out_dir / "per_case_metric_bc.csv"
    png_names = (
        "metric_abc_overview.png",
        "region_breakdown_metric_a.png",
        "representative_fields_and_surface.png",
        "load_scatter_cd_cl.png",
    )
    for req_file in (summary_path, csv_a_path, csv_bc_path):
        assert req_file.is_file() and req_file.stat().st_size > 0
    for png_name in png_names:
        png_path = out_dir / png_name
        assert png_path.is_file() and png_path.stat().st_size > 1000
        assert png_path.read_bytes().startswith(_PNG_MAGIC)

    # Verify summary JSON schema, strict A/B/C/vs_finer_ref_09 separation, and zero NaN/Inf.
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _assert_finite_tree(summary)
    assert summary["run_id"] == "synth_baseline_seed43"
    assert summary["partition"] == "val"
    assert summary["n_cases"] == 2
    assert summary["runtime"]["device"] == "cpu"
    assert summary["runtime"]["precision"] == "fp32"
    assert summary["conditioning"]["fixed_fidelity_raw"] == 0.7

    assert set(summary["metric_a_native_accuracy"]) == {"00", "07", "09"}
    assert set(summary["metric_a_paired_changes_vs_07"]) == {
        "00_minus_07",
        "09_minus_07",
    }
    assert set(summary["metric_b_cross_mesh_pred_consistency"]) == {
        "00_vs_07",
        "07_vs_09",
        "00_vs_09",
    }
    assert set(summary["metric_c_cfd_reference_differences"]) == {
        "00_vs_07",
        "07_vs_09",
        "00_vs_09",
    }
    assert set(summary["paired_b_minus_c"]) == {"00_vs_07", "07_vs_09", "00_vs_09"}
    assert set(summary["vs_finer_ref_09"]) == {
        "pred_00_vs_cfd_09",
        "pred_07_vs_cfd_09",
        "pred_09_vs_cfd_09",
    }

    for lvl in ("00", "07", "09"):
        agg_a = summary["metric_a_native_accuracy"][lvl]
        for key in (
            "volume_weighted_rel_l2",
            "surface_weighted_rel_l2",
            "region_near_wall_weighted_rel_l2",
            "region_wake_weighted_rel_l2",
            "region_far_field_weighted_rel_l2",
            "abs_err_cd_vs_of",
            "abs_err_cl_vs_of",
            "abs_err_cd_vs_gt_reint",
            "abs_err_cl_vs_gt_reint",
        ):
            assert set(agg_a[key]) >= {"mean", "median", "std", "p10", "p90", "n"}
            assert agg_a[key]["n"] == 2.0

    # Deterministic representative cases: 2 distinct cases labeled median and p90.
    rep_cases = summary["representative_cases"]["cases"]
    assert [c["role"] for c in rep_cases] == ["median", "p90"]
    assert len({c["sample_id"] for c in rep_cases}) == 2

    # Verify per-case CSV row counts, group separation, and finite values.
    with csv_a_path.open(encoding="utf-8", newline="") as handle:
        rows_a = list(csv.DictReader(handle))
    assert len(rows_a) == 2 * 3
    assert {row["level"] for row in rows_a} == {"00", "07", "09"}
    for row in rows_a:
        for val in row.values():
            assert val not in ("", "nan", "NaN", "inf", "-inf")

    with csv_bc_path.open(encoding="utf-8", newline="") as handle:
        rows_bc = list(csv.DictReader(handle))
    assert len(rows_bc) == 2 * (3 + 3 + 3)
    assert {row["metric_group"] for row in rows_bc} == {
        "metric_b_pred_consistency",
        "metric_c_cfd_reference_diff",
        "vs_finer_ref_09",
    }
    for row in rows_bc:
        for val in row.values():
            assert val not in ("", "nan", "NaN", "inf", "-inf")


class TestStage5EvalScript(unittest.TestCase):
    """CPU-only end-to-end verification of stage5_evaluate_baseline.py."""

    def test_stage5_eval_script_end_to_end_cpu(self) -> None:
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                _run_end_to_end_cpu_check(Path(tmp_dir))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    unittest.main()
