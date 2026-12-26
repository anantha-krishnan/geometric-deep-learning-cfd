"""Compare frozen baseline and H3 wall errors on level-07 validation meshes."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import file_sha256_and_size
from data.normalization import AirfoilNormalizer
from eval.metrics import _extract_freestream_conditions, sample_physical_targets
from models.transolver import AirfoilTransolver, TransolverConfig
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from stage7a_diagnose_h1 import BASELINE
from stage7c_xray_h3 import RUN, validation_index
from train.trainer import git_provenance

FLOOR = 1e-6
CAP = 0.12
CHANNELS = ("p", "wss_x", "wss_y")
REGIONS = ("total", "LE", "mid", "TE", "mid_upper", "mid_lower")


def wall_weights(
    xy: np.ndarray, edges: np.ndarray, lengths: np.ndarray
) -> tuple[dict[str, tuple[np.ndarray, int]], str]:
    """Clip native segments at x/c boundaries and lump linear basis functions."""
    n = len(xy)
    if (
        n < 3
        or edges.shape != (n, 2)
        or lengths.shape != (n,)
        or np.any((edges < 0) | (edges >= n))
        or np.any(edges[:, 0] == edges[:, 1])
        or len(np.unique(np.sort(edges, axis=1), axis=0)) != n
        or not np.all(np.isfinite(xy))
        or not np.all(np.isfinite(lengths) & (lengths > 0))
        or not np.allclose(
            lengths,
            np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1),
            rtol=1e-7,
            atol=1e-12,
        )
    ):
        raise ValueError("Invalid native wall geometry or arc weights")
    adjacency: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    if any(len(neighbors) != 2 for neighbors in adjacency):
        raise ValueError("Expected a degree-two wall cycle")
    visited, pending = {0}, [0]
    while pending:
        for nxt in adjacency[pending.pop()]:
            if nxt not in visited:
                visited.add(nxt)
                pending.append(nxt)
    if len(visited) != n:
        raise ValueError("Disconnected wall cycles")

    x0, x1 = xy[edges, 0].T
    y0, y1 = xy[edges, 1].T
    dx = x1 - x0
    nonvertical = dx != 0

    def clip(low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        # Vertical edges at either boundary belong to mid, not LE or TE.
        div = np.where(nonvertical, dx, 1)
        a, b = (low - x0) / div, (high - x0) / div
        start, end = np.clip(np.minimum(a, b), 0, 1), np.clip(np.maximum(a, b), 0, 1)
        inside = (x0 >= low if low == 0.1 else x0 > low) & (
            x0 <= high if high == 0.8 else x0 < high
        )
        return np.where(nonvertical, start, 0), np.where(nonvertical, end, inside)

    def lump(
        start: np.ndarray, end: np.ndarray, mask: bool | np.ndarray = True
    ) -> tuple[np.ndarray, int]:
        ds = lengths * (end - start) * mask
        wb = ds * (start + end) * 0.5
        w = np.bincount(edges[:, 0], weights=ds - wb, minlength=n)
        w += np.bincount(edges[:, 1], weights=wb, minlength=n)
        return w, int(np.count_nonzero(ds > 0))

    mid = clip(0.1, 0.8)
    weights = {
        "total": lump(np.zeros(n), np.ones(n)),
        "LE": lump(*clip(-np.inf, 0.1)),
        "mid": lump(*mid),
        "TE": lump(*clip(0.8, np.inf)),
    }
    if not np.allclose(
        sum(weights[k][0] for k in ("LE", "mid", "TE")),
        weights["total"][0],
        rtol=1e-10,
        atol=1e-14,
    ):
        raise RuntimeError("Chord bin weights fail to partition wall weights")

    # Use connected edges at the same x, not the sign of vertex y. Each slab
    # must have two ordered, strictly separated intersections over its full width.
    active = mid[1] > mid[0]
    breaks = np.unique(np.r_[0.1, np.clip(xy[:, 0], 0.1, 0.8), 0.8])
    labels = np.zeros(n, dtype=np.int8)
    if not np.any(active):
        return weights, "absent_mid"
    if np.any(active & ~nonvertical):
        return weights, "ambiguous_vertical_mid_segment"
    for a, b in pairwise(breaks):
        hits = np.flatnonzero((np.minimum(x0, x1) <= a) & (np.maximum(x0, x1) >= b))
        if len(hits) != 2:
            return weights, "ambiguous_mid_not_two_branches"
        y = (
            y0[hits, None]
            + (y1 - y0)[hits, None]
            * (np.array([a, b]) - x0[hits, None])
            / dx[hits, None]
        )
        gap = y[0] - y[1]
        if not (np.all(gap > 1e-12) or np.all(gap < -1e-12)):
            return weights, "ambiguous_touching_or_crossing_mid"
        pair = np.array([1, -1] if gap[0] > 0 else [-1, 1])
        if np.any((labels[hits] != 0) & (labels[hits] != pair)):
            return weights, "ambiguous_branch_order_change"
        labels[hits] = pair
    if not np.array_equal(labels != 0, active):
        return weights, "ambiguous_incomplete_branch_coverage"
    weights["mid_upper"] = lump(*mid, labels == 1)
    weights["mid_lower"] = lump(*mid, labels == -1)
    if not np.allclose(
        weights["mid_upper"][0] + weights["mid_lower"][0],
        weights["mid"][0],
        rtol=1e-10,
        atol=1e-14,
    ):
        raise RuntimeError("Branch weights fail to partition mid weights")
    return weights, "validated"


def score(
    pred: np.ndarray, ref: np.ndarray, w: np.ndarray, total_p_sse: float
) -> dict[str, Any]:
    """Inputs in dynamic-pressure units, weights in chord lengths."""
    error = pred - ref
    length = w.sum()
    sse = w @ error**2
    ref_rms = np.sqrt((w @ ref**2) / length)
    rmse = np.sqrt(sse / length)
    dc = float((w @ error[:, 0]) / length)
    centered = float(w @ (error[:, 0] - dc) ** 2)
    dc_sse = float(length * dc**2)
    if not np.isclose(sse[0], dc_sse + centered, rtol=1e-10, atol=1e-15):
        raise RuntimeError("Pressure numerator fails DC decomposition")
    return {
        "channels": {
            c: {
                "rmse": float(rmse[i]),
                "relative_l2": float(rmse[i] / max(ref_rms[i], FLOOR)),
                "ref_rms": float(ref_rms[i]),
                "floor_used": bool(ref_rms[i] < FLOOR),
            }
            for i, c in enumerate(CHANNELS)
        },
        "pressure": {
            "sse": float(sse[0]),
            "share_of_total_pressure_sse": float(sse[0] / total_p_sse)
            if total_p_sse
            else None,
            "signed_dc": dc,
            "dc_sse": dc_sse,
            "centered_sse": centered,
            "centered_rmse": float(np.sqrt(centered / length)),
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for region in REGIONS:
        present = [
            r["regions"][region] for r in rows if r["regions"][region]["status"] == "ok"
        ]
        entry: dict[str, Any] = {
            "n_cases": len(present),
            "n_unavailable": len(rows) - len(present),
        }
        result[region] = entry
        if not present:
            continue
        for key in ("n_nodes", "n_segments", "arc_length_over_chord", "arc_fraction"):
            entry[key + "_median"] = median(r[key] for r in present)
        entry["channels"] = {}
        for c in CHANNELS:
            channels = entry["channels"][c] = {}
            for key in ("rmse", "relative_l2"):
                channels[key] = {
                    "baseline": median(
                        r["baseline"]["channels"][c][key] for r in present
                    ),
                    "h3": median(r["h3"]["channels"][c][key] for r in present),
                    "paired_h3_minus_baseline": median(
                        r["paired_delta"][c][key] for r in present
                    ),
                    "n_h3_lower": sum(r["paired_delta"][c][key] < 0 for r in present),
                }
            channels["floor_count"] = sum(
                r["h3"]["channels"][c]["floor_used"] for r in present
            )
        entry["pressure"] = {
            key: {
                model: median(
                    r[model]["pressure"][key]
                    for r in present
                    if r[model]["pressure"][key] is not None
                )
                if any(r[model]["pressure"][key] is not None for r in present)
                else None
                for model in ("baseline", "h3")
            }
            for key in (
                "sse",
                "share_of_total_pressure_sse",
                "signed_dc",
                "dc_sse",
                "centered_sse",
                "centered_rmse",
            )
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Require a fresh output path")
    wall, started = perf_counter(), datetime.now(UTC)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest, msha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_split_manifest.json"
    )
    protocol, psha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_eval_protocol.json"
    )
    prior, _ = _read_json_with_sha256(RUN / "eval_val" / "stage5_summary.json")
    ids, index = validation_index(manifest, prior)
    index = {key: item for key, item in index.items() if key.endswith("/07.h5")}
    if protocol["conditioning"]["fixed_fidelity_raw"] != 0.7:
        raise ValueError("Unexpected evaluation protocol")
    xray, xsha = _read_json_with_sha256(RUN / "diagnostics_val" / "xray_h3_seed43.json")
    if (
        xray["status"] != "completed"
        or xray["seed"] != 43
        or xray["partition"] != "val"
        or xray["sample_ids"] != ids
        or xray["provenance"]["manifest_sha256"] != msha
    ):
        raise ValueError("Incompatible saved H3 X-ray")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Require CUDA BF16 to match archived evaluations")
    device = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    if free < 2 * CAP * total:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    provenance: dict[str, Any] = {}
    models = {}
    for name, root in (("baseline", BASELINE), ("h3", RUN)):
        rec, rec_sha = _read_json_with_sha256(root / "run_record.json")
        path, norm = root / "best_checkpoint.pt", root / "normalizer.json"
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        cfg = TransolverConfig(**ckpt["model_config"])
        train = ckpt["config"]
        beta, delta = (
            train.get("quadrature_sdf_beta", 0.0),
            train.get("quadrature_sdf_delta", 1e-4),
        )
        if (
            (train["seed"], train["train_level"], train["fixed_fidelity"])
            != (43, "07", 0.7)
            or (cfg.use_area_quadrature, cfg.coord_scale, beta, delta)
            != (name == "h3", 1000.0, float(name == "h3"), 1e-4)
            or rec["status"] != "completed"
            or ckpt["step"] != rec["best_step"]
            or (
                rec["manifest_meta"]["split_manifest_sha256"],
                rec["manifest_meta"]["eval_protocol_sha256"],
            )
            != (msha, psha)
        ):
            raise ValueError(f"Unexpected checkpoint provenance: {path}")
        model = AirfoilTransolver(cfg)
        model.load_state_dict(ckpt["model"], strict=True)
        models[name] = (
            model.requires_grad_(False).eval().to(device),
            AirfoilNormalizer.load_json(norm),
            beta,
            delta,
        )
        provenance[name] = {
            "checkpoint": str(path.relative_to(ROOT)),
            "checkpoint_sha256": file_sha256_and_size(path)[0],
            "normalizer_sha256": file_sha256_and_size(norm)[0],
            "run_record_sha256": rec_sha,
            "step": ckpt["step"],
        }
        del ckpt
    for key in ("checkpoint_sha256", "normalizer_sha256"):
        if provenance["h3"][key] != xray["provenance"][key]:
            raise ValueError("H3 does not match saved X-ray")

    rows = []
    for sid in ids:
        if perf_counter() - wall >= 95.0:
            break
        sample = _load_verified_sample(ROOT, index, sid, "07", True)
        v = sample.aero_to_internal
        if len(np.unique(v)) != len(v):
            raise ValueError(f"Duplicate wall vertex mapping for {sid}")
        weights, branches = wall_weights(
            sample.coords[v],
            sample.aero_line_connectivity,
            sample.aero_line_length.reshape(-1),
        )
        speed, _ = _extract_freestream_conditions(sample)
        if not np.isfinite(speed) or speed <= 0:
            raise ValueError(f"Invalid Uinf for {sid}")
        q = 0.5 * speed**2
        ref = sample_physical_targets(sample)[v, 2:] / q
        pred = {
            name: predict_physical_fields(
                model,
                sample,
                norm,
                0.7,
                device,
                True,
                quadrature_sdf_beta=beta,
                quadrature_sdf_delta=delta,
            )[v, 2:]
            / q
            for name, (model, norm, beta, delta) in models.items()
        }
        total_w = weights["total"][0]
        total_sse = {
            name: float(total_w @ (values[:, 0] - ref[:, 0]) ** 2)
            for name, values in pred.items()
        }
        regions: dict[str, Any] = {}
        for region in REGIONS:
            w, count = weights.get(region, (np.zeros(len(v)), 0))
            support = float(w.sum())
            entry: dict[str, Any] = {
                "status": "ok"
                if support > 0
                else ("absent" if region in weights else branches),
                "n_nodes": int(np.count_nonzero(w > 0)),
                "n_segments": count,
                "arc_length_over_chord": support,
                "arc_fraction": float(support / total_w.sum()),
            }
            regions[region] = entry
            if support:
                for name, values in pred.items():
                    entry[name] = score(values, ref, w, total_sse[name])
                entry["paired_delta"] = {
                    c: {
                        key: entry["h3"]["channels"][c][key]
                        - entry["baseline"]["channels"][c][key]
                        for key in ("rmse", "relative_l2")
                    }
                    for c in CHANNELS
                }
                entry["paired_pressure_sse_delta"] = (
                    entry["h3"]["pressure"]["sse"]
                    - entry["baseline"]["pressure"]["sse"]
                )
        for name in pred:
            for partition, target in (
                (("LE", "mid", "TE"), "total"),
                (("mid_upper", "mid_lower"), "mid"),
            ):
                if target == "mid" and branches != "validated":
                    continue
                sse = sum(
                    regions[k].get(name, {}).get("pressure", {}).get("sse", 0)
                    for k in partition
                )
                expected = (
                    regions[target].get(name, {}).get("pressure", {}).get("sse", 0)
                )
                if not np.isclose(sse, expected, rtol=1e-10, atol=1e-15):
                    raise RuntimeError(
                        f"Pressure SSE does not partition: {sid}/{name}/{target}"
                    )
        rows.append(
            {
                "sample_id": sid,
                "u_inf": speed,
                "branch_status": branches,
                "regions": regions,
            }
        )
        print(f"{len(rows):02}/16 {sid} {branches}", flush=True)

    layers = [str(i) for i in range(12)]
    previous = xray["per_case"]
    complete = len(rows) == len(ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        {
            "status": "completed" if complete else "budget_stopped",
            "partition": "val",
            "level": "07",
            "seed": 43,
            "planned_sample_ids": ids,
            "started_utc": started.isoformat(),
            "command_args": sys.argv,
            "provenance": {
                "git": git_provenance(ROOT),
                "script_sha256": file_sha256_and_size(Path(__file__))[0],
                "dataset_revision": manifest["dataset_revision"],
                "manifest_sha256": msha,
                "protocol_sha256": psha,
                "previous_h3_xray_sha256": xsha,
                "models": provenance,
            },
            "method": {
                "support": "unit chord, native segment lengths clipped at x=.1/.8; integrate endpoint linear basis for lumped quadrature",
                "normalization": "kinematic p and WSS divided by 0.5*Uinf^2; same native CFD p gauge",
                "relative": "RMSE/max(reference RMS, floor), per channel and bin",
                "reference_rms_floor": FLOOR,
                "delta_sign": "H3 minus baseline",
            },
            "runtime": {
                "gpu": torch.cuda.get_device_name(device),
                "precision": "bf16 autocast with native H3 fp32 pooling",
                "torch": str(torch.__version__),
                "python": sys.version,
                "threads": 2,
                "cuda_fraction": CAP,
                "gpu_free_before_bytes": free,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "elapsed_seconds": perf_counter() - wall,
            },
            "per_case": rows,
            "aggregate": summarize(rows),
            "archived_h3_layer_medians": {
                "layer": layers,
                "n_eff": {
                    lvl: [
                        median(
                            r["slice_stats"][lvl][i]["median_slice_n_eff"]
                            for r in previous
                        )
                        for i in layers
                    ]
                    for lvl in xray["levels"]
                },
                "sdpa_relative_drift": {
                    pair: [
                        median(r["slice_drift"][pair][i] for r in previous)
                        for i in layers
                    ]
                    for pair in ("00_vs_07", "09_vs_07")
                },
            },
        },
        args.output,
    )
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
