"""Probe frozen seed-43 H3 on the pinned validation triplets only."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import file_sha256_and_size
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from eval.metrics import (
    compare_pair_on_common_domain,
    evaluate_native_accuracy,
    sample_physical_targets,
    surface_vertex_length_weights,
)
from eval.remapping import (
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
)
from models.transolver import AirfoilTransolver, TransolverConfig
from physics.quadrature import nodal_area_weights, weighted_rel_l2
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from stage6_diagnostic_probes import B_KEYS, _pressure_dc, _volume_rel_l2
from stage7a_diagnose_h1 import (
    SLICE_REGIONS,
    _slice_drift,
    _slice_rows,
    aggregate_tree,
    region_masks,
    trace_slices,
)
from stage7c_continuation import add_resume_args, check_prefix, load_prefix
from train.trainer import git_provenance

RUN = ROOT / "artifacts" / "stage7_h3" / "h3_sdf_quadrature_lvl07_seed43"
LEVELS = ("00", "07", "09")
PAIRS = (("00", "07"), ("07", "09"), ("00", "09"))
SIGMA = 0.005
CUDA_FRACTION = 0.16
CPU_THREADS = 2


class FrozenSDPA(TorchFunctionMode):
    """Replace SDPA outputs in forward order, without reimplementing pooling."""

    def __init__(self, donor: Sequence[Tensor]) -> None:
        self.donor = donor
        self.calls = 0

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        result = func(*args, **(kwargs or {}))
        if func is not F.scaled_dot_product_attention:
            return result
        if self.calls >= len(self.donor):
            raise RuntimeError("Unexpected extra SDPA call")
        token = self.donor[self.calls]
        self.calls += 1
        if (token.shape, token.dtype, token.device) != (
            result.shape,
            result.dtype,
            result.device,
        ):
            raise ValueError("Incompatible donor SDPA output")
        return token

    def replay(self, predict: Callable[..., Any], sample: AirfoilSample) -> Any:
        self.calls = 0
        with self:
            result = predict(sample=sample)
        if self.calls != len(self.donor):
            raise RuntimeError("Not all donor layers were used")
        return result


def validation_index(
    manifest: Mapping[str, Any], prior: Mapping[str, Any]
) -> tuple[list[str], dict[str, Any]]:
    ids = [str(row["sample_id"]) for row in manifest["partitions"]["val"]]
    if (
        len(ids) != 16
        or len(set(ids)) != 16
        or (prior["partition"], prior["sample_ids"]) != ("val", ids)
    ):
        raise ValueError("Expected the pinned 16 H3 validation cases in order")
    allowed = {
        f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"
        for sid in ids
        for level in LEVELS
    }
    index = {
        row["relative_path"]: row
        for row in manifest["files"]
        if row["relative_path"] in allowed
    }
    if index.keys() != allowed:
        raise ValueError("Manifest does not cover the complete validation triplets")
    return ids, index


def pressure_components(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Uniform-support decomposition of signed pressure disagreement a minus b."""
    if a.ndim != 1 or b.shape != a.shape or not len(a):
        raise ValueError("Expected nonempty, aligned scalar pressure vectors")
    weights = np.ones(len(a), dtype=np.float64)
    error = a - b
    metrics = _pressure_dc(error, weights)
    centered = error - metrics["delta_p_bar"]
    if not np.isclose(
        metrics["pressure_mse"],
        metrics["dc_mse"] + metrics["residual_mse"],
        rtol=1e-12,
        atol=1e-14,
    ):
        raise ArithmeticError("Pressure DC/spatial decomposition failed")
    return metrics | {
        "raw_rmse": float(np.sqrt(metrics["pressure_mse"])),
        "centered_rmse": float(np.sqrt(metrics["residual_mse"])),
        "raw_rel_l2": weighted_rel_l2(a, b, weights),
        "centered_rel_l2_same_reference": weighted_rel_l2(b + centered, b, weights),
    }


def pressure_pair_details(
    samples: Mapping[str, AirfoilSample],
    native: Mapping[str, np.ndarray],
    replay: Mapping[str, np.ndarray],
    grid: np.ndarray,
    pairs: Mapping[str, Any],
) -> dict[str, Any]:
    """Use Metric B's native triangulations and the same 512-point periodic arcs."""
    volume, arcs, valid = {}, {}, {}
    for level, sample in samples.items():
        # Reuse each triangulation for both predictions; there is no remap of
        # errors or of the CFD reference across levels.
        volume[level], valid[level] = interpolate_volume_to_grid(
            sample.coords,
            sample.connectivity,
            np.column_stack((native[level][:, :3], replay[level][:, :3])),
            grid,
        )
        wall = sample.aero_to_internal
        arcs[level] = interpolate_surface_to_arc_grid(
            sample.coords[wall],
            sample.aero_line_connectivity,
            np.column_stack((native[level][wall, 2:5], replay[level][wall, 2:5])),
        )
    rows = {}
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        shared = valid[a] & valid[b]
        count = int(shared.sum())
        variants = {}
        for offset, label in ((0, "native"), (3, "frozen_07_sdpa")):
            official = pairs[key][label]
            vol = pressure_components(
                volume[a][shared, offset + 2], volume[b][shared, offset + 2]
            )
            surf = pressure_components(arcs[a][:, offset], arcs[b][:, offset])
            if (
                count != official["n_shared_points"]
                or len(arcs[a]) != official["n_surf_grid"]
                or not np.isclose(
                    vol["raw_rel_l2"],
                    official["volume_rel_l2_p"],
                    rtol=1e-10,
                    atol=1e-12,
                )
                or not np.isclose(
                    surf["raw_rel_l2"],
                    official["surface_rel_l2_p"],
                    rtol=1e-10,
                    atol=1e-12,
                )
            ):
                raise RuntimeError(
                    f"Pressure support or metric differs from Metric B: {key}/{label}"
                )
            variants[label] = {"volume": vol, "surface": surf}
        # Persist the actual support, not just point counts.
        rows[key] = {
            "volume_mask_packbits_hex": np.packbits(shared, bitorder="little")
            .tobytes()
            .hex(),
            "volume_grid_points": len(shared),
            "volume_shared_points": count,
            "surface_points": len(arcs[a]),
            **variants,
        }
    return rows


def run_case(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    samples: Mapping[str, AirfoilSample],
    device: torch.device,
    grid: np.ndarray,
    seed: int,
    beta: float,
    delta: float,
    *,
    replay_detail: bool = False,
) -> dict[str, Any]:
    predict = partial(
        predict_physical_fields,
        model,
        normalizer=normalizer,
        fixed_fidelity=0.7,
        device=device,
        autocast_bf16=True,
        quadrature_sdf_beta=beta,
        quadrature_sdf_delta=delta,
    )
    ref = samples["07"]
    plain = predict(sample=ref)
    traces, native = {}, {}
    for level, sample in samples.items():
        if replay_detail and level != "07":
            native[level] = predict(sample=sample)
            continue
        masks = region_masks(sample)
        regions = torch.as_tensor(
            np.stack([masks[k] for k in SLICE_REGIONS]),
            dtype=torch.float32,
            device=device,
        )
        with trace_slices(model, regions) as trace:
            native[level] = predict(sample=sample)
        traces[level] = trace
    replay = FrozenSDPA(
        [traces["07"][i].attended for i in range(model.config.num_layers)]
    )
    sanity = {
        "trace_07_max_abs": float(np.max(np.abs(native["07"] - plain))),
        "self_replay_07_max_abs": float(
            np.max(np.abs(replay.replay(predict, ref) - plain))
        ),
    }
    if max(sanity.values()) >= 1e-5:
        raise RuntimeError(f"Intervention sanity check failed: {sanity}")
    frozen = {
        level: plain if level == "07" else replay.replay(predict, sample)
        for level, sample in samples.items()
    }

    pair_rows: dict[str, Any] = {}
    for a, b in PAIRS:
        results = {}
        for label, fields in (("native", native), ("frozen_07_sdpa", frozen)):
            pair = compare_pair_on_common_domain(
                samples[a], fields[a], samples[b], fields[b], grid
            )
            keys = (*B_KEYS, "n_shared_points")
            if replay_detail:
                keys += tuple(
                    f"surface_{metric}_{channel}"
                    for metric in ("rmse", "rel_l2")
                    for channel in ("p", "wss_x", "wss_y")
                ) + ("n_surf_grid",)
            results[label] = {key: pair[key] for key in keys}
        pair_rows[f"{a}_vs_{b}"] = results

    if replay_detail:
        accuracy = {}
        for level in ("00", "09"):
            before = evaluate_native_accuracy(samples[level], native[level])
            after = evaluate_native_accuracy(samples[level], frozen[level])
            accuracy[level] = {
                "native": before,
                "frozen_07_sdpa": after,
                "paired_replay_minus_native": {
                    key: after[key] - value
                    for key, value in before.items()
                    if isinstance(value, float)
                },
            }
        return {
            "sample_id": ref.sample_id,
            "sanity": sanity,
            "consistency": pair_rows,
            "metric_b_pressure": pressure_pair_details(
                samples, native, frozen, grid, pair_rows
            ),
            "metric_a_replay": accuracy,
        }

    # Perturb only positional-encoding inputs, retaining features, weights and topology.
    noise = np.random.default_rng(seed).standard_normal(ref.coords.shape)
    noise = (noise - noise.mean(axis=0)) / noise.std(axis=0)
    span = normalizer.coords_max - normalizer.coords_min
    offset = torch.as_tensor(
        2 * SIGMA * noise / np.where(span == 0, 1, span),
        dtype=torch.float32,
        device=device,
    )

    def alter_coords(
        _module: torch.nn.Module, args: tuple[Any, ...]
    ) -> tuple[Any, ...]:
        return (args[0] + offset, *args[1:])

    hook = model.register_forward_pre_hook(alter_coords)
    try:
        jitter = predict(sample=ref)
    finally:
        hook.remove()
    area = nodal_area_weights(ref.coords, ref.connectivity)
    idx = ref.aero_to_internal
    arc = surface_vertex_length_weights(
        len(idx), ref.aero_line_connectivity, ref.aero_line_length
    )
    return {
        "sample_id": ref.sample_id,
        "sanity": sanity,
        "native_accuracy": {
            level: evaluate_native_accuracy(sample, native[level])
            for level, sample in samples.items()
        },
        "pressure_dc_native": {
            level: _pressure_dc(
                native[level][:, 2] - sample_physical_targets(sample)[:, 2],
                nodal_area_weights(sample.coords, sample.connectivity),
            )
            for level, sample in samples.items()
        },
        "consistency": pair_rows,
        "slice_stats": {level: _slice_rows(trace) for level, trace in traces.items()},
        "slice_drift": _slice_drift(traces),
        "coordinate_jitter_07": _volume_rel_l2(jitter[:, :3], plain[:, :3], area)
        | {"surface_rel_l2": weighted_rel_l2(jitter[idx, 2:5], plain[idx, 2:5], arc)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_resume_args(parser)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--replay-detail",
        action="store_true",
        help="Pressure DC/spatial Metric B and replay Metric A; omit coordinate jitter",
    )
    parser.add_argument("--max-seconds", default=210.0, type=float)
    args = parser.parse_args()
    if args.output.exists() or not 0 < args.max_seconds <= 240:
        parser.error("Require a new output path and a budget in (0, 240] seconds")

    started = datetime.now(UTC)
    wall = perf_counter()
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    manifest, manifest_sha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_split_manifest.json"
    )
    protocol, protocol_sha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_eval_protocol.json"
    )
    record, _ = _read_json_with_sha256(RUN / "run_record.json")
    prior, prior_sha = _read_json_with_sha256(RUN / "eval_val" / "stage5_summary.json")
    ids, index = validation_index(manifest, prior)
    checkpoint_path = RUN / "best_checkpoint.pt"
    norm_path = RUN / "normalizer.json"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = TransolverConfig(**checkpoint["model_config"])
    training = checkpoint["config"]
    beta, delta = training["quadrature_sdf_beta"], training["quadrature_sdf_delta"]
    if (
        (training["seed"], training["train_level"], training["fixed_fidelity"])
        != (43, "07", 0.7)
        or (cfg.use_area_quadrature, cfg.num_layers, cfg.coord_scale, beta, delta)
        != (True, 12, 1000.0, 1.0, 1e-4)
        or record["status"] != "completed"
        or checkpoint["step"] != record["best_step"]
        or (manifest_sha, protocol_sha)
        != (
            record["manifest_meta"]["split_manifest_sha256"],
            record["manifest_meta"]["eval_protocol_sha256"],
        )
        or (manifest_sha, protocol_sha)
        != (
            prior["provenance"]["stage3_split_manifest_sha256"],
            prior["provenance"]["stage3_eval_protocol_sha256"],
        )
        or prior["conditioning"]["levels_evaluated"] != list(LEVELS)
        or protocol["conditioning"]["fixed_fidelity_raw"] != 0.7
        or protocol["common_domain"]["surface_arc_grid"]["n_grid"] != 512
    ):
        raise ValueError("Unexpected H3 checkpoint or validation protocol")

    metadata = {
        "dataset_revision": record["manifest_meta"]["dataset_revision"],
        "manifest_sha256": manifest_sha,
        "protocol_sha256": protocol_sha,
        "prior_val_summary_sha256": prior_sha,
        "checkpoint_sha256": file_sha256_and_size(checkpoint_path)[0],
        "normalizer_sha256": file_sha256_and_size(norm_path)[0],
        "quadrature_sdf_beta": beta,
        "quadrature_sdf_delta": delta,
    }
    if args.resume and not args.replay_detail:
        parser.error("--resume is supported for --replay-detail only")
    rows, continuation = load_prefix(
        args,
        ids,
        config={
            "partition": "val",
            "levels": list(LEVELS),
            "seed": 43,
            "fidelity": 0.7,
            "mode": "replay_detail",
        },
        provenance=metadata,
        runtime={
            "torch": str(torch.__version__),
            "cuda_fraction": CUDA_FRACTION,
            "precision": "bf16 autocast with native fp32 pooling",
        },
        budget=args.max_seconds,
    )
    start_index = len(rows)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required to match prior validation")
    device = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    if free < 2 * total * CUDA_FRACTION:
        raise RuntimeError("Insufficient free GPU memory for the capped probe")
    torch.cuda.set_per_process_memory_fraction(CUDA_FRACTION, device)
    torch.cuda.reset_peak_memory_stats(device)
    model = AirfoilTransolver(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.requires_grad_(False).eval().to(device)
    normalizer = AirfoilNormalizer.load_json(norm_path)
    vol = protocol["common_domain"]["volume_grid"]
    grid, _ = make_common_volume_grid(
        tuple(vol["x_bounds"]), tuple(vol["y_bounds"]), nx=vol["nx"], ny=vol["ny"]
    )
    for i, sid in enumerate(ids[start_index:], start=start_index):
        if perf_counter() - wall >= args.max_seconds:
            break
        case_start = perf_counter()
        samples = {
            level: _load_verified_sample(ROOT, index, sid, level, True)
            for level in LEVELS
        }
        rows.append(
            run_case(
                model,
                normalizer,
                samples,
                device,
                grid,
                202706 + i,
                beta,
                delta,
                replay_detail=args.replay_detail,
            )
        )
        print(
            f"{i + 1:02}/{len(ids)} {sid}: {perf_counter() - case_start:.2f}s",
            flush=True,
        )
    completed = len(rows) == len(ids)
    check_prefix(rows, ids, ids[: len(rows)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        {
            "status": "completed" if completed else "budget_stopped",
            "started_utc": started.isoformat(),
            "command_args": sys.argv,
            "partition": "val",
            "levels": LEVELS,
            "sample_ids": ids[: len(rows)],
            "planned_sample_ids": ids,
            "continuation": continuation,
            "new_case_index_range": [start_index, len(rows)],
            "seed": 43,
            "fidelity": 0.7,
            "mode": "replay_detail" if args.replay_detail else "original",
            **(
                {
                    "pressure_definition": "coarse minus fine, kinematic p; uniform weights on shared native volume mask or periodic normalized arc; same finer-prediction denominator before/after centering within each variant",
                    "volume_mask_encoding": "np.unpackbits(bytes.fromhex(hex) as uint8, bitorder='little')[:volume_grid_points], in make_common_volume_grid order",
                    "common_domain": protocol["common_domain"],
                }
                if args.replay_detail
                else {"jitter_sigma_chord": SIGMA, "jitter_seed_base": 202706}
            ),
            "provenance": {
                "git": git_provenance(ROOT),
                "script_sha256": file_sha256_and_size(Path(__file__))[0],
                "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                **metadata,
            },
            "runtime": {
                "gpu": torch.cuda.get_device_name(device),
                "precision": "bf16 autocast with native fp32 pooling",
                "torch": str(torch.__version__),
                "python": sys.version,
                "cuda_fraction": CUDA_FRACTION,
                "gpu_free_before_bytes": free,
                "cpu_threads": CPU_THREADS,
                "case_boundary_budget_seconds": args.max_seconds,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "elapsed_seconds": perf_counter() - wall,
            },
            "aggregate": aggregate_tree(rows)
            if rows and (completed or continuation is None)
            else {},
            "per_case": rows,
        },
        args.output,
    )
    print(f"{len(rows)}/{len(ids)} complete: {args.output}", flush=True)
    if not completed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
