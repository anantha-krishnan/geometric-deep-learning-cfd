"""Map highest-drift same-checkpoint H3 head/slices on val 07 vs 09."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import file_sha256_and_size
from data.normalization import AirfoilNormalizer
from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from stage7a_diagnose_h1 import _AttentionCapture, region_masks
from stage7c_continuation import add_resume_args, check_prefix, load_prefix
from stage7c_xray_h3 import RUN, FrozenSDPA, validation_index
from train.trainer import git_provenance

REGIONS = ("near_wall", "wake", "far_field", "on_surface")
DEFAULT_TOP_K = 3
CAP = 0.16
BUDGET = 100.0


def pooling_map(assignment: Tensor, weights: Tensor, coords_regions: Tensor) -> Tensor:
    """Reduce (H,N,G) soft assignments to (H,G,8) without copying all heads."""
    result = []
    with torch.autocast(device_type=assignment.device.type, enabled=False):
        for head in assignment.unbind():
            q = head.float() * weights.float()[:, None]
            mass = q.sum(dim=0)
            moments = q.T @ coords_regions
            positive = mass > 0
            denom = torch.where(positive, mass, 1.0)
            norm = torch.linalg.vector_norm(q, dim=0)
            kish = (mass / torch.where(norm > 0, norm, 1.0)).square()
            result.append(
                torch.cat(
                    (mass[:, None], moments / denom[:, None], kish[:, None]), dim=1
                )
            )
    return torch.stack(result)


@contextmanager
def observe(
    model: AirfoilTransolver, coords_regions: Tensor
) -> Generator[dict[int, tuple[Tensor, Tensor]]]:
    traces: dict[int, tuple[Tensor, Tensor]] = {}
    modules = [m for m in model.modules() if isinstance(m, TransolverAttention)]
    if model.training or len(modules) != model.config.num_layers:
        raise ValueError("Expected one native attention per eval-mode layer")

    def wrapper(module: TransolverAttention, i: int) -> Any:
        forward = module.forward

        def capture(
            x: Tensor, mask: Tensor | None = None, node_weights: Tensor | None = None
        ) -> Tensor:
            if i in traces or len(x) != 1 or x.shape[1] != len(coords_regions):
                raise ValueError("Expected a single unpadded mesh forward")
            if node_weights is None or not module.use_area_quadrature:
                raise ValueError("Missing native H3 weights")
            with _AttentionCapture() as observed:
                result = forward(x, mask=mask, node_weights=node_weights)
            if observed.assignments is None or observed.attended is None:
                raise RuntimeError("Native softmax or SDPA output not observed")
            w = (
                node_weights[0]
                if mask is None
                else torch.where(mask[0], node_weights[0], 0.0)
            )
            stats = pooling_map(observed.assignments[0], w, coords_regions)
            traces[i] = (observed.attended, stats)
            return result

        return capture

    with ExitStack() as stack:
        for i, module in enumerate(modules):
            stack.enter_context(patch.object(module, "forward", wrapper(module, i)))
        yield traces


def rank_layer(
    a: Tensor, b: Tensor, maps_a: Tensor, maps_b: Tensor, *, top_k: int = DEFAULT_TOP_K
) -> dict[str, Any]:
    """Rank absolute token differences, avoiding a near-zero token denominator."""
    a, b = a[0].float().cpu(), b[0].float().cpu()
    drift = torch.linalg.vector_norm(b - a, dim=-1)
    if not 1 <= top_k <= drift.numel():
        raise ValueError("top_k must be between 1 and the number of head/slice pairs")
    # Flattened head/slice index breaks exact ties deterministically.
    indices = torch.argsort(drift.flatten(), descending=True, stable=True)[
        :top_k
    ].tolist()
    maps = {"07": maps_a.cpu(), "09": maps_b.cpu()}
    denom = float(drift.square().sum())
    layer_norm = float(torch.linalg.vector_norm(a))

    def unpack(values: list[float]) -> dict[str, Any]:
        mass, x, y, *shares, kish = values
        return {
            "pooling_mass": mass,
            "centroid_xy_chord": [x, y] if mass > 0 else None,
            "shares": dict(zip(REGIONS, shares, strict=True)) if mass > 0 else None,
            "kish_n_eff": kish if mass > 0 else None,
        }

    rows: list[dict[str, Any]] = []
    for idx in indices:
        head, sl = divmod(idx, a.shape[1])
        v, n = float(drift[head, sl]), float(torch.linalg.vector_norm(a[head, sl]))
        mapped = {lvl: unpack(s[head, sl].tolist()) for lvl, s in maps.items()}
        rows.append(
            {
                "head": head,
                "slice": sl,
                "token_l2_delta": v,
                "reference_token_l2": n,
                "token_relative_delta": v / n if n > 0 else None,
                "fraction_layer_squared_drift": v**2 / denom if denom > 0 else None,
                "meshes": mapped,
            }
        )
    return {
        "layer_relative_drift": denom**0.5 / layer_norm if layer_norm > 0 else None,
        "ranked": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_resume_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, choices=(3, 10), default=DEFAULT_TOP_K)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Require a fresh output path")
    wall, started = perf_counter(), datetime.now(UTC)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    manifest, msha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_split_manifest.json"
    )
    prior, _ = _read_json_with_sha256(RUN / "eval_val" / "stage5_summary.json")
    xray, xsha = _read_json_with_sha256(RUN / "diagnostics_val" / "xray_h3_seed43.json")
    ids, index = validation_index(manifest, prior)
    levels = ("07", "09")
    allowed = {
        f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"
        for sid in ids
        for level in levels
    }
    index = {key: item for key, item in index.items() if key in allowed}
    cp, npth = RUN / "best_checkpoint.pt", RUN / "normalizer.json"
    cp_sha, norm_sha = file_sha256_and_size(cp)[0], file_sha256_and_size(npth)[0]
    legacy = xray["provenance"]
    if (xray["partition"], xray["seed"], xray["sample_ids"], xray["status"]) != (
        "val",
        43,
        ids,
        "completed",
    ) or (
        legacy["manifest_sha256"],
        legacy["checkpoint_sha256"],
        legacy["normalizer_sha256"],
    ) != (msha, cp_sha, norm_sha):
        raise ValueError(
            "Expected exact validation and checkpoint provenance from H3 X-ray"
        )
    checkpoint = torch.load(cp, map_location="cpu", weights_only=True)
    cfg = TransolverConfig(**checkpoint["model_config"])
    training = checkpoint["config"]
    if (
        training["seed"],
        training["fixed_fidelity"],
        training["quadrature_sdf_beta"],
        training["quadrature_sdf_delta"],
    ) != (43, 0.7, 1.0, 1e-4) or (cfg.num_layers, cfg.use_area_quadrature) != (
        12,
        True,
    ):
        raise ValueError("Unexpected H3 training or model config")
    metadata = {
        "previous_xray_sha256": xsha,
        "dataset_revision": legacy["dataset_revision"],
        "manifest_sha256": msha,
        "protocol_sha256": legacy["protocol_sha256"],
        "checkpoint_sha256": cp_sha,
        "normalizer_sha256": norm_sha,
    }
    rows, continuation = load_prefix(
        args,
        ids,
        config={
            "partition": "val",
            "levels": list(levels),
            "seed": 43,
            "top_k": args.top_k,
        },
        provenance=metadata,
        runtime={
            "torch": str(torch.__version__),
            "cuda_fraction": CAP,
            "precision": "BF16 inference, FP32 native pooling and map reductions",
        },
        budget=BUDGET,
    )
    start_index = len(rows)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required to match prior run")
    device = torch.device("cuda", torch.cuda.current_device())
    free, total = torch.cuda.mem_get_info(device)
    if free < 2 * CAP * total:
        raise RuntimeError("Insufficient free GPU memory for capped probe")
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    model = AirfoilTransolver(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.requires_grad_(False).eval().to(device)
    predict = partial(
        predict_physical_fields,
        model,
        normalizer=AirfoilNormalizer.load_json(npth),
        fixed_fidelity=0.7,
        device=device,
        autocast_bf16=True,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
    )
    for j, sid in enumerate(ids[start_index:], start=start_index):
        if perf_counter() - wall >= BUDGET:
            break
        layer_traces, parity = {}, {}
        for level in levels:
            sample = _load_verified_sample(ROOT, index, sid, level, True)
            masks = region_masks(sample)
            features = torch.as_tensor(
                np.column_stack((sample.coords, *(masks[r] for r in REGIONS))),
                device=device,
                dtype=torch.float32,
            )
            plain = predict(sample=sample)
            with observe(model, features) as captures:
                traced = predict(sample=sample)
            if len(captures) != cfg.num_layers:
                raise RuntimeError("Missing captured layers")
            parity[f"{level}_trace"] = float(np.max(np.abs(traced - plain)))
            if level == "07":
                replay = FrozenSDPA([captures[i][0] for i in range(cfg.num_layers)])
                parity["07_self_replay"] = float(
                    np.max(np.abs(replay.replay(predict, sample) - plain))
                )
            layer_traces[level] = captures
        if max(parity.values()) >= 1e-5:
            raise RuntimeError(f"Prediction parity failed: {sid} {parity}")
        entries = []
        for i in range(cfg.num_layers):
            a, sa = layer_traces["07"][i]
            b, sb = layer_traces["09"][i]
            row = rank_layer(a, b, sa, sb, top_k=args.top_k)
            old = xray["per_case"][j]["slice_drift"]["09_vs_07"][str(i)]
            if not np.isclose(row["layer_relative_drift"], old, rtol=1e-4, atol=1e-6):
                raise RuntimeError(f"Archived drift parity failed: {sid}/{i}")
            entries.append(
                {
                    "layer": i,
                    "archived_drift_abs_delta": abs(row["layer_relative_drift"] - old),
                    **row,
                }
            )
        rows.append(
            {
                "sample_id": sid,
                "parity_max_abs_physical_diff": parity,
                "layers": entries,
            }
        )
        print(f"{j + 1:02}/16 {sid} parity {parity}", flush=True)
    done = len(rows) == len(ids)
    check_prefix(rows, ids, ids[: len(rows)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        {
            "status": "completed" if done else "budget_stopped",
            "partition": "val",
            "seed": 43,
            "levels": levels,
            "top_k": args.top_k,
            "sample_ids": ids[: len(rows)],
            "planned_sample_ids": ids,
            "continuation": continuation,
            "new_case_index_range": [start_index, len(rows)],
            "subset_rule": "only manifest-order prefix if case-boundary time budget stops run",
            "started_utc": started.isoformat(),
            "command_args": sys.argv,
            "method": {
                "ranking": "top_k by absolute L2 of post-SDPA token difference per case/layer, ties by head then slice (zero-based)",
                "pooling": "native pre-dropout softmax assignment times normalized H3 area/(max(sdf,0)+1e-4); spatial moments renormalized by that slice's mass",
                "shares": "near-wall/wake/far-field use existing Stage 3 physical masks, on-surface overlaps near-wall",
                "limits": "same checkpoint/index pairing only; centroid can hide multimodality; descriptive, not causal",
            },
            "provenance": {
                "git": git_provenance(ROOT),
                "script_sha256": file_sha256_and_size(Path(__file__))[0],
                **metadata,
            },
            "runtime": {
                "gpu": torch.cuda.get_device_name(device),
                "precision": "BF16 inference, FP32 native pooling and map reductions",
                "torch": str(torch.__version__),
                "python": sys.version,
                "cpu_threads": 2,
                "cuda_fraction": CAP,
                "gpu_free_before_bytes": free,
                "case_boundary_budget_seconds": BUDGET,
                "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "elapsed_seconds": perf_counter() - wall,
            },
            "aggregate": [
                {
                    "layer": i,
                    "median_layer_relative_drift": median(
                        case["layers"][i]["layer_relative_drift"] for case in rows
                    ),
                    f"median_top{args.top_k}_fraction_layer_squared_drift": median(
                        sum(
                            r["fraction_layer_squared_drift"] or 0
                            for r in case["layers"][i]["ranked"]
                        )
                        for case in rows
                    ),
                }
                for i in range(cfg.num_layers)
            ]
            if rows and (done or continuation is None)
            else [],
            "per_case": rows,
        },
        args.output,
    )
    if not done:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
