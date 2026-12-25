"""Run the frozen Stage 7A H1 diagnostic on the 16 pinned validation cases only."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor
from torch.overrides import TorchFunctionMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import file_sha256_and_size
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from eval.metrics import (
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    compute_physical_region_masks,
    evaluate_native_accuracy,
)
from eval.remapping import make_common_volume_grid
from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from physics.quadrature import nodal_area_weights
from stage5_evaluate_baseline import _load_verified_sample, _read_json_with_sha256

BASELINE = ROOT / "artifacts" / "stage4_baseline" / "baseline_lvl07_seed43"
H1 = ROOT / "artifacts" / "stage7_h1" / "h1_quadrature_lvl07_seed43"
OUT = H1 / "diag_val"
LEVELS = ("00", "07", "09")
PAIRS = (("00", "07"), ("07", "09"), ("00", "09"))
N_CASES = 16
N_LAYERS = 12
FIDELITY = 0.7
SURFACE_GRID = 512
COMMON_X = (-1.9, 3.9)
COMMON_Y = (-1.4, 1.4)
REPORT_LAYERS = ("0", "3", "6", "9", "11", "layer_mean")
SLICE_REGIONS = ("near_wall", "wake", "far_field", "on_surface", "outer_fringe_nominal")
F64 = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Record = dict[str, Any]


def kish_effective_count(normalized_weights: F64) -> float:
    """Kish count for weights that already have unit mass."""
    return float(1.0 / np.square(normalized_weights).sum())


def region_masks(sample: AirfoilSample) -> dict[str, BoolArray]:
    x, y = sample.coords.T
    return {
        **compute_physical_region_masks(sample.coords, sample.sdf),
        "on_surface": np.asarray(sample.on_surface).reshape(-1) > 0.5,
        "outer_fringe_nominal": (x < -2.0) | (x > 4.0) | (y < -1.5) | (y > 1.5),
        "outer_fringe_common": (x < COMMON_X[0])
        | (x > COMMON_X[1])
        | (y < COMMON_Y[0])
        | (y > COMMON_Y[1]),
    }


def area_statistics(
    raw: F64, normalized: F64, masks: Mapping[str, BoolArray]
) -> Record:
    count = kish_effective_count(normalized)
    low, high = float(normalized.min()), float(normalized.max())
    row: Record = {
        "total_fluid_area_m2": float(raw.sum()),
        "n_nodes": len(raw),
        "kish_n_eff": count,
        "kish_effective_fraction": count / len(raw),
        "min_area_weight": low,
        "median_area_weight": float(np.median(normalized)),
        "p99_area_weight": float(np.quantile(normalized, 0.99)),
        "max_area_weight": high,
        "area_weight_dynamic_range": high / low if low > 0 else None,
        "zero_area_nodes": int(np.count_nonzero(normalized == 0)),
        "retained_lumped_area_m2": float(raw[~masks["outer_fringe_nominal"]].sum()),
    }
    for name, mask in masks.items():
        row[f"{name}_area_fraction"] = float(normalized[mask].sum())
        row[f"{name}_node_fraction"] = float(mask.mean())
    return row


@dataclass(frozen=True)
class SliceTrace:
    stats: Tensor
    attended: Tensor


SLICE_KEYS = (
    *(f"{r}_mean_pooling_mass" for r in SLICE_REGIONS),
    "near_wall_specialized_fraction",
    "outer_fringe_nominal_specialized_fraction",
    "median_slice_n_eff",
)


def _slice_statistics(
    assignments: Tensor,
    regions: Tensor,
    mask: Tensor | None,
    node_weights: Tensor | None,
    *,
    quadrature: bool,
    eps: float,
) -> Tensor:
    # Reduce sufficient statistics of q in fp32 without retaining another H x N x G tensor.
    w = assignments[0].float()
    with torch.autocast(device_type=w.device.type, enabled=False):
        if quadrature:
            if node_weights is None:
                raise ValueError("H1 tracing requires quadrature weights")
            a = node_weights[0].float()
            if mask is not None:
                a = torch.where(mask[0], a, 0.0)
            w = w * a[None, :, None]
            denom = w.sum(dim=1).clamp_min(eps)
        else:
            if mask is not None:
                w = w * mask[0, None, :, None]
            denom = w.sum(dim=1) + 1e-5
        mass = (regions @ w) / denom[:, None, :]
        mean_mass = mass.mean(dim=(0, 2))
        near = (mass[:, 0, :] > 0.5).float().mean()
        fringe = (
            (mass[:, SLICE_REGIONS.index("outer_fringe_nominal"), :] > 0.5)
            .float()
            .mean()
        )
        n_eff = (denom / torch.linalg.vector_norm(w, dim=1)).square()
        return torch.cat(
            (mean_mass, torch.stack((near, fringe, n_eff.flatten().quantile(0.5))))
        )


class _AttentionCapture(TorchFunctionMode):
    """Observe native softmax and post-SDPA tensors, without replaying attention."""

    def __init__(self) -> None:
        self.assignments: Tensor | None = None
        self.attended: Tensor | None = None

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        result = func(*args, **(kwargs or {}))
        if func in (F.softmax, Tensor.softmax):
            self.assignments = result.detach()
        elif func is F.scaled_dot_product_attention:
            self.attended = result.detach()
        return result


@contextmanager
def trace_slices(
    model: AirfoilTransolver, regions: Tensor
) -> Generator[dict[int, SliceTrace]]:
    """Temporarily hook native attention forwards for single-mesh inference."""
    modules = [m for m in model.modules() if isinstance(m, TransolverAttention)]
    if model.training or len(modules) != model.config.num_layers:
        raise ValueError("Expected one attention module per layer on an eval model")
    traces: dict[int, SliceTrace] = {}

    def wrap(module: TransolverAttention, layer: int) -> Callable[..., Tensor]:
        forward = module.forward

        @wraps(forward)
        def capture(
            x: Tensor, mask: Tensor | None = None, node_weights: Tensor | None = None
        ) -> Tensor:
            if x.shape[0] != 1 or regions.shape != (len(SLICE_REGIONS), x.shape[1]):
                raise ValueError(
                    "Slice tracing requires single-mesh inputs and aligned region masks"
                )
            with _AttentionCapture() as observed:
                result = forward(x, mask=mask, node_weights=node_weights)
            if observed.assignments is None or observed.attended is None:
                raise RuntimeError(
                    f"Native attention tensors not observed at layer {layer}"
                )
            stats = _slice_statistics(
                observed.assignments,
                regions,
                mask,
                node_weights,
                quadrature=module.use_area_quadrature,
                eps=module.quadrature_eps,
            )
            traces[layer] = SliceTrace(stats, observed.attended)
            return result

        return capture

    with ExitStack() as stack:
        for layer, module in enumerate(modules):
            stack.enter_context(patch.object(module, "forward", wrap(module, layer)))
        yield traces


def _slice_rows(traces: Mapping[int, SliceTrace]) -> dict[str, Record]:
    stats = torch.stack([traces[i].stats for i in range(N_LAYERS)]).cpu().numpy()
    return {
        key: dict(zip(SLICE_KEYS, row.tolist(), strict=True))
        for key, row in zip(
            [*(str(i) for i in range(N_LAYERS)), "layer_mean"],
            [*stats, stats.astype(np.float64).mean(axis=0)],
            strict=True,
        )
    }


def _slice_drift(traces: Mapping[str, Mapping[int, SliceTrace]]) -> Record:
    ref = (
        torch.stack([traces["07"][i].attended for i in range(N_LAYERS)])
        .float()
        .flatten(1)
    )
    ref_norm = torch.linalg.vector_norm(ref, dim=1)
    rows = {}
    for level in ("00", "09"):
        other = (
            torch.stack([traces[level][i].attended for i in range(N_LAYERS)])
            .float()
            .flatten(1)
        )
        drift = (torch.linalg.vector_norm(other - ref, dim=1) / ref_norm).cpu().tolist()
        rows[f"{level}_vs_07"] = {
            **{str(i): value for i, value in enumerate(drift)},
            "layer_mean": float(np.mean(drift)),
        }
    return rows


def interior_sample(sample: AirfoilSample, keep: BoolArray) -> AirfoilSample:
    """Keep the original interior triangles; never interpolate masked predictions."""
    if not keep[sample.aero_to_internal].all():
        raise ValueError("Outer fringe unexpectedly intersects the airfoil surface")
    index = np.full(len(keep), -1, dtype=np.int64)
    index[keep] = np.arange(np.count_nonzero(keep))
    triangles = sample.connectivity[keep[sample.connectivity].all(axis=1)]
    return replace(
        sample,
        coords=sample.coords[keep],
        u_in=sample.u_in[keep],
        sdf=sample.sdf[keep],
        normals=sample.normals[keep],
        on_surface=sample.on_surface[keep],
        u=sample.u[keep],
        p=sample.p[keep],
        wss=sample.wss[keep],
        connectivity=index[triangles],
        aero_to_internal=index[sample.aero_to_internal],
    )


@torch.no_grad()
def run_case(
    models: Mapping[str, AirfoilTransolver],
    normalizers: Mapping[str, AirfoilNormalizer],
    samples: Mapping[str, AirfoilSample],
    grid: F64,
    device: torch.device,
) -> Record:
    area, slice_rows = {}, {name: {} for name in models}
    traces: dict[str, dict[str, dict[int, SliceTrace]]] = {name: {} for name in models}
    interior, keeps, full, masked = {}, {}, {}, {}
    fidelity = torch.tensor([[FIDELITY]], dtype=torch.float32, device=device)
    for level, sample in samples.items():
        raw = nodal_area_weights(sample.coords, sample.connectivity)
        total_area = raw.sum()
        if not np.isfinite(total_area) or total_area <= 0:
            raise ValueError(f"Invalid lumped area for {sample.sample_id}/{level}")
        normalized = raw / total_area
        regions = region_masks(sample)
        area[level] = area_statistics(raw, normalized, regions)
        keep = keeps[level] = ~regions["outer_fringe_nominal"]
        trimmed = interior[level] = interior_sample(sample, keep)
        area[level]["interior_triangle_area_m2"] = float(
            nodal_area_weights(trimmed.coords, trimmed.connectivity).sum()
        )
        full_mask = torch.ones((1, len(raw)), dtype=torch.bool, device=device)
        keep_t = torch.from_numpy(keep).unsqueeze(0).to(device)
        regions_t = torch.as_tensor(
            np.stack([regions[r] for r in SLICE_REGIONS]),
            dtype=torch.float32,
            device=device,
        )
        weights = torch.as_tensor(
            normalized, dtype=torch.float32, device=device
        ).unsqueeze(0)
        masked_raw = np.where(keep, raw, 0.0)
        masked_weights = torch.as_tensor(
            masked_raw / masked_raw.sum(), dtype=torch.float32, device=device
        ).unsqueeze(0)
        for name, model in models.items():
            normalizer = normalizers[name]
            coords, features, _ = normalizer.normalize_sample(sample)
            coords_t = torch.from_numpy(coords).unsqueeze(0).to(device)
            features_t = torch.from_numpy(features).unsqueeze(0).to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                with trace_slices(model, regions_t) as observed:
                    prediction: Tensor = model(
                        coords_t,
                        features_t,
                        full_mask,
                        fidelity,
                        node_weights=weights if name == "h1" else None,
                    )
                if name == "h1":
                    counterfactual: Tensor = model(
                        coords_t,
                        features_t,
                        keep_t,
                        fidelity,
                        node_weights=masked_weights,
                    )
            traces[name][level] = observed
            slice_rows[name][level] = _slice_rows(observed)
            if name == "h1":
                full[level] = normalizer.denormalize_targets_np(
                    prediction[0].float().cpu().numpy()
                )
                masked[level] = normalizer.denormalize_targets_np(
                    counterfactual[0].float().cpu().numpy()[keep]
                )

    def metric_b(
        meshes: Mapping[str, AirfoilSample], preds: Mapping[str, F64]
    ) -> Record:
        return {
            f"{lo}_vs_{hi}": compare_pair_on_common_domain(
                meshes[lo],
                preds[lo],
                meshes[hi],
                preds[hi],
                grid,
                n_surf_grid=SURFACE_GRID,
            )
            for lo, hi in PAIRS
        }

    before = {level: full[level][keeps[level]] for level in LEVELS}
    return {
        "sample_id": samples["07"].sample_id,
        "area": area,
        "slice": slice_rows,
        "drift": {name: _slice_drift(t) for name, t in traces.items()},
        "metric_a_07": {
            "full_before": evaluate_native_accuracy(samples["07"], full["07"]),
            "interior_before": evaluate_native_accuracy(interior["07"], before["07"]),
            "interior_after": evaluate_native_accuracy(interior["07"], masked["07"]),
        },
        "metric_b": {
            "full_before": metric_b(samples, full),
            "interior_before": metric_b(interior, before),
            "interior_after": metric_b(interior, masked),
        },
    }


def aggregate_tree(rows: Sequence[Record]) -> Record:
    out: Record = aggregate_case_metrics(rows)
    out.update(
        {
            key: aggregate_tree([row[key] for row in rows])
            for key, value in rows[0].items()
            if isinstance(value, dict)
        }
    )
    return out


def markdown(report: Record) -> str:
    s = report["aggregate"]
    lines = [
        "# Stage 7A H1 diagnostic — validation only (n=16)",
        "",
        f"CUDA BF16, eval/no-grad, fidelity_raw=0.7, 80% VRAM cap; {report['elapsed_seconds']:.2f} s.",
        "All cells are case **median / mean**; fractions are in [0, 1]. Full precision and case-level rows are in the JSON.",
        "Slice summaries pool across head–slice pairs within a case/layer; layer means average all 12 layers within each case.",
        "The baseline's +1e-5 denominator can yield total pooling mass slightly below 1.",
    ]

    def fmt(cell: Mapping[str, float]) -> str:
        return (
            f"{cell['median']:.9g} / {cell['mean']:.9g}"
            if cell.get("n", 0)
            else "undefined"
        )

    def table(
        title: str,
        label: str,
        columns: Sequence[str],
        rows: Mapping[str, Sequence[str]],
    ) -> None:
        lines.extend(("", f"## {title}", ""))
        lines.append("| " + " | ".join((label, *columns)) + " |")
        lines.append("| " + " | ".join(["---"] * (len(columns) + 1)) + " |")
        lines.extend(
            "| " + " | ".join((key, *cells)) + " |" for key, cells in rows.items()
        )

    table(
        "Area concentration",
        "Metric",
        LEVELS,
        {k: [fmt(s["area"][l][k]) for l in LEVELS] for k in s["area"]["07"]},
    )
    short_slice_keys = (
        *SLICE_REGIONS,
        "near-wall >50%",
        "fringe >50%",
        "slice Kish median",
    )
    for model in ("baseline", "h1"):
        for level in LEVELS:
            table(
                f"Pooling — {model}, level {level}",
                "Layer",
                short_slice_keys,
                {
                    l: [fmt(s["slice"][model][level][l][k]) for k in SLICE_KEYS]
                    for l in REPORT_LAYERS
                },
            )
    drift_cols = tuple(
        (m, p) for m in ("baseline", "h1") for p in ("00_vs_07", "09_vs_07")
    )
    table(
        "Post-SDPA slice drift",
        "Layer",
        [f"{m} {p}" for m, p in drift_cols],
        {
            l: [fmt(s["drift"][m][p][l]) for m, p in drift_cols]
            for l in (*map(str, range(N_LAYERS)), "layer_mean")
        },
    )
    lines += [
        "",
        "The masked forward keeps original node indices, zeros excluded nodes with the model mask, and renormalizes the original lumped weights over retained nodes.",
        "Paired metrics discard triangles touching an excluded vertex for both before and after; no masked decoder output enters the metrics.",
        "Metric A uses interior native area/arc quadrature; Metric B uses shared valid points on the fixed 240 × 120 common grid and the 512-point surface arc grid.",
        "Full-before columns show standard unmasked metrics for context. Change is the percentage change of matched aggregates (negative = improved).",
    ]
    variants = ("full_before", "interior_before", "interior_after")
    for key, title, pair in (
        ("metric_a_07", "Metric A — level 07", None),
        *(
            ("metric_b", f"Metric B — {lo} vs {hi}", f"{lo}_vs_{hi}")
            for lo, hi in PAIRS
        ),
    ):
        metrics = {v: s[key][v] if pair is None else s[key][v][pair] for v in variants}
        changes = report["paired_masking_percent_change"][key]
        if pair is not None:
            changes = changes[pair]
        table(
            title,
            "Metric",
            ("Full before", "Interior before", "Interior after", "Change (%)"),
            {
                k: [
                    *(fmt(metrics[v][k]) for v in variants),
                    " / ".join(
                        f"{changes[k][stat]:.9g}"
                        if changes[k][stat] is not None
                        else "—"
                        for stat in ("median", "mean")
                    ),
                ]
                for k in metrics["interior_before"]
            },
        )
    return "\n".join(lines) + "\n"


def _percent_change(before: Record, after: Record) -> Record:
    return {
        k: _percent_change(v, after[k])
        if "n" not in v
        else {
            stat: 100.0 * (after[k][stat] / v[stat] - 1.0)
            if v["n"] == after[k]["n"] == N_CASES and v[stat] != 0
            else None
            for stat in ("median", "mean")
        }
        for k, v in before.items()
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def main() -> int:
    start = perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This diagnostic requires CUDA with BF16 support")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.80, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2)
    manifest, manifest_sha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_split_manifest.json"
    )
    protocol, protocol_sha = _read_json_with_sha256(
        ROOT / "configs" / "stage3_eval_protocol.json"
    )
    ids = [str(row["sample_id"]) for row in manifest["partitions"]["val"]]
    if len(ids) != N_CASES or len(set(ids)) != N_CASES:
        raise ValueError("Expected exactly 16 distinct validation cases")
    common = protocol["common_domain"]
    vol = common["volume_grid"]
    if (
        protocol["splits"]["val_cases"] != N_CASES
        or protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
        or (tuple(vol["x_bounds"]), tuple(vol["y_bounds"])) != (COMMON_X, COMMON_Y)
        or (vol["nx"], vol["ny"], common["surface_arc_grid"]["n_grid"])
        != (240, 120, SURFACE_GRID)
    ):
        raise ValueError("Unexpected Stage 3 evaluation protocol")
    paths = {
        f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"
        for sid in ids
        for level in LEVELS
    }
    index = {
        row["relative_path"]: row
        for row in manifest["files"]
        if row["relative_path"] in paths
    }
    if set(index) != paths:
        raise ValueError("Expected all 48 whitelisted validation files in the manifest")

    models, normalizers, provenance = {}, {}, {}
    for name, run_dir in (("baseline", BASELINE), ("h1", H1)):
        path = run_dir / "best_checkpoint.pt"
        norm_path = run_dir / "normalizer.json"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = TransolverConfig(**checkpoint["model_config"])
        if (
            config.num_layers != N_LAYERS
            or config.use_area_quadrature != (name == "h1")
            or config.quadrature_eps != 1e-15
        ):
            raise ValueError(f"Unexpected checkpoint attention configuration: {path}")
        model = AirfoilTransolver(config)
        model.load_state_dict(checkpoint["model"], strict=True)
        del checkpoint
        models[name] = model.requires_grad_(False).eval().to(device)
        normalizers[name] = AirfoilNormalizer.load_json(norm_path)
        provenance[name] = {
            "checkpoint": str(path.relative_to(ROOT)),
            "checkpoint_sha256": file_sha256_and_size(path)[0],
            "normalizer_sha256": file_sha256_and_size(norm_path)[0],
        }

    grid, _ = make_common_volume_grid(COMMON_X, COMMON_Y, nx=240, ny=120)
    print(
        f"Stage 7A: val only (n={len(ids)}), {device}, bf16, fidelity_raw={FIDELITY}",
        flush=True,
    )
    rows = []
    for i, sid in enumerate(ids, 1):
        case_start = perf_counter()
        samples = {
            level: _load_verified_sample(ROOT, index, sid, level, True)
            for level in LEVELS
        }
        rows.append(run_case(models, normalizers, samples, grid, device))
        print(
            f"[{i:02}/{N_CASES}] {sid}: {perf_counter() - case_start:.2f}s", flush=True
        )
    aggregate = aggregate_tree(rows)
    report = {
        "partition": "val",
        "n_cases": len(ids),
        "sample_ids": ids,
        "levels": LEVELS,
        "fidelity_raw": FIDELITY,
        "precision": "bf16 autocast",
        "device": torch.cuda.get_device_name(device),
        "cuda_memory_fraction": 0.80,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        "elapsed_seconds": perf_counter() - start,
        "provenance": {
            "manifest_sha256": manifest_sha,
            "protocol_sha256": protocol_sha,
            **provenance,
        },
        "common_grid": {
            "x_bounds": COMMON_X,
            "y_bounds": COMMON_Y,
            "nx": 240,
            "ny": 120,
            "surface_n": SURFACE_GRID,
        },
        "nominal_box": {"x_bounds": [-2.0, 4.0], "y_bounds": [-1.5, 1.5]},
        "aggregate": aggregate,
        "paired_masking_percent_change": {
            key: _percent_change(
                aggregate[key]["interior_before"], aggregate[key]["interior_after"]
            )
            for key in ("metric_a_07", "metric_b")
        },
        "per_case": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "h1_diagnostic_report.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUT / "h1_diagnostic_summary.md").write_text(markdown(report), encoding="utf-8")
    print(f"Finished in {report['elapsed_seconds']:.2f}s; reports: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
