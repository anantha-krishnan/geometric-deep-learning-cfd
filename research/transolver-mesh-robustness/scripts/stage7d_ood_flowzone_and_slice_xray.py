"""Run the frozen stage-7d regional and slice diagnostic on val and audited OOD only."""

from __future__ import annotations

import math
import sys
from collections import Counter
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import pearsonr, spearmanr
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import file_sha256_and_size
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from eval.metrics import _extract_freestream_conditions, sample_physical_targets
from eval.remapping import interpolate_volume_to_grid, make_common_volume_grid
from evaluate_exploratory_ood import HIGH_C, PINNED, RUNS, SOURCE, c_flags
from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from physics.quadrature import nodal_area_weights, weighted_rel_l2, weighted_rmse
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from stage7a_diagnose_h1 import SliceTrace, _AttentionCapture
from stage7c_surface_arcs import wall_weights
from stage7c_xray_h3 import validation_index

CONTINUATION = ROOT / "artifacts" / "exploratory_ood_seed43_v1_continuation"
OUT = CONTINUATION / "flowzone_slice_xray"
AUDIT = {
    "summary.json": "c640bf41c637ebb0b07a98e2506e23922ff3217e6d135877ae6869475738d5d6",
    "worker.json": "e2134004403e9eb1229d08f8c57669624bb00500125733f6c48128e87ebc5841",
}
CAP = 0.80
FIDELITY = 0.7
LAYERS = 12
REPORT_LAYERS = ("0", "6", "11", "layer_mean")
OOD_LEVELS = ("07", "09")
VAL_PAIRS = (("07", "09"), ("00", "09"))
ZONE_NAMES = ("near_wall", "wake_horiz", "wake_wind", "far_field")
VAL_ZONES = ("near_wall", "wake", "far_field")
SLICE_REGIONS = (*ZONE_NAMES, "on_surface")
ARCS = ("LE", "mid_upper", "mid_lower", "TE")
FLOW = ("u_x", "u_y", "p")
WALL = ("wall_p", "wss_x", "wss_y")
COHORTS = ("controls", "high_aoa", "high_re", "low_re", "thick")
EXPECTED_COUNTS = dict(zip(COHORTS, (6, 10, 5, 4, 8), strict=True))
CORR_FIELDS = (("rmse_dim", "u_x"), ("rmse_nd", "u_x"), ("rmse_nd", "p"))
F64 = NDArray[np.float64]
Mask = NDArray[np.bool_]
Record = dict[str, Any]
Model = tuple[AirfoilTransolver, AirfoilNormalizer, float, float]


def flow_zones(xy: F64, sdf: F64, aoa_rad: float | None) -> dict[str, Mask]:
    x, y = xy.T
    distance = sdf.reshape(-1)
    if distance.shape != x.shape or not np.isfinite(distance).all():
        raise ValueError("Expected finite wall distances aligned with coordinates")
    near = distance <= 0.05
    horizontal = (x >= 1.0) & (np.abs(y) <= 0.5) & ~near
    if aoa_rad is None:
        return {
            "near_wall": near,
            "wake": horizontal,
            "far_field": ~(near | horizontal),
        }
    c, s = math.cos(aoa_rad), math.sin(aoa_rad)
    # Rotate the trailing-edge-relative query by -AoA, not +AoA.
    sw, nw = c * (x - 1.0) + s * y, -s * (x - 1.0) + c * y
    wind = (sw >= 0.0) & (np.abs(nw) <= 0.5) & ~near
    return {
        "near_wall": near,
        "wake_horiz": horizontal,
        "wake_wind": wind,
        "far_field": ~(near | horizontal | wind),
    }


def scales(speed: float) -> F64:
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Expected positive finite freestream speed")
    return np.array([speed, speed, 0.5 * speed**2])


def pooling_stats(
    assignments: Tensor,
    regions: Tensor,
    mask: Tensor | None,
    node_weights: Tensor | None,
    *,
    quadrature: bool,
    eps: float,
) -> Tensor:
    """Mean region mass and median Kish count over (attention head, slice)."""
    _, heads, nodes, slices = assignments.shape
    if quadrature and node_weights is None:
        raise ValueError("Quadrature tracing requires native pooling weights")
    with torch.autocast(device_type=assignments.device.type, enabled=False):
        sums = assignments.new_zeros((heads, slices), dtype=torch.float32)
        squares = torch.zeros_like(sums)
        mass = sums.new_zeros((heads, regions.shape[0], slices))
        # Bound extra GPU memory independently of mesh size.
        for start in range(0, nodes, 8192):
            part = slice(start, start + 8192)
            w = assignments[0, :, part, :].float()
            if mask is not None:
                w = w * mask[0, None, part, None]
            if quadrature and node_weights is not None:
                w = w * node_weights[0, None, part, None].float()
            sums += w.sum(dim=1)
            squares += w.square().sum(dim=1)
            mass += regions[:, part] @ w
        denom = sums.clamp_min(eps) if quadrature else sums + 1e-5
        mass_mean = (mass / denom[:, None, :]).mean(dim=(0, 2))
        # Kish uses the actual weight sum, without the forward's stabilizer.
        kish = torch.where(squares > 0, sums.square() / squares, 0.0)
        return torch.cat((mass_mean, kish.flatten().quantile(0.5).reshape(1)))


@contextmanager
def trace_slices(
    model: AirfoilTransolver, regions: Tensor
) -> Generator[dict[int, SliceTrace]]:
    modules = [m for m in model.modules() if isinstance(m, TransolverAttention)]
    if model.training or len(modules) != model.config.num_layers:
        raise ValueError("Expected one native attention module per eval-model layer")
    traces: dict[int, SliceTrace] = {}

    def wrap(module: TransolverAttention, layer: int) -> Callable[..., Tensor]:
        forward = module.forward

        @wraps(forward)
        def capture(
            x: Tensor, mask: Tensor | None = None, node_weights: Tensor | None = None
        ) -> Tensor:
            if x.shape[0] != 1 or regions.shape != (len(SLICE_REGIONS), x.shape[1]):
                raise ValueError(
                    "Expected one mesh and aligned slice-region indicators"
                )
            with _AttentionCapture() as observed:
                result = forward(x, mask=mask, node_weights=node_weights)
            if (
                layer in traces
                or observed.assignments is None
                or observed.attended is None
            ):
                raise RuntimeError(
                    f"Unexpected native attention capture at layer {layer}"
                )
            stats = pooling_stats(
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


def trace_report(traces: Mapping[str, dict[int, SliceTrace]]) -> Record:
    levels: Record = {}
    for level in OOD_LEVELS:
        if list(traces[level]) != list(range(LAYERS)):
            raise RuntimeError(f"Missing or unordered trace layers at {level}")
        values = torch.stack([t.stats for t in traces[level].values()]).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite trace statistics at {level}")
        levels[level] = {
            key: dict(zip((*SLICE_REGIONS, "kish_median"), row.tolist(), strict=True))
            for key, row in zip(
                REPORT_LAYERS,
                (*values[[0, 6, 11]], values.astype(np.float64).mean(axis=0)),
                strict=True,
            )
        }
        for row in levels[level].values():
            row["wind_minus_horizontal"] = row["wake_wind"] - row["wake_horiz"]
        del levels[level]["layer_mean"]["kish_median"]
    a, b = (
        torch.stack([t.attended for t in traces[level].values()]).float().flatten(1)
        for level in OOD_LEVELS
    )
    drift = (
        (torch.linalg.vector_norm(b - a, dim=1) / torch.linalg.vector_norm(a, dim=1))
        .cpu()
        .numpy()
    )
    if not np.isfinite(drift).all():
        raise FloatingPointError(
            "Non-finite post-SDPA drift (including zero reference norm)"
        )
    return {
        "pooling": levels,
        "drift": {
            **{str(i): v for i, v in enumerate(drift.tolist())},
            "layer_mean": float(drift.astype(np.float64).mean()),
        },
    }


def paired(metrics: Mapping[str, Mapping[str, float]]) -> Record:
    a, b = metrics["baseline"], metrics["h3"]
    return {**metrics, "h3_minus_baseline": {k: b[k] - a[k] for k in a}}


def native_volume(
    sample: AirfoilSample,
    pred: Mapping[str, F64],
    zones: Mapping[str, Mask],
    scale: F64,
) -> Record:
    ref = sample_physical_targets(sample)[:, :3]
    area = nodal_area_weights(sample.coords, sample.connectivity)
    out: Record = {}
    for zone, keep in {"whole_volume": np.ones(len(ref), dtype=bool), **zones}.items():
        w = area[keep]
        row: Record = {"n_nodes": int(keep.sum()), "area": float(w.sum())}
        if row["area"] > 0:
            rms = {
                name: np.array(
                    [weighted_rmse(p[keep, i], ref[keep, i], w) for i in range(3)]
                )
                for name, p in pred.items()
            }
            for key, div in (("rmse_dim", np.ones(3)), ("rmse_nd", scale)):
                row[key] = paired(
                    {
                        name: dict(zip(FLOW, (v / div).tolist(), strict=True))
                        for name, v in rms.items()
                    }
                )
        out[zone] = row
    return out


def native_surface(sample: AirfoilSample, pred: Mapping[str, F64], q: float) -> Record:
    v = sample.aero_to_internal
    if len(np.unique(v)) != len(v):
        raise ValueError(f"Duplicate wall vertex mapping for {sample.sample_id}")
    weights, branch_status = wall_weights(
        sample.coords[v],
        sample.aero_line_connectivity,
        sample.aero_line_length.reshape(-1),
    )
    ref = sample_physical_targets(sample)[v, 2:5] / q
    vals = {name: p[v, 2:5] / q for name, p in pred.items()}
    out: Record = {}
    for arc in ARCS:
        w, segments = weights.get(arc, (np.zeros(len(v)), 0))
        length = float(w.sum())
        row: Record = {
            "arc_length": length,
            "n_segments": segments,
            "status": "ok"
            if length > 0
            else ("absent" if arc in weights else branch_status),
        }
        if length > 0:
            row["rmse_nd"] = paired(
                {
                    name: {
                        c: weighted_rmse(p[:, i], ref[:, i], w)
                        for i, c in enumerate(WALL)
                    }
                    for name, p in vals.items()
                }
            )
        out[arc] = row
    return out


def nearest_wall_distance(points: F64, sample: AirfoilSample) -> F64:
    """Exact distance to native 07 wall segments for points outside its SDF support."""
    wall = sample.coords[sample.aero_to_internal]
    segments = wall[sample.aero_line_connectivity]
    a = segments[:, 0]
    ab = segments[:, 1] - a
    length_sq = np.square(ab).sum(axis=1)
    if np.any(length_sq <= 0):
        raise ValueError("Invalid 07 fallback wall segments")
    out = np.empty(len(points))
    for start in range(0, len(points), 512):
        part = slice(start, start + 512)
        ap = points[part, None, :] - a
        t = np.clip((ap * ab).sum(axis=2) / length_sq, 0, 1)
        out[part] = np.sqrt(np.square(ap - t[:, :, None] * ab).sum(axis=2).min(axis=1))
    return out


def regional_metric_b(
    samples: Mapping[str, AirfoilSample],
    predictions: Mapping[str, Mapping[str, F64]],
    grid: F64,
    pairs: Sequence[tuple[str, str]],
    scale: F64,
    aoa: float | None,
) -> Record:
    mapped, valid = {}, {}
    for level, sample in samples.items():
        values = [predictions[name][level][:, :3] for name in RUNS]
        if level == "07":
            values.append(sample.sdf.reshape(-1, 1))
        mapped[level], valid[level] = interpolate_volume_to_grid(
            sample.coords, sample.connectivity, np.column_stack(values), grid
        )
    sdf = mapped["07"][:, -1].copy()
    shared_any = np.logical_or.reduce([valid[a] & valid[b] for a, b in pairs])
    fallback = shared_any & ~valid["07"]
    if np.any(fallback):
        sdf[fallback] = nearest_wall_distance(grid[fallback], samples["07"])
    out: Record = {}
    for a, b in pairs:
        shared = valid[a] & valid[b]
        if not shared.any():
            raise ValueError(
                f"No shared fluid support for {samples[a].sample_id}: {a} vs {b}"
            )
        regions = flow_zones(grid[shared], sdf[shared], aoa)
        row: Record = {
            "n_shared_points": int(shared.sum()),
            "n_wall_distance_fallback": int((shared & fallback).sum()),
            "regions": {},
        }
        for region, keep in regions.items():
            n = int(keep.sum())
            stats: Record = {"n_points": n}
            row["regions"][region] = stats
            if n == 0:
                continue
            rmse, rel_l2 = {}, {}
            w = np.ones(n)
            for j, name in enumerate(RUNS):
                channels = slice(3 * j, 3 * j + 3)
                x, y = (
                    mapped[a][shared][keep, channels],
                    mapped[b][shared][keep, channels],
                )
                xn, yn = x / scale, y / scale
                rmse[name] = {
                    c: weighted_rmse(xn[:, i], yn[:, i], w) for i, c in enumerate(FLOW)
                }
                rmse[name]["overall"] = weighted_rmse(xn, yn, w)
                rel_l2[name] = {
                    c: weighted_rel_l2(x[:, i], y[:, i], w) for i, c in enumerate(FLOW)
                }
                rel_l2[name].update(
                    overall=weighted_rel_l2(x, y, w),
                    overall_nd=weighted_rel_l2(xn, yn, w),
                )
            stats.update(rmse_nd=paired(rmse), relative_l2=paired(rel_l2))
        out[f"{a}_vs_{b}"] = row
    return out


def audited_json(path: Path, digest: str) -> Record:
    obj, actual = _read_json_with_sha256(path)
    if digest != actual:
        raise ValueError(f"Audit digest mismatch: {path}")
    return obj


def audited_ood() -> tuple[Record, dict[str, Record], Record]:
    selection = audited_json(SOURCE / "selection.json", PINNED["selection.json"])
    receipt = audited_json(
        SOURCE / "metric_c_cases.json", PINNED["metric_c_cases.json"]
    )
    summary = audited_json(CONTINUATION / "summary.json", AUDIT["summary.json"])
    worker = audited_json(CONTINUATION / "worker.json", AUDIT["worker.json"])
    selected, progress = selection["selected"], summary["progress"]
    cfd = {r["sample_id"]: r for r in receipt["cases"]}
    ids = [c["sample_id"] for c in selected]
    if (
        len(ids) != 33
        or len(set(ids)) != 33
        or set(ids) != cfd.keys()
        or len(receipt["cases"]) != 33
        or summary["status_counts"] != {"complete": 33}
        or receipt["selection_sha256"] != PINNED["selection.json"]
    ):
        raise ValueError("Expected the complete audited 33-case OOD selection")
    for c, row in zip(selected, progress, strict=True):
        r = cfd[c["sample_id"]]
        flags = c_flags(r["metrics"])
        if (
            (row["sample_id"], row["group"]) != (c["sample_id"], c["group"])
            or r["group"] != c["group"]
            or row["high_c_flags"] != flags
            or row["status"] != "complete"
            or r["status"] != "complete"
        ):
            raise ValueError(f"OOD audit mismatch: {c['sample_id']}")
        c["high_c_flags"] = flags
        c["cohort"] = "controls" if c["group"] == "approximate_control" else c["group"]
    if Counter(c["cohort"] for c in selected) != EXPECTED_COUNTS:
        raise ValueError("Unexpected OOD cohort counts")
    return selection, cfd, worker["models"]


def load_ood_sample(case: Record, receipt: Record, level: str) -> AirfoilSample:
    sid = case["sample_id"]
    if level not in OOD_LEVELS or receipt["sample_id"] != sid:
        raise ValueError("Not an allowed OOD mesh")
    h5 = SOURCE / "hdf5" / sid / f"{level}.h5"
    entry = receipt["files"][level]
    if file_sha256_and_size(h5) != (entry["sha256"], entry["bytes"]):
        raise ValueError(f"OOD mesh receipt mismatch: {sid}/{level}")
    sample = load_airfoil_hdf5(h5)
    if (sample.sample_id, sample.fidelity_id) != (sid, level) or len(
        sample.coords
    ) != int(case["expected_levels"][level]["n_nodes"]):
        raise ValueError(f"Unexpected OOD mesh identity or size: {sid}/{level}")
    return sample


def load_models(
    audited: Record, source_meta: Mapping[str, str], revision: str, device: torch.device
) -> dict[str, Model]:
    models = {}
    for name, run in RUNS.items():
        folder = ROOT / "artifacts" / run
        expected = audited[name]
        record = audited_json(folder / "run_record.json", expected["run_record_sha256"])
        ckpt_path, norm_path = folder / "best_checkpoint.pt", folder / "normalizer.json"
        for path, key in (
            (ckpt_path, "checkpoint_sha256"),
            (norm_path, "normalizer_sha256"),
        ):
            if file_sha256_and_size(path)[0] != expected[key]:
                raise ValueError(f"Frozen model receipt mismatch: {path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = TransolverConfig(**checkpoint["model_config"])
        train, meta = checkpoint["config"], record["manifest_meta"]
        beta, eps = (
            train.get("quadrature_sdf_beta", 0.0),
            train.get("quadrature_sdf_delta", 1e-4),
        )
        if (
            (train["seed"], train["train_level"], train["fixed_fidelity"])
            != (43, "07", FIDELITY)
            or (cfg.num_layers, cfg.use_area_quadrature, cfg.coord_scale, beta, eps)
            != (LAYERS, name == "h3", 1000.0, float(name == "h3"), 1e-4)
            or (record["status"], record["run_id"], record["best_step"])
            != ("completed", expected["run_id"], checkpoint["step"])
            or (
                meta["split_manifest_sha256"],
                meta["eval_protocol_sha256"],
                meta["dataset_revision"],
            )
            != (source_meta["split"], source_meta["protocol"], revision)
        ):
            raise ValueError(f"Unexpected frozen inference configuration: {ckpt_path}")
        model = AirfoilTransolver(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        models[name] = (
            model.requires_grad_(False).eval().to(device),
            AirfoilNormalizer.load_json(norm_path),
            beta,
            eps,
        )
        del checkpoint
    return models


def infer(
    samples: Mapping[str, AirfoilSample],
    models: Mapping[str, Model],
    device: torch.device,
    *,
    aoa: float | None = None,
    sanity: bool = False,
) -> tuple[dict[str, dict[str, F64]], Record, Record]:
    predictions: dict[str, dict[str, F64]] = {name: {} for name in models}
    traces, errors = {}, {}
    indicators = {}
    if aoa is not None:
        for level, sample in samples.items():
            masks = flow_zones(sample.coords, sample.sdf, aoa)
            masks["on_surface"] = sample.on_surface.reshape(-1) > 0.5
            indicators[level] = torch.as_tensor(
                np.stack([masks[k] for k in SLICE_REGIONS]),
                dtype=torch.float32,
                device=device,
            )
    for name, (model, norm, beta, eps) in models.items():
        predict = partial(
            predict_physical_fields,
            model,
            normalizer=norm,
            fixed_fidelity=FIDELITY,
            device=device,
            autocast_bf16=True,
            quadrature_sdf_beta=beta,
            quadrature_sdf_delta=eps,
        )
        observed = {}
        for level, sample in samples.items():
            if aoa is None:
                predictions[name][level] = predict(sample=sample)
                continue
            with trace_slices(model, indicators[level]) as current:
                result = predict(sample=sample)
            predictions[name][level] = result
            observed[level] = current
            if sanity:
                plain = predict(sample=sample)
                difference = float(np.max(np.abs(result - plain)))
                if not np.array_equal(result, plain) or difference != 0:
                    raise RuntimeError(
                        f"Slice tracing changed {name} prediction on {sample.sample_id}/{level}"
                    )
                errors.setdefault(name, {})[level] = difference
        if aoa is not None:
            traces[name] = trace_report(observed)
    return predictions, traces, errors


def case_medians(rows: Sequence[Record]) -> Record:
    """Summarize numeric leaves with explicit per-field support; never impute an empty zone."""
    out: Record = {}
    for k in dict.fromkeys(key for row in rows for key in row):
        values = [r[k] for r in rows if k in r]
        out[k] = (
            case_medians(values)
            if isinstance(values[0], dict)
            else {"n": len(values), "median": median(values)}
        )
    return out


def correlations(rows: Sequence[Record]) -> Record:
    out: Record = {}
    for name in RUNS:
        for region in ("whole_volume", *ZONE_NAMES):
            target = out.setdefault(name, {}).setdefault(region, {})
            for kind, channel in CORR_FIELDS:
                pairs = [
                    (r["u_inf"], r["native_07"][region][kind][name][channel])
                    for r in rows
                    if kind in r["native_07"][region]
                ]
                result: Record = {"n": len(pairs), "spearman": None, "pearson": None}
                if len(pairs) >= 2:
                    x, y = np.asarray(pairs, dtype=np.float64).T
                    if np.ptp(x) > 0 and np.ptp(y) > 0:
                        result.update(
                            spearman=float(spearmanr(x, y)[0]),
                            pearson=float(pearsonr(x, y)[0]),
                        )
                target[f"{kind}_{channel}"] = result
    return out


def summarize_ood(rows: Sequence[Record]) -> Record:
    cohorts = {}
    for group in COHORTS:
        members = [r for r in rows if r["cohort"] == group]
        subsets = {"all": members}
        if group in ("high_aoa", "thick"):
            subsets["unflagged"] = [r for r in members if not r["high_c_flags"]]
        cohorts[group] = {}
        for subset, cases in subsets.items():
            cohorts[group][subset] = {
                "n": len(cases),
                "sample_ids": [r["sample_id"] for r in cases],
                "n_cfd_flagged": sum(bool(r["high_c_flags"]) for r in cases),
                "u_inf_median": median(r["u_inf"] for r in cases),
                **{
                    k: case_medians([r[k] for r in cases])
                    for k in ("native_07", "metric_b", "slices")
                },
                "surface_07": case_medians(
                    [
                        {
                            arc: {k: v for k, v in data.items() if k != "status"}
                            for arc, data in r["surface_07"].items()
                        }
                        for r in cases
                    ]
                ),
            }
    speed_cohorts = ("low_re", "controls", "high_re")
    return {
        "cohorts": cohorts,
        "speed_error_correlations": {
            **{
                g: correlations([r for r in rows if r["cohort"] == g])
                for g in speed_cohorts
            },
            "pooled": correlations([r for r in rows if r["cohort"] in speed_cohorts]),
        },
    }


def fmt(value: float | None) -> str:
    return "â€”" if value is None else f"{value:.6g}"


def med(row: Record, key: str) -> float | None:
    return row.get(key, {}).get("median")


def paired_cells(row: Record, key: str, channel: str) -> list[str]:
    block = row.get(key, {})
    values = [
        block.get(name, {}).get(channel, {})
        for name in ("baseline", "h3", "h3_minus_baseline")
    ]
    return [str(values[0].get("n", 0)), *[fmt(v.get("median")) for v in values]]


def table(
    lines: list[str], columns: Sequence[str], rows: Iterator[Sequence[str]]
) -> None:
    lines.extend(
        (
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        )
    )
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    lines.append("")


def markdown(result: Record) -> str:
    lines = [
        "# Stage 7d: regional Metric B and exploratory OOD slice X-ray",
        "",
        "Frozen seed-43 Baseline and H3; CUDA bf16 autocast, eval/no-grad, fidelity 0.7, allocator cap 80%.",
        (
            f"Traced vs. ordinary predictions (max absolute difference): `{result['trace_parity']['max_abs_diff']}` "
            f"on OOD case `{result['trace_parity']['sample_id']}` for both meshes and models."
        ),
        "",
        "All tabulated metrics are case medians unless indicated. The delta is the median of paired H3âˆ’Baseline differences, not the difference of the medians. `n` is the available paired case count. No confirmatory test cases were loaded.",
        "Metric B is evaluated only on pairwise shared fluid grid points, with level 09 as the relative-L2 reference. Near-wall masks use interpolated level-07 SDF (exact segment distance only if 07 does not cover a shared point). `overall` relative L2 preserves official dimensional Metric B; `overall_nd` uses nondimensional channels before pooling. Overall RMSE uses the norm across channels, without dividing by their number.",
        "The horizontal and wind-aligned wakes can overlap. `on_surface` also overlaps `near_wall`; the five slice masses need not sum to one. Native flow RMSE uses nodal triangle-area weights; arc RMSE uses clipped native segment-length weights. Velocity scales by Uâˆž, kinematic pressure and wall shear by Â½UâˆžÂ², without pressure re-gauging.",
        "`controls` is the reporting alias for the audit label `approximate_control`. Unflagged uses the original 07-vs-09 CFD flags; it is a sensitivity subset, not a separate cohort.",
        "",
        "## A. Validation (16 cases): regional Metric B",
        "",
    ]
    pair_cols = ("n", "Baseline", "H3", "Paired H3âˆ’Baseline")
    val = result["val"]["metric_b_medians"]
    table(
        lines,
        ("Pair", "Region", "Metric", "Channel", *pair_cols),
        (
            [
                pair,
                zone,
                key,
                channel,
                *paired_cells(val[pair]["regions"][zone], key, channel),
            ]
            for pair in val
            for zone in VAL_ZONES
            for key in ("rmse_nd", "relative_l2")
            for channel in (
                *FLOW,
                "overall",
                *(("overall_nd",) if key == "relative_l2" else ()),
            )
        ),
    )
    lines += ["## B. Exploratory OOD (33 cases): native and cross-mesh errors", ""]
    for cohort, subsets in result["ood"]["cohorts"].items():
        for subset, row in subsets.items():
            lines += [
                f"### {cohort} / {subset} (n={row['n']}, CFD flagged={row['n_cfd_flagged']})",
                "",
                "**Native 07 volume RMSE** (dimensional velocity: m/s; pressure: mÂ²/sÂ²)",
                "",
            ]
            table(
                lines,
                ("Region", "Channel", "Scale", *pair_cols),
                (
                    [
                        zone,
                        channel,
                        kind,
                        *paired_cells(row["native_07"][zone], kind, channel),
                    ]
                    for zone in ("whole_volume", *ZONE_NAMES)
                    for channel in FLOW
                    for kind in ("rmse_dim", "rmse_nd")
                ),
            )
            lines += ["**Native 07 surface arc nondimensional RMSE**", ""]
            table(
                lines,
                ("Arc", "Channel", *pair_cols),
                (
                    [
                        arc,
                        channel,
                        *paired_cells(row["surface_07"][arc], "rmse_nd", channel),
                    ]
                    for arc in ARCS
                    for channel in WALL
                ),
            )
            lines += ["**07 vs 09 regional Metric B**", ""]
            table(
                lines,
                ("Region", "Metric", "Channel", *pair_cols),
                (
                    [
                        zone,
                        key,
                        channel,
                        *paired_cells(
                            row["metric_b"]["07_vs_09"]["regions"][zone], key, channel
                        ),
                    ]
                    for zone in ZONE_NAMES
                    for key in ("rmse_nd", "relative_l2")
                    for channel in (
                        *FLOW,
                        "overall",
                        *(("overall_nd",) if key == "relative_l2" else ()),
                    )
                ),
            )
    lines += [
        "## C. Exploratory OOD: slice drift, pooling, and speed correlations",
        "",
        "Drift is the native post-SDPA Frobenius change relative to 07, without token matching. Pooling masses are means over (head, slice); Kish counts are medians over (head, slice), in effective nodes. `layer_mean` averages layers within each case before the case median.",
        "",
    ]
    cohorts = result["ood"]["cohorts"]
    for cohort, subsets in cohorts.items():
        for subset, row in subsets.items():
            title = f"{cohort} / {subset} (n={row['n']})"
            lines += [f"### {title}", ""]
            slices = row["slices"]
            table(
                lines,
                ("Layer", "Baseline drift", "H3 drift"),
                (
                    [layer, *[fmt(med(slices[name]["drift"], layer)) for name in RUNS]]
                    for layer in (*map(str, range(LAYERS)), "layer_mean")
                ),
            )
            pool_keys = (*SLICE_REGIONS, "wind_minus_horizontal", "kish_median")
            table(
                lines,
                ("Mesh", "Layer", "Model", *pool_keys),
                (
                    [
                        level,
                        layer,
                        name,
                        *[
                            fmt(med(slices[name]["pooling"][level][layer], k))
                            for k in pool_keys
                        ],
                    ]
                    for level in OOD_LEVELS
                    for layer in REPORT_LAYERS
                    for name in RUNS
                ),
            )
    lines += [
        "### High AoA wake orientation contrast",
        "",
        "Paired within each case: wind-aligned mass minus horizontal mass. Positive values indicate more mass inside the wind-aligned mask, not a causal redistribution.",
        "",
    ]
    table(
        lines,
        (
            "Cohort/subset",
            "Model",
            "Mesh",
            "Wake horizontal",
            "Wake wind",
            "Wind minus horizontal",
        ),
        (
            [
                f"{group}/{subset}",
                name,
                level,
                *[
                    fmt(med(pool, k))
                    for k in ("wake_horiz", "wake_wind", "wind_minus_horizontal")
                ],
            ]
            for group in ("controls", "high_aoa")
            for subset, row in cohorts[group].items()
            for name in RUNS
            for level in OOD_LEVELS
            for pool in (row["slices"][name]["pooling"][level]["layer_mean"],)
        ),
    )
    lines += [
        "### Thick vs. controls: change in cohort medians",
        "",
        "These are differences of cohort medians, not matched case deltas; raw Kish counts can depend on node counts.",
        "",
    ]
    table(
        lines,
        (
            "Thick subset",
            "Model",
            "Mesh",
            "Layer",
            "Î” near wall",
            "Î” on surface",
            "Î” Kish",
        ),
        (
            [
                subset,
                name,
                level,
                layer,
                *[
                    fmt(deltas.get(k))
                    for k in ("near_wall", "on_surface", "kish_median")
                ],
            ]
            for subset, models in result["ood"]["thick_minus_controls"].items()
            for name in RUNS
            for level, layers in models[name].items()
            for layer, deltas in layers.items()
        ),
    )
    lines += [
        "### Speed and native 07 errors",
        "",
        "Cohort medians for whole-volume error. Correlations are descriptive within cohorts and pooled across low-Re, controls and high-Re; small cohorts and speed/Re confounding prevent a causal attribution.",
        "",
    ]
    table(
        lines,
        (
            "Cohort",
            "Median Uâˆž [m/s]",
            "Model",
            "RMSE(u_x) [m/s]",
            "RMSE(u_x)/Uâˆž",
            "RMSE(p)/(Â½UâˆžÂ²)",
        ),
        (
            [
                group,
                fmt(row["u_inf_median"]),
                name,
                *[
                    fmt(med(row["native_07"]["whole_volume"][kind][name], channel))
                    for kind, channel in CORR_FIELDS
                ],
            ]
            for group in ("low_re", "controls", "high_re")
            for row in (cohorts[group]["all"],)
            for name in RUNS
        ),
    )
    table(
        lines,
        (
            "Cohort",
            "Model",
            "Region",
            "Native 07 error",
            "n",
            "Spearman Ï",
            "Pearson r",
        ),
        (
            [
                group,
                name,
                zone,
                metric,
                str(stats["n"]),
                fmt(stats["spearman"]),
                fmt(stats["pearson"]),
            ]
            for group, models in result["ood"]["speed_error_correlations"].items()
            for name, zones in models.items()
            for zone, metrics in zones.items()
            for metric, stats in metrics.items()
        ),
    )
    return "\n".join(lines)


def thick_contrasts(cohorts: Record) -> Record:
    out = {}
    for subset, row in cohorts["thick"].items():
        out[subset] = {}
        for name in RUNS:
            thick = row["slices"][name]["pooling"]
            controls = cohorts["controls"]["all"]["slices"][name]["pooling"]
            out[subset][name] = {
                level: {
                    layer: {
                        k: values[k]["median"] - controls[level][layer][k]["median"]
                        for k in ("near_wall", "on_surface", "kish_median")
                        if k in values
                    }
                    for layer, values in layers.items()
                }
                for level, layers in thick.items()
            }
    return out


@torch.no_grad()
def main() -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selection, receipt, model_metadata = audited_ood()
    source_meta = selection["inputs_sha256"]
    manifest = audited_json(
        ROOT / "configs" / "stage3_split_manifest.json", source_meta["split"]
    )
    protocol = audited_json(
        ROOT / "configs" / "stage3_eval_protocol.json", source_meta["protocol"]
    )
    vol = protocol["common_domain"]["volume_grid"]
    if (
        vol != selection["protocol_grid"]["volume_grid"]
        or (vol["nx"], vol["ny"]) != (240, 120)
        or protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
    ):
        raise ValueError("Unexpected Metric B grid or fidelity convention")
    grid, _ = make_common_volume_grid(
        tuple(vol["x_bounds"]), tuple(vol["y_bounds"]), vol["nx"], vol["ny"]
    )
    prior = _read_json_with_sha256(
        ROOT / "artifacts" / RUNS["h3"] / "eval_val" / "stage5_summary.json"
    )[0]
    val_ids, index = validation_index(manifest, prior)
    if set(val_ids) & receipt.keys():
        raise ValueError("Val and audited exploratory cases must be disjoint")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 is required; no CPU fallback")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    models = load_models(
        model_metadata, source_meta, selection["dataset_revision"], device
    )

    val_rows: list[Record] = []
    for i, sid in enumerate(val_ids, 1):
        samples = {
            level: _load_verified_sample(ROOT, index, sid, level, True)
            for level in ("00", "07", "09")
        }
        speed, angle = _extract_freestream_conditions(samples["07"])
        for sample in samples.values():
            if not np.allclose(
                _extract_freestream_conditions(sample),
                (speed, angle),
                rtol=0,
                atol=1e-6,
            ):
                raise ValueError(f"Val freestream mismatch across meshes: {sid}")
        pred, _, _ = infer(samples, models, device)
        val_rows.append(
            {
                "sample_id": sid,
                "u_inf": speed,
                "aoa_deg": angle,
                "metric_b": regional_metric_b(
                    samples, pred, grid, VAL_PAIRS, scales(speed), None
                ),
            }
        )
        print(f"val {i}/16 {sid} complete", flush=True)

    ood_rows: list[Record] = []
    parity = {}
    for i, case in enumerate(selection["selected"], 1):
        sid, speed, angle = case["sample_id"], case["u_inf"], case["aoa_deg"]
        scale, aoa = scales(speed), math.radians(angle)
        samples = {
            level: load_ood_sample(case, receipt[sid], level) for level in OOD_LEVELS
        }
        for sample in samples.values():
            if not np.allclose(
                _extract_freestream_conditions(sample),
                (speed, angle),
                rtol=0,
                atol=1e-6,
            ):
                raise ValueError(
                    f"OOD freestream differs from audited selection: {sid}/{sample.fidelity_id}"
                )
        pred, trace, sanity = infer(samples, models, device, aoa=aoa, sanity=i == 1)
        if sanity:
            parity = {"sample_id": sid, "max_abs_diff": sanity}
        ref = samples["07"]
        native = {name: by_level["07"] for name, by_level in pred.items()}
        ood_rows.append(
            {
                **{
                    k: case[k]
                    for k in (
                        "sample_id",
                        "group",
                        "cohort",
                        "high_c_flags",
                        "u_inf",
                        "aoa_deg",
                        "reynolds",
                        "thickness_pct",
                    )
                },
                "n_nodes_by_level": {
                    level: len(sample.coords) for level, sample in samples.items()
                },
                "native_07": native_volume(
                    ref, native, flow_zones(ref.coords, ref.sdf, aoa), scale
                ),
                "surface_07": native_surface(ref, native, float(scale[2])),
                "metric_b": regional_metric_b(
                    samples, pred, grid, (("07", "09"),), scale, aoa
                ),
                "slices": trace,
            }
        )
        print(f"OOD {i}/33 {sid} [{case['cohort']}] complete", flush=True)

    ood = summarize_ood(ood_rows)
    ood["thick_minus_controls"] = thick_contrasts(ood["cohorts"])
    result = {
        "provenance": {
            "models": model_metadata,
            "dataset_revision": selection["dataset_revision"],
            "audit_sha256": {**PINNED, **AUDIT},
            "source_input_sha256": source_meta,
            "grid": vol,
            "high_c_thresholds": HIGH_C,
            "seed": 43,
            "fixed_fidelity_raw": FIDELITY,
            "precision": "CUDA bf16 autocast",
            "eval": True,
            "no_grad": True,
            "allocator_fraction": CAP,
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "elapsed_seconds": perf_counter() - start,
        },
        "trace_parity": parity,
        "val": {
            "n": len(val_rows),
            "levels": ["00", "07", "09"],
            "cases": val_rows,
            "metric_b_medians": case_medians([r["metric_b"] for r in val_rows]),
        },
        "ood": {
            "n": len(ood_rows),
            "levels": list(OOD_LEVELS),
            "cases": ood_rows,
            **ood,
        },
    }
    md = markdown(result)
    OUT.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(result, OUT / "ood_flowzone_slice_xray.json")
    (OUT / "ood_flowzone_slice_xray_summary.md").write_text(md, encoding="utf-8")
    print(f"Wrote {OUT}; {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
