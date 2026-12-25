"""Run the five zero-training Stage 6 diagnostics on the pinned 16 val cases only."""

from __future__ import annotations

import math
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from numpy.typing import NDArray
from scipy.spatial import KDTree
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from data.download import file_sha256_and_size
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from eval.metrics import (
    PHYSICAL_REGIONS,
    VOLUME_CHANNEL_NAMES,
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    compute_physical_region_masks,
    evaluate_native_accuracy,
    sample_physical_targets,
    surface_vertex_length_weights,
)
from eval.remapping import interpolate_volume_to_grid, make_common_volume_grid
from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from physics.quadrature import nodal_area_weights, weighted_rel_l2
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from train.trainer import git_provenance

RUN = ROOT / "artifacts" / "stage4_baseline" / "baseline_lvl07_seed43"
STAGE5 = ROOT / "artifacts" / "stage5_eval" / RUN.name / "val" / "stage5_summary.json"
OUT = ROOT / "artifacts" / "stage6_probes"
LEVELS = ("00", "07", "09")
PAIRS = (("00", "07"), ("07", "09"), ("00", "09"))
B_KEYS = (
    "volume_rel_l2",
    "volume_rel_l2_p",
    "volume_rel_l2_ux",
    "surface_rel_l2",
    "abs_diff_cd",
    "abs_diff_cl",
)
A_KEYS = (
    "volume_weighted_rel_l2",
    "volume_weighted_rel_l2_p",
    "volume_weighted_rel_l2_ux",
    "surface_weighted_rel_l2",
    "abs_err_cd_vs_of",
    "abs_err_cl_vs_of",
)
SUBSETS = ("09_full", "09_uniform", "09_density_matched", "09_nearest_to_07")
SIGMAS = (1e-4, 1e-3, 5e-3, 1e-2)
SHIFT = 1e-3
FIDELITY = 0.7
SURFACE_GRID = 512
NBINS = 12
NVAL = 16
F64 = NDArray[np.float64]
F32 = NDArray[np.float32]
I64 = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SliceTrace:
    pooled: Tensor
    attended: Tensor
    entropy: Tensor | None


def _normalized_entropy(weights: Tensor, mask: Tensor | None) -> Tensor:
    """Head/node mean, without a full-size float32 temporary on the fine mesh."""
    n_slices = weights.shape[-1]
    if n_slices == 1:
        return weights.new_zeros((), dtype=torch.float32)
    total = weights.new_zeros((), dtype=torch.float32)
    for chunk in weights.split(2048, dim=2):
        p = chunk.float()
        total -= (p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum()
    n_nodes = mask.sum() if mask is not None else weights.shape[0] * weights.shape[2]
    return total / (n_nodes * weights.shape[1] * math.log(n_slices))


def _traced_attention(
    module: TransolverAttention,
    traces: dict[int, SliceTrace],
    layer: int,
    donor: Tensor | None,
    entropy: bool,
    x: Tensor,
    mask: Tensor | None = None,
    node_weights: Tensor | None = None,
) -> Tensor:
    """Mirror the frozen attention path; intervene only between SDPA and deslicing."""
    del node_weights
    x_mid = rearrange(module.x_proj(x), "b n (h c) -> b h n c", c=module.head_dim)
    fx_mid = rearrange(module.fx_proj(x), "b n (h c) -> b h n c", c=module.head_dim)
    weights = F.softmax(module.slice_proj(x_mid) / module.temperature, dim=-1)
    if mask is not None:
        mask_4d = rearrange(mask, "b n -> b 1 n 1").to(dtype=weights.dtype)
        weights = weights * mask_4d
        fx_mid = fx_mid * mask_4d
    scale = (weights.sum(dim=2) + 1e-5).unsqueeze(-1)
    pooled = einsum(fx_mid, weights, "b h n c, b h n g -> b h g c") / scale
    qkv = rearrange(module.qkv(pooled), "b h g (thr c) -> thr b h g c", thr=3)
    attended = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=0.0)
    traces[layer] = SliceTrace(
        pooled.detach(),
        attended.detach(),
        _normalized_entropy(weights, mask) if entropy else None,
    )
    if donor is not None:
        if (
            donor.shape != attended.shape
            or donor.dtype != attended.dtype
            or donor.device != attended.device
        ):
            raise ValueError(f"Incompatible frozen slice tokens at layer {layer}")
        attended = donor
    merged = einsum(attended, weights, "b h g c, b h n g -> b h n c")
    return module.readout(rearrange(merged, "b h n d -> b n (h d)"))


@contextmanager
def trace_slices(
    model: AirfoilTransolver,
    *,
    donor: Mapping[int, SliceTrace] | None = None,
    entropy: bool = False,
) -> Generator[dict[int, SliceTrace]]:
    """Temporarily wrap instance forwards; never change parameters, topology, or source."""
    modules = [m for m in model.modules() if isinstance(m, TransolverAttention)]
    if model.training or len(modules) != model.config.num_layers:
        raise ValueError(
            "Slice tracing requires an eval-mode Transolver with one attention per layer"
        )
    if donor is not None and set(donor) != set(range(len(modules))):
        raise ValueError("Frozen donor must provide every layer")
    traces: dict[int, SliceTrace] = {}
    with ExitStack() as stack:
        for layer, module in enumerate(modules):
            forward = partial(
                _traced_attention,
                module,
                traces,
                layer,
                None if donor is None else donor[layer].attended,
                entropy,
            )
            stack.enter_context(patch.object(module, "forward", forward))
        yield traces


@torch.no_grad()
def _predict_arrays(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    coords: F32,
    features: F32,
) -> F64:
    """Stage 5 inference contract for interventions with changed inputs/node counts."""
    coords_t = torch.from_numpy(coords).unsqueeze(0).to(device)
    features_t = torch.from_numpy(features).unsqueeze(0).to(device)
    mask = torch.ones((1, len(coords)), dtype=torch.bool, device=device)
    fidelity = torch.tensor([[FIDELITY]], dtype=torch.float32, device=device)
    with torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        out: Tensor = model(coords_t, features_t, mask, fidelity)
    pred = normalizer.denormalize_targets_np(out[0].float().cpu().numpy())
    if not np.isfinite(pred).all():
        raise FloatingPointError("Non-finite intervention prediction")
    return pred


def _slice_drift(target: Tensor, ref: Tensor) -> float:
    reference = ref.to(dtype=torch.float64)
    return float(
        (
            torch.linalg.vector_norm(target - reference)
            / torch.linalg.vector_norm(reference)
        ).item()
    )


def density_matched_indices(
    ref_bins: I64, fine_bins: I64, rng: np.random.Generator
) -> I64:
    """Use all feasible bin quotas first, then fill deficits from nearest surplus bins.

    Bin IDs encode (region, log-sdf bin, x bin). Preference is same region,
    then squared distance on the two bin axes, then lower flat bin ID.
    """
    n_bins = len(PHYSICAL_REGIONS) * NBINS**2
    if len(ref_bins) > len(fine_bins) or min(len(ref_bins), len(fine_bins)) == 0:
        raise ValueError("Density matching requires 0 < reference size <= fine size")
    if any(np.any((bins < 0) | (bins >= n_bins)) for bins in (ref_bins, fine_bins)):
        raise ValueError("Density matching received an invalid bin ID")
    counts = np.bincount(ref_bins, minlength=n_bins)
    perm = rng.permutation(len(fine_bins))
    groups = np.split(
        perm[np.argsort(fine_bins[perm], kind="stable")],
        np.cumsum(np.bincount(fine_bins, minlength=n_bins))[:-1],
    )
    used = np.minimum(counts, [len(group) for group in groups])
    chosen = [group[:n] for group, n in zip(groups, used, strict=True) if n]
    bins = np.arange(n_bins, dtype=np.int64)
    region, sdf_bin, x_bin = bins // NBINS**2, bins // NBINS % NBINS, bins % NBINS
    for source in np.flatnonzero(counts > used):
        remaining = counts[source] - used[source]
        dist = (sdf_bin - sdf_bin[source]) ** 2 + (x_bin - x_bin[source]) ** 2
        dist += (region != region[source]) * (2 * NBINS**2)
        for dest in np.argsort(dist, kind="stable"):
            taken = min(remaining, len(groups[dest]) - used[dest])
            if taken:
                chosen.append(groups[dest][used[dest] : used[dest] + taken])
                used[dest] += taken
                remaining -= taken
            if not remaining:
                break
        if remaining:
            raise AssertionError("Density matching unexpectedly exhausted all nodes")
    return np.asarray(np.sort(np.concatenate(chosen)), dtype=np.int64)


def _spatial_bins(ref: AirfoilSample, fine: AirfoilSample) -> tuple[I64, I64, F64, F64]:
    """Use shared equal-width bin edges spanning the pooled 07/09 physical ranges."""
    x = [s.coords[:, 0] for s in (ref, fine)]
    log_sdf = [np.log10(s.sdf[:, 0] + 1e-5) for s in (ref, fine)]
    x_edges = np.linspace(
        min(float(v.min()) for v in x), max(float(v.max()) for v in x), NBINS + 1
    )
    sdf_edges = np.linspace(
        min(float(v.min()) for v in log_sdf),
        max(float(v.max()) for v in log_sdf),
        NBINS + 1,
    )
    ids = []
    for s, xx, ss in zip((ref, fine), x, log_sdf, strict=True):
        masks = compute_physical_region_masks(s.coords, s.sdf)
        region = np.argmax(np.stack([masks[name] for name in PHYSICAL_REGIONS]), axis=0)
        ids.append(
            np.asarray(
                (region * NBINS + np.searchsorted(sdf_edges[1:-1], ss, side="right"))
                * NBINS
                + np.searchsorted(x_edges[1:-1], xx, side="right"),
                dtype=np.int64,
            )
        )
    return ids[0], ids[1], x_edges, sdf_edges


def _nearest_unique(ref: F64, fine: F64) -> tuple[I64, F64]:
    """Greedily accept the closest proposal per fine node, then retry unmatched nodes."""
    if not 0 < len(ref) <= len(fine):
        raise ValueError("Nearest matching requires 0 < reference size <= fine size")
    pending = np.arange(len(ref))
    available = np.ones(len(fine), dtype=np.bool_)
    matches = np.empty(len(ref), dtype=np.int64)
    distances = np.empty(len(ref), dtype=np.float64)
    while pending.size:
        pool = np.flatnonzero(available)
        dist, offsets = KDTree(fine[pool]).query(ref[pending])
        proposals = pool[offsets]
        order = np.argsort(dist, kind="stable")
        _, first = np.unique(proposals[order], return_index=True)
        accept = order[first]
        chosen = proposals[accept]
        matches[pending[accept]] = chosen
        distances[pending[accept]] = dist[accept]
        available[chosen] = False
        keep = np.ones(len(pending), dtype=np.bool_)
        keep[accept] = False
        pending = pending[keep]
    return matches, distances


def _volume_rel_l2(pred: F64, ref: F64, weights: F64 | None = None) -> dict[str, float]:
    if not len(pred):
        raise ValueError("Volume comparison has no shared valid fluid points")
    w = np.ones(len(pred), dtype=np.float64) if weights is None else weights
    return {"volume_rel_l2": weighted_rel_l2(pred, ref, w)} | {
        f"volume_rel_l2_{name}": weighted_rel_l2(pred[:, i], ref[:, i], w)
        for i, name in enumerate(VOLUME_CHANNEL_NAMES)
    }


def _pressure_dc(error: F64, weights: F64) -> dict[str, float]:
    mean = float(np.average(error, weights=weights))
    mean_sq = float(np.average(error**2, weights=weights))
    residual_mean_sq = float(np.average((error - mean) ** 2, weights=weights))
    return {
        "delta_p_bar": mean,
        "pressure_mse": mean_sq,
        "dc_mse": mean**2,
        "residual_mse": residual_mean_sq,
        "dc_squared_error_fraction": mean**2 / mean_sq if mean_sq else 0.0,
    }


def _density(sample: AirfoilSample) -> dict[str, float]:
    masks = compute_physical_region_masks(sample.coords, sample.sdf)
    return {
        f"{name}_node_fraction": float(mask.mean()) for name, mask in masks.items()
    } | {
        "n_nodes": float(len(sample.coords)),
        "on_surface_node_fraction": float(np.mean(sample.on_surface[:, 0] > 0.5)),
        "sdf_mean": float(np.mean(sample.sdf)),
        "sdf_median": float(np.median(sample.sdf)),
    }


def _probe3(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    ref: AirfoilSample,
    fine: AirfoilSample,
    pred_ref: F64,
    pred_fine: F64,
    ref_trace: Mapping[int, SliceTrace],
    fine_trace: Mapping[int, SliceTrace],
    seed: int,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    n_ref = len(ref.coords)
    n_fine = len(fine.coords)
    ref_bins, fine_bins, x_edges, sdf_edges = _spatial_bins(ref, fine)
    uniform_rng, density_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    nearest, distances = _nearest_unique(ref.coords, fine.coords)
    subsets = dict(
        zip(
            SUBSETS,
            (
                np.arange(n_fine, dtype=np.int64),
                np.sort(uniform_rng.choice(n_fine, n_ref, replace=False)),
                density_matched_indices(ref_bins, fine_bins, density_rng),
                np.sort(nearest),
            ),
            strict=True,
        )
    )
    # One interpolation of the valid 07 native triangulation serves all four supports.
    at_fine, valid = interpolate_volume_to_grid(
        ref.coords, ref.connectivity, pred_ref[:, :3], fine.coords
    )
    coords, features, _ = normalizer.normalize_sample(fine)
    surface = fine.on_surface[:, 0] > 0.5
    n_bins = len(PHYSICAL_REGIONS) * NBINS**2
    ref_counts = np.bincount(ref_bins, minlength=n_bins)
    fine_counts = np.bincount(fine_bins, minlength=n_bins)
    counts_by_variant = {}
    rows = {}
    for name, idx in subsets.items():
        if name == "09_full":
            pred, trace = pred_fine, fine_trace
        else:
            if len(idx) != n_ref or len(np.unique(idx)) != n_ref:
                raise AssertionError(f"{name}: expected {n_ref} distinct nodes")
            with trace_slices(model) as trace:
                pred = _predict_arrays(
                    model, normalizer, device, coords[idx], features[idx]
                )
        kept = valid[idx]
        selected = np.bincount(fine_bins[idx], minlength=n_bins)
        counts_by_variant[name] = selected.tolist()
        n_surface = int(surface[idx].sum())
        row = _volume_rel_l2(pred[kept, :3], at_fine[idx[kept]]) | {
            "n_nodes": float(len(idx)),
            "n_valid": float(kept.sum()),
            "valid_fraction": float(kept.mean()),
            "n_surface_nodes": float(n_surface),
            "surface_fraction": n_surface / len(idx),
            "surface_retention_fraction": n_surface / int(surface.sum()),
            "bin_count_l1_difference_to_07": float(np.abs(ref_counts - selected).sum()),
        }
        # Changing the measurement support can also change the score. Show the
        # full 09 model scored on the exact same nodes as each intervention.
        same_support = _volume_rel_l2(pred_fine[idx[kept], :3], at_fine[idx[kept]])
        row.update({f"09_full_same_support_{k}": v for k, v in same_support.items()})
        for layer in (0, model.config.num_layers - 1):
            row[f"slice_att_drift_layer_{layer}"] = _slice_drift(
                trace[layer].pooled, ref_trace[layer].pooled
            )
        if name == "09_nearest_to_07":
            row["matched_distance_median_chord"] = float(np.median(distances))
            row["matched_distance_mean_chord"] = float(distances.mean())
        if name == "09_density_matched":
            row["fallback_count"] = float(np.maximum(ref_counts - fine_counts, 0).sum())
            if row["bin_count_l1_difference_to_07"] != 2 * row["fallback_count"]:
                raise AssertionError(
                    "Density fallback did not preserve all feasible quotas"
                )
        rows[name] = row
    return rows, {
        "seed": seed,
        "n_07_surface_nodes": int((ref.on_surface[:, 0] > 0.5).sum()),
        "x_edges": x_edges.tolist(),
        "log10_sdf_plus_1e-5_edges": sdf_edges.tolist(),
        "07_bin_counts": ref_counts.tolist(),
        "09_bin_counts_by_variant": counts_by_variant,
    }


def _probe4(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    samples: Mapping[str, AirfoilSample],
    baseline_grids: Mapping[str, tuple[F64, BoolArray]],
    grid: F64,
) -> dict[str, dict[str, float]]:
    ref = samples["07"].coords
    low, high = ref.min(axis=0), ref.max(axis=0)
    result = {}
    for level in ("00", "09"):
        s = samples[level]
        coords, features, _ = normalizer.normalize_sample(s)
        outside = np.any((s.coords < low) | (s.coords > high), axis=1)
        result[level] = {
            "outside_train_07_norm_box_fraction": float(
                np.mean(np.any(np.abs(coords) > 1, axis=1))
            ),
            "outside_case_07_bbox_fraction": float(outside.mean()),
            "n_nodes_outside_case_07_bbox": float(outside.sum()),
        }
        if level != "00":
            continue
        keep = ~outside
        clipped = _predict_arrays(
            model, normalizer, device, coords[keep], features[keep]
        )
        # Keep only native triangles whose vertices survived, never retriangulate.
        remap = np.cumsum(keep, dtype=np.int64) - 1
        native = s.connectivity[np.all(keep[s.connectivity], axis=1)]
        clipped_on_grid, valid_clipped = interpolate_volume_to_grid(
            s.coords[keep], remap[native], clipped[:, :3], grid
        )
        coarse_grid, coarse_valid = baseline_grids["00"]
        ref_grid, ref_valid = baseline_grids["07"]
        shared_baseline = coarse_valid & ref_valid
        shared = shared_baseline & valid_clipped
        result["comparison"] = {
            "n_retained_nodes": float(keep.sum()),
            "n_retained_native_triangles": float(len(native)),
            "n_grid_points_shared_baseline": float(shared_baseline.sum()),
            "n_grid_points_shared_all": float(shared.sum()),
        }
        for name, pred_grid, mask in (
            ("baseline_original_support", coarse_grid, shared_baseline),
            ("baseline_matched_support", coarse_grid, shared),
            ("clipped_matched_support", clipped_on_grid, shared),
        ):
            result[name] = _volume_rel_l2(pred_grid[mask], ref_grid[mask])
    return result


def _probe5bc(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    ref: AirfoilSample,
    fine: AirfoilSample,
    pred: F64,
    gt: F64,
    metric_a: Mapping[str, Any],
    area: F64,
    seed: int,
) -> dict[str, Any]:
    _, features, _ = normalizer.normalize_sample(ref)
    sigma_noise = np.random.default_rng(seed).standard_normal(ref.coords.shape)
    sigma_noise -= sigma_noise.mean(axis=0)
    sigma_noise /= sigma_noise.std(axis=0)
    perturbations = {f"sigma_{sigma:g}": sigma * sigma_noise for sigma in SIGMAS}
    perturbations[f"dx_{SHIFT:g}"] = np.broadcast_to(
        np.array([SHIFT, 0]), ref.coords.shape
    )
    span = normalizer.coords_max - normalizer.coords_min
    idx = ref.aero_to_internal
    arc = surface_vertex_length_weights(
        len(idx), ref.aero_line_connectivity, ref.aero_line_length
    )
    sensitivity = {}
    for label, delta in perturbations.items():
        coords = (
            2
            * (ref.coords + delta - normalizer.coords_min)
            / np.where(span == 0, 1, span)
            - 1
        ).astype(np.float32)
        changed = _predict_arrays(model, normalizer, device, coords, features)
        sensitivity[label] = _volume_rel_l2(changed[:, :3], pred[:, :3], area) | {
            "surface_rel_l2": weighted_rel_l2(changed[idx, 2:5], pred[idx, 2:5], arc),
        }
    regions = compute_physical_region_masks(ref.coords, ref.sdf)
    distances, _ = KDTree(fine.coords).query(ref.coords)
    spacing_by_region = {}
    loss_by_region = {}
    for name, mask in regions.items():
        spacing_by_region[name] = {
            "nearest_distance_median_chord": float(np.median(distances[mask])),
            "nearest_distance_mean_chord": float(distances[mask].mean()),
        }
        unweighted = _volume_rel_l2(pred[mask, :3], gt[mask, :3])
        loss_by_region[name] = (
            {
                "node_fraction": float(mask.mean()),
                "area_fraction": float(area[mask].sum() / area.sum()),
            }
            | {
                f"metric_a_area_weighted_rel_l2_{ch}": float(
                    metric_a[f"region_{name}_weighted_rel_l2_{ch}"]
                )
                for ch in VOLUME_CHANNEL_NAMES
            }
            | {
                f"unweighted_rel_l2_{ch}": unweighted[f"volume_rel_l2_{ch}"]
                for ch in VOLUME_CHANNEL_NAMES
            }
        )
    return {
        "coordinate_sensitivity": sensitivity,
        "spacing_07_to_09": spacing_by_region,
        "loss_bias_07": loss_by_region,
    }


def _run_case(
    model: AirfoilTransolver,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    samples: Mapping[str, AirfoilSample],
    grid: F64,
    case_idx: int,
) -> dict[str, Any]:
    ref = samples["07"]
    plain = predict_physical_fields(model, ref, normalizer, FIDELITY, device, True)
    predicted, traces = {}, {}
    for level in ("07", "00", "09"):
        with trace_slices(model, entropy=True) as trace:
            predicted[level] = predict_physical_fields(
                model, samples[level], normalizer, FIDELITY, device, True
            )
        traces[level] = trace
    donor = traces["07"]
    with trace_slices(model, donor=donor):
        self_injected = predict_physical_fields(
            model, ref, normalizer, FIDELITY, device, True
        )
    sanity = {
        "trace_max_abs_physical_diff": float(np.max(np.abs(predicted["07"] - plain))),
        "self_injection_max_abs_physical_diff": float(
            np.max(np.abs(self_injected - plain))
        ),
    }
    if max(sanity.values()) >= 1e-5:
        raise AssertionError(
            f"07 self-injection sanity failed for {ref.sample_id}: {sanity}"
        )
    predicted["07"] = plain
    cf = {"07": plain}
    for level in ("00", "09"):
        with trace_slices(model, donor=donor):
            cf[level] = predict_physical_fields(
                model, samples[level], normalizer, FIDELITY, device, True
            )

    gts = {level: sample_physical_targets(s) for level, s in samples.items()}
    a_before = {
        level: evaluate_native_accuracy(samples[level], predicted[level])
        for level in LEVELS
    }
    a_after = {
        level: evaluate_native_accuracy(samples[level], cf[level])
        for level in ("00", "09")
    }

    def compare(fields: Mapping[str, F64]) -> dict[str, Any]:
        return {
            f"{a}_vs_{b}": compare_pair_on_common_domain(
                samples[a],
                fields[a],
                samples[b],
                fields[b],
                grid,
                n_surf_grid=SURFACE_GRID,
            )
            for a, b in PAIRS
        }

    b_before, b_after, c = compare(predicted), compare(cf), compare(gts)
    b_reduction = {
        pair: {k: 100 * (1 - b_after[pair][k] / before[k]) for k in B_KEYS}
        for pair, before in b_before.items()
    }
    baseline_grids = {
        level: interpolate_volume_to_grid(
            s.coords, s.connectivity, predicted[level][:, :3], grid
        )
        for level, s in samples.items()
    }
    layer_stats = {}
    for level, trace in traces.items():
        layers = {}
        for i, entry in trace.items():
            if entry.entropy is None:
                raise AssertionError("Baseline slice entropy was not captured")
            row = {"normalized_entropy": float(entry.entropy.item())}
            if level != "07":
                row["slice_att_relative_l2"] = _slice_drift(
                    entry.pooled, donor[i].pooled
                )
                row["att_relative_l2"] = _slice_drift(entry.attended, donor[i].attended)
            layers[str(i)] = row
        layer_stats[level] = layers

    p3, p3_support = _probe3(
        model,
        normalizer,
        device,
        ref,
        samples["09"],
        plain,
        predicted["09"],
        donor,
        traces["09"],
        202606 + case_idx,
    )
    p4 = _probe4(model, normalizer, device, samples, baseline_grids, grid)
    areas = {
        level: nodal_area_weights(s.coords, s.connectivity)
        for level, s in samples.items()
    }
    dc_a = {
        level: _pressure_dc(predicted[level][:, 2] - gts[level][:, 2], areas[level])
        for level in LEVELS
    }
    dc_b = {}
    for a, b in PAIRS:
        # Sign follows Metric B (first level minus second level). The fraction is sign-invariant.
        va, ma = baseline_grids[a]
        vb, mb = baseline_grids[b]
        valid = ma & mb
        dc_b[f"{a}_vs_{b}"] = _pressure_dc(
            va[valid, 2] - vb[valid, 2], np.ones(int(valid.sum()), dtype=np.float64)
        )
    p5bc = _probe5bc(
        model,
        normalizer,
        device,
        ref,
        samples["09"],
        plain,
        gts["07"],
        a_before["07"],
        areas["07"],
        202706 + case_idx,
    )
    return {
        "sample_id": ref.sample_id,
        "probe1": {
            "sanity": sanity,
            "metric_a_before": a_before,
            "metric_a_after": a_after,
            "metric_b_before": b_before,
            "metric_b_after": b_after,
            "metric_b_paired_percent_reduction": b_reduction,
            "metric_c": c,
        },
        "probe2": {
            "node_density": {level: _density(s) for level, s in samples.items()},
            "layers": layer_stats,
        },
        "probe3": p3,
        "probe3_bin_audit": p3_support,
        "probe4": p4,
        "probe5": {"pressure_dc_metric_a": dc_a, "pressure_dc_metric_b": dc_b, **p5bc},
    }


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize each numeric leaf across cases, not across mesh nodes."""
    aggregates: dict[str, Any] = aggregate_case_metrics(rows)
    for k, v in rows[0].items():
        if isinstance(v, dict):
            aggregates[k] = _aggregate([row[k] for row in rows])
    for stats in aggregates.values():
        if "n" in stats and stats["n"] != NVAL:
            raise AssertionError("Incomplete case statistics")
    return aggregates


def _figure1(summary: dict[str, Any]) -> None:
    p1 = summary["probe1"]
    titles = (
        "Volume",
        "Pressure",
        "$u_x$",
        "Surface",
        "$|\\Delta C_d|$",
        "$|\\Delta C_l|$",
    )
    fig, axes = plt.subplots(2, 6, figsize=(15, 6), layout="constrained")
    for row, metric, labels, keys in (
        (0, "a", ("00", "09"), A_KEYS),
        (1, "b", ("00_vs_07", "07_vs_09", "00_vs_09"), B_KEYS),
    ):
        for ax, title, key in zip(axes[row], titles, keys, strict=True):
            x = np.arange(len(labels))
            for side, phase, color in (
                (-1, "before", "#526a83"),
                (1, "after", "#dd7c3a"),
            ):
                data = [p1[f"metric_{metric}_{phase}"][label][key] for label in labels]
                ax.bar(
                    x + side * 0.18,
                    [d["median"] for d in data],
                    0.34,
                    color=color,
                    label=phase.title(),
                )
                ax.scatter(
                    x + side * 0.18,
                    [d["mean"] for d in data],
                    marker="_",
                    color="black",
                    zorder=3,
                    label="Mean" if side == -1 else None,
                )
            ax.set_title(title)
            ax.set_xticks(x, [s.replace("_vs_", "/") for s in labels])
            ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Metric A (vs native CFD)")
    axes[1, 0].set_ylabel("Metric B (cross-mesh)")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.suptitle("Frozen-07 slice injection | validation, n=16 (bars: medians)")
    fig.savefig(OUT / "probe1_frozen_slice_counterfactual.png", dpi=180)
    plt.close(fig)


def _figure23(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    p2, p3 = summary["probe2"]["layers"], summary["probe3"]
    layers = list(range(12))
    for level, color in (("00", "#cc6b36"), ("09", "#277d9a")):
        for key, line, label in (
            ("slice_att_relative_l2", "-", "pooled"),
            ("att_relative_l2", "--", "post-SDPA"),
        ):
            axes[0].plot(
                layers,
                [p2[level][str(i)][key]["median"] for i in layers],
                line,
                color=color,
                marker=".",
                label=f"{level} vs 07: {label}",
            )
    for level, color in (("00", "#cc6b36"), ("07", "#404854"), ("09", "#277d9a")):
        axes[1].plot(
            layers,
            [p2[level][str(i)]["normalized_entropy"]["median"] for i in layers],
            color=color,
            marker=".",
            label=level,
        )
    axes[0].set(
        title="Layerwise slice-token drift",
        xlabel="Layer",
        ylabel="Relative L2",
        xticks=layers,
    )
    axes[1].set(
        title="Normalized slice entropy",
        xlabel="Layer",
        ylabel="Entropy / log(G)",
        xticks=layers,
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)
    x = np.arange(len(SUBSETS))
    for i, (key, label, color) in enumerate(
        (
            ("volume_rel_l2", "Volume", "#526a83"),
            ("slice_att_drift_layer_0", "Layer 0", "#61a89a"),
            ("slice_att_drift_layer_11", "Layer 11", "#c28443"),
        )
    ):
        axes[2].bar(
            x + (i - 1) * 0.24,
            [p3[k][key]["median"] for k in SUBSETS],
            width=0.23,
            label=label,
            color=color,
        )
    axes[2].set(
        title="09 sampling vs 07",
        ylabel="Relative L2",
        xticks=x,
        xticklabels=["Full", "Uniform", "Density\nmatched", "Nearest\nto 07"],
    )
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Slice drift and spatial sampling | validation case medians, n=16")
    fig.savefig(OUT / "probe2_3_slice_drift_and_density.png", dpi=180)
    plt.close(fig)


def _figure5(summary: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    p5 = summary["probe5"]
    a, b = p5["pressure_dc_metric_a"], p5["pressure_dc_metric_b"]
    for offset, group, label, color in (
        (0, a, "Native CFD (A)", "#526a83"),
        (3.4, b, "Cross-mesh (B)", "#dd7c3a"),
    ):
        x = np.arange(len(group)) + offset
        values = [r["dc_squared_error_fraction"] for r in group.values()]
        axes[0].bar(x, [r["median"] * 100 for r in values], color=color, label=label)
        axes[0].scatter(
            x, [r["mean"] * 100 for r in values], marker="_", color="black", zorder=3
        )
    axes[0].set_xticks(
        [0, 1, 2, 3.4, 4.4, 5.4], [*a, *(k.replace("_vs_", "/") for k in b)]
    )
    axes[0].set(
        title="Pressure error explained by a constant",
        ylabel="Squared-error fraction (%)",
        ylim=(0, 105),
    )
    axes[0].legend(frameon=False, fontsize=8)
    coords = p5["coordinate_sensitivity"]
    for key, label in (
        ("volume_rel_l2_ux", "$u_x$"),
        ("volume_rel_l2_uy", "$u_y$"),
        ("volume_rel_l2_p", "$p$"),
        ("surface_rel_l2", "Surface"),
    ):
        (line,) = axes[1].plot(
            SIGMAS,
            [coords[f"sigma_{s:g}"][key]["median"] for s in SIGMAS],
            "o-",
            label=label,
        )
        axes[1].scatter(
            [SHIFT],
            [coords[f"dx_{SHIFT:g}"][key]["median"]],
            color=line.get_color(),
            marker="x",
            zorder=3,
        )
    axes[1].set(
        xscale="log",
        yscale="log",
        xlabel="Physical displacement (chord)",
        ylabel="Relative L2 vs unperturbed 07",
        title="Coordinates only (x marks the uniform shift)",
    )
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Pressure offset and coordinate sensitivity | validation, n=16")
    fig.savefig(OUT / "probe5_pressure_dc_and_coord_sensitivity.png", dpi=180)
    plt.close(fig)


def main() -> int:
    started = perf_counter()
    timestamp = datetime.now(UTC).isoformat()
    manifest_path = ROOT / "configs" / "stage3_split_manifest.json"
    protocol_path = ROOT / "configs" / "stage3_eval_protocol.json"
    manifest, manifest_sha = _read_json_with_sha256(manifest_path)
    protocol, protocol_sha = _read_json_with_sha256(protocol_path)
    stage5, stage5_sha = _read_json_with_sha256(STAGE5)
    ids = [str(row["sample_id"]) for row in manifest["partitions"]["val"]]
    if (
        len(ids) != NVAL
        or len(set(ids)) != NVAL
        or stage5["partition"] != "val"
        or ids != stage5["sample_ids"]
    ):
        raise ValueError(
            "Expected exactly the pinned 16 Stage 5 validation cases in manifest order"
        )
    if (
        stage5["provenance"]["stage3_split_manifest_sha256"] != manifest_sha
        or stage5["provenance"]["stage3_eval_protocol_sha256"] != protocol_sha
    ):
        raise ValueError("Manifest or protocol no longer matches Stage 5 provenance")
    common = protocol["common_domain"]
    vol = common["volume_grid"]
    if (vol["nx"], vol["ny"], common["surface_arc_grid"]["n_grid"]) != (
        240,
        120,
        SURFACE_GRID,
    ):
        raise ValueError("Unexpected common-domain grids")
    if (
        protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
        or protocol["normalization"]["fit_level"] != "07"
        or protocol["normalization"]["fit_partition"] != "train"
    ):
        raise ValueError("Expected fixed fidelity and train-07 normalization")
    grid, cell_area = make_common_volume_grid(
        (*vol["x_bounds"],), (*vol["y_bounds"],), nx=240, ny=120
    )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage 6 requires CUDA with BF16 support")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.80, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2)
    checkpoint_path = RUN / "best_checkpoint.pt"
    normalizer_path = RUN / "normalizer.json"
    normalizer = AirfoilNormalizer.load_json(normalizer_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = TransolverConfig(**checkpoint["model_config"])
    if config.num_layers != 12 or config.coord_scale != 1000:
        raise ValueError(
            "Checkpoint does not match the prespecified attention/coordinate settings"
        )
    model = AirfoilTransolver(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.requires_grad_(False).eval().to(device)
    # Only index the 48 val files; all HDF5 access is through this whitelist.
    allowed = {
        f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"
        for sid in ids
        for level in LEVELS
    }
    file_index = {
        f["relative_path"]: f
        for f in manifest["files"]
        if f["relative_path"] in allowed
    }
    if set(file_index) != allowed:
        raise ValueError("Manifest missing one or more required val files")
    rows = []
    print(
        f"Stage 6: val only (n={len(ids)}), {device}, bf16, fidelity_raw={FIDELITY}",
        flush=True,
    )
    for case_idx, sid in enumerate(ids):
        case_start = perf_counter()
        samples = {
            level: _load_verified_sample(ROOT, file_index, sid, level, True)
            for level in LEVELS
        }
        result = _run_case(model, normalizer, device, samples, grid, case_idx)
        rows.append(result)
        print(
            f"[{case_idx + 1:02d}/{len(ids)}] {sid}: {perf_counter() - case_start:.2f}s; 07 self-injection max abs diff={result['probe1']['sanity']['self_injection_max_abs_physical_diff']:.3g}",
            flush=True,
        )
    summary = _aggregate(
        [
            {
                k: v
                for k, v in row.items()
                if k.startswith("probe") and k != "probe3_bin_audit"
            }
            for row in rows
        ]
    )
    p1 = summary["probe1"]
    p1["metric_b_percent_reduction_of_aggregate"] = {
        pair: {
            k: {
                stat: 100 * (1 - p1["metric_b_after"][pair][k][stat] / before[k][stat])
                for stat in ("mean", "median")
            }
            for k in B_KEYS
        }
        for pair, before in p1["metric_b_before"].items()
    }
    stage5_delta = {}
    for metric, key, stats in (
        ("a", "metric_a_native_accuracy", A_KEYS),
        ("b", "metric_b_cross_mesh_pred_consistency", B_KEYS),
    ):
        stage5_delta[metric] = {
            level: {
                k: {
                    stat: values[k][stat] - stage5[key][level][k][stat]
                    for stat in ("median", "mean")
                }
                for k in stats
            }
            for level, values in p1[f"metric_{metric}_before"].items()
        }
    OUT.mkdir(parents=True, exist_ok=True)
    _figure1(summary)
    _figure23(summary)
    _figure5(summary)
    report = {
        "stage": "stage6_zero_training_diagnostic_probes",
        "partition": "val",
        "n_cases": len(ids),
        "sample_ids": ids,
        "timestamp_utc": timestamp,
        "provenance": {
            "command": "uv run python "
            + str(Path(__file__).resolve().relative_to(ROOT.parents[1])),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": file_sha256_and_size(checkpoint_path)[0],
            "normalizer_path": str(normalizer_path),
            "normalizer_sha256": file_sha256_and_size(normalizer_path)[0],
            "checkpoint_step": checkpoint["step"],
            "model_config": asdict(config),
            "stage3_split_manifest_sha256": manifest_sha,
            "stage3_eval_protocol_sha256": protocol_sha,
            "stage5_val_summary_sha256": stage5_sha,
            "git": git_provenance(ROOT),
            "script_sha256": file_sha256_and_size(Path(__file__))[0],
            "verified_validation_hdf5_files": len(file_index),
            "fixed_fidelity_raw": FIDELITY,
            "data": protocol["provenance"],
            "normalizer_fit": "train partition, level 07 (not refit)",
        },
        "runtime": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "precision": "bf16 autocast",
            "eval_mode": True,
            "no_grad": True,
            "cuda_cap_fraction": 0.80,
            "torch": torch.__version__,
            "python": sys.version,
            "eval_seconds": perf_counter() - started,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
        },
        "methods": {
            "metric_a_b_c": "Stage 5 definitions; B and C relative L2 use second level as denominator; A uses native CFD",
            "volume_grid": {**vol, "cell_area": cell_area},
            "surface_arc_grid_points": SURFACE_GRID,
            "probe1": "All 12 post-SDPA tokens from 07 replace target tokens; slice weights and all other paths remain target-dependent. Reductions are 100*(1-after/before); both paired case-wise reductions and reductions of case aggregates are reported.",
            "probe2": "Entropy is averaged per head and valid node on each mesh; case aggregates weight cases equally. Surface overlaps the physical-region partition.",
            "probe3": "Seed 202606+zero-based manifest case index; separate spawned uniform and density RNGs. Surface nodes are counted, not forced. Equal-width common bins (flat ID=(region*12+log_sdf_bin)*12+x_bin). Nearest matching uses unique greedy proposals. Uniform weights on valid native-07-interpolated 09 nodes; full 09 is also scored on each intervention's support.",
            "probe3_region_order": list(PHYSICAL_REGIONS),
            "probe4": "Only fully retained native 00 triangles are used after clipping. Compare baseline also on exactly the clipped valid common-grid support.",
            "probe5a": "Area-weighted native errors (A) or constant-area shared grid (B, first minus second); DC fraction=delta_p_bar^2/weighted MSE.",
            "probe5b": "Fixed features, original native area/surface arc weights; one reused Gaussian noise direction per case (per-axis exactly centered and standardized), seed 202706+zero-based manifest case index. Nearest unconstrained spacing queries from 07 into full 09, grouped by 07 region.",
            "probe5c": "Region-specific physical-unit errors; unweighted per-channel numbers are a local sampling diagnostic, not a recomputation of the normalized training objective.",
        },
        "stage5_val_baseline_aggregate_delta": stage5_delta,
        "summary": summary,
        "per_case": rows,
    }
    _write_json_atomic(report, OUT / "stage6_probe_report.json")
    print(f"Saved {OUT} ({report['runtime']['eval_seconds']:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
