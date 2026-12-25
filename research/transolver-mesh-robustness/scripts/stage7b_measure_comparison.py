"""CPU-only measure comparison & Layer-0 slice-drift test on validation split (n=16).

Compares 21 candidate slice-pooling measures (each normalized per mesh so sum(mu_i) = 1)
on the 16 pinned validation cases across mesh levels (00, 07, 09), with zero test-split
exposure and zero CUDA usage:

1. Baseline (unweighted): ``mu_i = 1 / N``
2. H1 (raw physical area): ``mu_i = a_i / sum(a)``
3. Approach B (power-law area): ``a_i^0.25`` and ``a_i^0.5``
4. Approach C (region-balanced 1/3): equal 1/3 mass in near_wall / wake / far_field,
   uniform within each region
5. Approach A (change of measure): ``a_i * (sdf_i + delta)^(-beta)`` over
   ``beta in [0.75, 1.0, 1.25, 1.5]`` x ``delta in [1e-4, 1e-3, 5e-3, 1e-2]``

Also evaluates zero-training Layer-0 post-SDPA slice drift and per-slice Kish effective
node count ``N_eff_g`` on the frozen ``baseline_lvl07_seed43`` checkpoint in float32 CPU.

Output:
    ``artifacts/stage7_h1/h1_quadrature_lvl07_seed43/diag_val/measure_comparison_val.json``
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from numpy.typing import NDArray
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data.hdf5_io import load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from eval.metrics import PHYSICAL_REGIONS, compute_physical_region_masks
from models.transolver import (
    AirfoilTransolver,
    DiTransolverBlock,
    TransolverAttention,
    TransolverConfig,
)
from physics.quadrature import nodal_area_weights
from train.trainer import git_provenance

BASELINE_DIR = ROOT / "artifacts" / "stage4_baseline" / "baseline_lvl07_seed43"
CHECKPOINT_PATH = BASELINE_DIR / "best_checkpoint.pt"
NORMALIZER_PATH = BASELINE_DIR / "normalizer.json"
MANIFEST_PATH = ROOT / "configs" / "stage3_split_manifest.json"
PROTOCOL_PATH = ROOT / "configs" / "stage3_eval_protocol.json"
DATA_DIR = ROOT / "datasets" / "multi-fidelity-airfoil"
OUTPUT_PATH = (
    ROOT
    / "artifacts"
    / "stage7_h1"
    / "h1_quadrature_lvl07_seed43"
    / "diag_val"
    / "measure_comparison_val.json"
)

LEVELS: tuple[str, ...] = ("00", "07", "09")
FIDELITY_RAW = 0.7
QUADRATURE_EPS = 1e-15
NATIVE_BASELINE_EPS = 1e-5
N_VAL_CASES = 16

NOMINAL_X_MIN = -2.0
NOMINAL_X_MAX = 4.0
NOMINAL_Y_MIN = -1.5
NOMINAL_Y_MAX = 1.5

APPROACH_B_GAMMAS: tuple[float, ...] = (0.25, 0.5)
APPROACH_A_BETAS: tuple[float, ...] = (0.75, 1.0, 1.25, 1.5)
APPROACH_A_DELTAS: tuple[float, ...] = (1e-4, 1e-3, 5e-3, 1e-2)

F64 = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class CandidateMeasure:
    """Descriptor for a normalized per-mesh slice-pooling measure."""

    candidate_id: str
    family: str
    label: str
    params: dict[str, Any]


def build_candidate_catalog() -> list[CandidateMeasure]:
    """Return the exact ordered list of 21 candidate measures."""
    catalog: list[CandidateMeasure] = [
        CandidateMeasure(
            candidate_id="baseline_uniform",
            family="baseline",
            label="Baseline (1/N)",
            params={"formula": "1 / N"},
        ),
        CandidateMeasure(
            candidate_id="h1_raw_area",
            family="h1",
            label="H1 (raw area a_i)",
            params={"formula": "a_i / sum(a)", "gamma": 1.0},
        ),
    ]
    for gamma in APPROACH_B_GAMMAS:
        catalog.append(
            CandidateMeasure(
                candidate_id=f"approach_b_gamma_{gamma:.2f}",
                family="approach_b",
                label=f"Approach B (a^{gamma:g})",
                params={"formula": "a_i^gamma / sum(a^gamma)", "gamma": float(gamma)},
            )
        )
    catalog.append(
        CandidateMeasure(
            candidate_id="approach_c_region_balanced",
            family="approach_c",
            label="Approach C (region 1/3 uniform)",
            params={
                "formula": "(1/3) / N_r for i in region r",
                "regions": list(PHYSICAL_REGIONS),
            },
        )
    )
    for beta in APPROACH_A_BETAS:
        for delta in APPROACH_A_DELTAS:
            delta_tag = f"{delta:.0e}".replace("-0", "-")
            if delta == 5e-3:
                delta_tag = "5e-3"
            catalog.append(
                CandidateMeasure(
                    candidate_id=f"approach_a_beta_{beta:.2f}_delta_{delta_tag}",
                    family="approach_a",
                    label=f"Approach A (beta={beta:g}, delta={delta:g})",
                    params={
                        "formula": "a_i * (sdf_i + delta)^(-beta)",
                        "beta": float(beta),
                        "delta": float(delta),
                    },
                )
            )
    return catalog


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _summarize(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Expected non-empty 1D sequence, got shape {arr.shape}.")
    return {
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def _normalize_positive_measure(raw: F64, candidate_id: str) -> F64:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{candidate_id}: expected non-empty 1D measure.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(
            f"{candidate_id}: measure contains non-finite or non-positive entries."
        )
    total = float(np.sum(arr))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"{candidate_id}: invalid measure sum {total}.")
    mu = arr / total
    if abs(float(np.sum(mu)) - 1.0) > 1e-11:
        raise AssertionError(f"{candidate_id}: normalized measure does not sum to 1.")
    return mu


def compute_candidate_measures(
    catalog: Sequence[CandidateMeasure],
    areas: F64,
    sdf: F64,
    region_masks: Mapping[str, BoolArray],
) -> dict[str, F64]:
    """Evaluate all 21 normalized measures on a single mesh."""
    n_nodes = int(areas.shape[0])
    if np.any(areas <= 0.0) or not np.all(np.isfinite(areas)):
        raise ValueError("Nodal areas must be finite and strictly positive.")
    if not np.all(np.isfinite(sdf)):
        raise ValueError("SDF values must be finite.")
    min_sdf = float(np.min(sdf))
    if min_sdf < -1e-9:
        raise ValueError(f"Unexpected negative SDF value: {min_sdf}.")
    sdf_nonneg = np.maximum(sdf, 0.0)

    # Precompute uniform and region-balanced raw vectors.
    uniform_raw = np.ones(n_nodes, dtype=np.float64)
    region_raw = np.zeros(n_nodes, dtype=np.float64)
    target_mass = 1.0 / float(len(PHYSICAL_REGIONS))
    for region in PHYSICAL_REGIONS:
        mask = region_masks[region]
        count = int(np.count_nonzero(mask))
        if count == 0:
            raise ValueError(f"Region {region!r} has zero nodes.")
        region_raw[mask] = target_mass / float(count)

    measures: dict[str, F64] = {}
    for cand in catalog:
        if cand.family == "baseline":
            raw = uniform_raw
        elif cand.family == "h1":
            raw = areas
        elif cand.family == "approach_b":
            gamma = float(cand.params["gamma"])
            raw = np.power(areas, gamma)
        elif cand.family == "approach_c":
            raw = region_raw
        elif cand.family == "approach_a":
            beta = float(cand.params["beta"])
            delta = float(cand.params["delta"])
            raw = areas * np.power(sdf_nonneg + delta, -beta)
        else:
            raise ValueError(f"Unknown measure family: {cand.family!r}.")
        measures[cand.candidate_id] = _normalize_positive_measure(
            raw, cand.candidate_id
        )
    return measures


def compute_weight_stats(
    mu: F64,
    region_masks: Mapping[str, BoolArray],
    on_surface: BoolArray,
    outer_fringe_nominal: BoolArray,
) -> dict[str, float]:
    """Compute weight distribution & regional share statistics for a normalized measure."""
    n_nodes = int(mu.shape[0])
    kish_neff = float(1.0 / np.sum(mu * mu))
    mu_min = float(np.min(mu))
    mu_max = float(np.max(mu))
    share_nw = float(np.sum(mu[region_masks["near_wall"]]))
    share_wk = float(np.sum(mu[region_masks["wake"]]))
    share_ff = float(np.sum(mu[region_masks["far_field"]]))
    if abs((share_nw + share_wk + share_ff) - 1.0) > 1e-10:
        raise AssertionError(
            f"Regional shares do not sum to 1: {share_nw + share_wk + share_ff}."
        )
    return {
        "n_nodes": float(n_nodes),
        "kish_neff": kish_neff,
        "kish_neff_over_n": kish_neff / float(n_nodes),
        "min_weight": mu_min,
        "max_weight": mu_max,
        "dynamic_range": mu_max / mu_min,
        "share_near_wall": share_nw,
        "share_wake": share_wk,
        "share_far_field": share_ff,
        "share_on_surface": float(np.sum(mu[on_surface])),
        "share_outer_fringe_nominal": float(np.sum(mu[outer_fringe_nominal])),
    }


def _load_frozen_baseline_cpu(
    checkpoint_path: Path,
) -> tuple[AirfoilTransolver, DiTransolverBlock, Tensor, Tensor]:
    """Load frozen baseline_lvl07_seed43 on CPU (float32) and precompute Layer-0 DiT."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = TransolverConfig(**checkpoint["model_config"])
    if config.use_area_quadrature:
        raise ValueError("Expected baseline checkpoint with use_area_quadrature=False.")
    if not config.use_fidelity_cond:
        raise ValueError("Expected fidelity-conditioned baseline checkpoint.")

    model = AirfoilTransolver(config)
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model = model.to(device=torch.device("cpu"), dtype=torch.float32)
    model.requires_grad_(False).eval()

    block0 = model.blocks[0]
    if not isinstance(block0, DiTransolverBlock):
        raise TypeError(
            f"Expected DiTransolverBlock at blocks[0], got {type(block0)!r}."
        )
    if model.cond_encoder is None:
        raise RuntimeError("Baseline model cond_encoder is unexpectedly None.")

    with torch.no_grad():
        cond = torch.tensor([[FIDELITY_RAW]], dtype=torch.float32, device="cpu")
        if config.fidelity_scale != 1.0:
            cond = cond * config.fidelity_scale
        cond_encoding = model.cond_encoder(cond)
        scale1, shift1, _gate1, _scale2, _shift2, _gate2 = block0.dit(cond_encoding)

    return model, block0, scale1, shift1


@torch.no_grad()
def _extract_layer0_projections(
    model: AirfoilTransolver,
    block0: DiTransolverBlock,
    scale1: Tensor,
    shift1: Tensor,
    coords: NDArray[np.float32],
    features: NDArray[np.float32],
) -> tuple[Tensor, Tensor]:
    """Run input embedding + Layer-0 norm1/DiT/x_proj/fx_proj/slice_proj on CPU fp32.

    Returns:
        ``(fx_mid, slice_weights)`` with shapes ``(H, N, C)`` and ``(H, N, G)``.
    """
    cfg = model.config
    attn0: TransolverAttention = block0.attn

    coords_t = torch.from_numpy(coords).unsqueeze(0)
    features_t = torch.from_numpy(features).unsqueeze(0)
    if coords_t.device.type != "cpu" or coords_t.dtype != torch.float32:
        raise RuntimeError("Layer-0 extraction must run on CPU float32.")

    coords_scaled = coords_t * cfg.coord_scale if cfg.coord_scale != 1.0 else coords_t
    coord_enc = model.coord_encoder(model.coord_embed(coords_scaled))
    feat_enc = model.feature_encoder(features_t)
    x0 = model.coord_feature_fuser(torch.cat([coord_enc, feat_enc], dim=-1))

    x_mod = block0.dit.modulate_scale_shift(block0.norm1(x0), scale1, shift1)
    x_mid = rearrange(attn0.x_proj(x_mod), "b n (h c) -> b h n c", c=attn0.head_dim)
    fx_mid = rearrange(attn0.fx_proj(x_mod), "b n (h c) -> b h n c", c=attn0.head_dim)
    slice_weights = F.softmax(attn0.slice_proj(x_mid) / attn0.temperature, dim=-1)
    return fx_mid[0], slice_weights[0]


@torch.no_grad()
def _run_layer0_qkv_sdpa(
    attn0: TransolverAttention,
    slice_att: Tensor,
) -> Tensor:
    """Run Layer-0 qkv + SDPA on ``slice_att`` of shape ``(B_or_K, H, G, C)``."""
    qkv = rearrange(attn0.qkv(slice_att), "b h g (thr c) -> thr b h g c", thr=3)
    return F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], dropout_p=0.0)


@torch.no_grad()
def _evaluate_layer0_all_candidates(
    attn0: TransolverAttention,
    fx_mid: Tensor,
    slice_weights: Tensor,
    candidate_ids: Sequence[str],
    measures: Mapping[str, F64],
    *,
    compute_slice_neff: bool,
    verify_against_direct: bool = False,
) -> tuple[dict[str, Tensor], dict[str, float] | None, Tensor]:
    """Compute post-SDPA ``att_0`` (and optional median ``N_eff_g``) for all candidates.

    Uses chunked BLAS SGEMM ``(H, G, N) @ (H, N, chunk * C)`` so no per-candidate
    ``(H, N, G)`` copies are ever allocated.
    """
    n_heads, n_nodes, head_dim = fx_mid.shape
    n_slices = slice_weights.shape[2]
    n_cands = len(candidate_ids)

    mu_f64_mat = np.stack([measures[cid] for cid in candidate_ids], axis=0)
    mu_mat = torch.from_numpy(mu_f64_mat.astype(np.float32))  # (K, N)

    # Compute denominators (H, K, G) -> (K, H, G) in one batched matmul.
    denoms_hkg = torch.matmul(mu_mat.unsqueeze(0), slice_weights)
    denoms = denoms_hkg.permute(1, 0, 2).clamp_min(QUADRATURE_EPS)  # (K, H, G)

    # Compute numerators (K, H, G, C) in chunks to bound peak CPU RAM.
    sw_t = slice_weights.transpose(1, 2)  # (H, G, N)
    chunk_size = 7
    slice_att_chunks: list[Tensor] = []
    for start in range(0, n_cands, chunk_size):
        stop = min(start + chunk_size, n_cands)
        k_blk = stop - start
        mu_blk = mu_mat[start:stop]  # (k_blk, N)
        # (H, N, k_blk, C) -> (H, N, k_blk * C)
        fx_blk = (
            fx_mid[:, :, None, :] * mu_blk[None, :, :, None].transpose(1, 2)
        ).reshape(n_heads, n_nodes, k_blk * head_dim)
        num_blk = torch.matmul(sw_t, fx_blk).reshape(n_heads, n_slices, k_blk, head_dim)
        # Permute to (k_blk, H, G, C) and divide by clamped denominator.
        num_khgc = num_blk.permute(2, 0, 1, 3)
        slice_att_chunks.append(num_khgc / denoms[start:stop].unsqueeze(-1))

    slice_att_all = torch.cat(slice_att_chunks, dim=0)  # (K, H, G, C)
    att0_all = _run_layer0_qkv_sdpa(attn0, slice_att_all)  # (K, H, G, C)

    # Native baseline (+1e-5 denominator) for verification against Stage 7A.
    native_denom = (slice_weights.sum(dim=1) + NATIVE_BASELINE_EPS).unsqueeze(-1)
    native_num = torch.matmul(sw_t, fx_mid)  # (H, G, C)
    native_slice_att = (native_num / native_denom).unsqueeze(0)
    native_att0 = _run_layer0_qkv_sdpa(attn0, native_slice_att)[0].reshape(-1)

    slice_neff_median: dict[str, float] | None = None
    if compute_slice_neff:
        # Scale each measure by 1 / max(mu) before squaring to prevent fp32 underflow;
        # Kish N_eff = (sum w)^2 / sum(w^2) is strictly scale-invariant.
        mu_scaled_f64 = mu_f64_mat / np.max(mu_f64_mat, axis=1, keepdims=True)
        mu_scaled = torch.from_numpy(mu_scaled_f64.astype(np.float32))
        denom_scaled = torch.matmul(mu_scaled.unsqueeze(0), slice_weights)  # (H, K, G)
        sw_sq = slice_weights.square()  # (H, N, G)
        sum_sq_scaled = torch.matmul(
            mu_scaled.square().unsqueeze(0), sw_sq
        )  # (H, K, G)
        neff_hkg = denom_scaled.square() / sum_sq_scaled.clamp_min(1e-38)
        slice_neff_median = {}
        for idx, cid in enumerate(candidate_ids):
            vals = neff_hkg[:, idx, :].reshape(-1)
            slice_neff_median[cid] = float(torch.quantile(vals, 0.5).item())

    if verify_against_direct:
        # Verify batched SGEMM & scale-invariant Kish match direct formula on 3 candidates.
        for check_idx in (0, 1, n_cands - 1):
            cid = candidate_ids[check_idx]
            mu_1d = torch.from_numpy(measures[cid].astype(np.float32))
            w_direct = slice_weights * mu_1d[None, :, None]
            denom_direct = w_direct.sum(dim=1).clamp_min(QUADRATURE_EPS).unsqueeze(-1)
            num_direct = torch.einsum("hnc,hng->hgc", fx_mid, w_direct)
            sa_direct = num_direct / denom_direct
            rel_err = float(
                (
                    torch.linalg.vector_norm(sa_direct - slice_att_all[check_idx])
                    / torch.linalg.vector_norm(sa_direct).clamp_min(1e-12)
                ).item()
            )
            if rel_err > 1e-4:
                raise AssertionError(
                    f"Direct vs batched slice_att mismatch for {cid}: rel_err={rel_err}"
                )
            if compute_slice_neff and slice_neff_median is not None:
                w_f64 = (
                    slice_weights.double()
                    * torch.from_numpy(measures[cid])[None, :, None]
                )
                neff_f64 = w_f64.sum(dim=1).square() / w_f64.square().sum(
                    dim=1
                ).clamp_min(1e-300)
                med_f64 = float(torch.quantile(neff_f64.reshape(-1), 0.5).item())
                rel_neff = abs(med_f64 - slice_neff_median[cid]) / max(med_f64, 1e-12)
                if rel_neff > 1e-3:
                    raise AssertionError(
                        f"Direct f64 vs fast Kish N_eff_g mismatch for {cid}: "
                        f"f64={med_f64}, fast={slice_neff_median[cid]}"
                    )

    att0_map = {
        cid: att0_all[idx].reshape(-1).clone() for idx, cid in enumerate(candidate_ids)
    }
    return att0_map, slice_neff_median, native_att0


def _aggregate_candidate(
    cand: CandidateMeasure,
    per_case_weights: Mapping[str, Sequence[Mapping[str, float]]],
    per_case_drift: Sequence[Mapping[str, float]],
    per_case_slice_neff_07: Sequence[float],
) -> dict[str, Any]:
    """Aggregate weight stats, regional drift, Layer-0 drift, and slice Kish across 16 cases."""
    weight_keys = (
        "kish_neff",
        "kish_neff_over_n",
        "min_weight",
        "max_weight",
        "dynamic_range",
        "share_near_wall",
        "share_wake",
        "share_far_field",
        "share_on_surface",
        "share_outer_fringe_nominal",
    )
    weight_by_level: dict[str, dict[str, dict[str, float]]] = {}
    for lvl in LEVELS:
        rows = per_case_weights[lvl]
        weight_by_level[lvl] = {
            key: _summarize([row[key] for row in rows]) for key in weight_keys
        }

    n_cases = len(per_case_weights[LEVELS[0]])
    regional_drift: dict[str, Any] = {}
    for lvl_a, lvl_b in (("00", "09"), ("00", "07"), ("07", "09")):
        rows_a = per_case_weights[lvl_a]
        rows_b = per_case_weights[lvl_b]
        per_case_max: list[float] = []
        per_region_abs: dict[str, list[float]] = {r: [] for r in PHYSICAL_REGIONS}
        for idx in range(n_cases):
            diffs = []
            for r in PHYSICAL_REGIONS:
                d = abs(rows_a[idx][f"share_{r}"] - rows_b[idx][f"share_{r}"])
                per_region_abs[r].append(d)
                diffs.append(d)
            per_case_max.append(max(diffs))
        drift_of_medians = max(
            abs(
                weight_by_level[lvl_a][f"share_{r}"]["median"]
                - weight_by_level[lvl_b][f"share_{r}"]["median"]
            )
            for r in PHYSICAL_REGIONS
        )
        regional_drift[f"{lvl_a}_vs_{lvl_b}"] = {
            "per_case_max_regional_drift": _summarize(per_case_max),
            "drift_of_case_medians": float(drift_of_medians),
            "per_region_abs_drift": {
                r: _summarize(per_region_abs[r]) for r in PHYSICAL_REGIONS
            },
        }

    layer0_summary = {
        "drift_00_vs_07": _summarize([row["00_vs_07"] for row in per_case_drift]),
        "drift_09_vs_07": _summarize([row["09_vs_07"] for row in per_case_drift]),
        "drift_00_vs_09": _summarize([row["00_vs_09"] for row in per_case_drift]),
        "median_slice_kish_neff_07": _summarize(per_case_slice_neff_07),
    }

    w07 = weight_by_level["07"]
    compact_medians = {
        "kish_neff_over_n_00": weight_by_level["00"]["kish_neff_over_n"]["median"],
        "kish_neff_over_n_07": w07["kish_neff_over_n"]["median"],
        "kish_neff_over_n_09": weight_by_level["09"]["kish_neff_over_n"]["median"],
        "dynamic_range_07": w07["dynamic_range"]["median"],
        "near_wall_pct_07": 100.0 * w07["share_near_wall"]["median"],
        "wake_pct_07": 100.0 * w07["share_wake"]["median"],
        "far_field_pct_07": 100.0 * w07["share_far_field"]["median"],
        "on_surface_exact_07": w07["share_on_surface"]["median"],
        "outer_fringe_nominal_pct_07": 100.0
        * w07["share_outer_fringe_nominal"]["median"],
        "max_regional_drift_00_09_pct": 100.0
        * regional_drift["00_vs_09"]["per_case_max_regional_drift"]["median"],
        "layer0_drift_00_vs_07": layer0_summary["drift_00_vs_07"]["median"],
        "layer0_drift_09_vs_07": layer0_summary["drift_09_vs_07"]["median"],
        "layer0_slice_neff_07": layer0_summary["median_slice_kish_neff_07"]["median"],
    }

    return {
        "candidate_id": cand.candidate_id,
        "family": cand.family,
        "label": cand.label,
        "params": cand.params,
        "medians": compact_medians,
        "weight_stats_by_level": weight_by_level,
        "regional_weight_drift": regional_drift,
        "layer0_frozen_baseline": layer0_summary,
    }


def _print_summary_table(results: Sequence[Mapping[str, Any]]) -> None:
    header = (
        f"{'Measure':<32} | {'Neff/N(07)':>10} | {'DynRng(07)':>10} | "
        f"{'NW%':>6} {'Wk%':>6} {'Far%':>6} | {'Surf(07)':>10} | {'Frg%':>6} | "
        f"{'RegDr00-09':>10} | {'L0 00v07':>8} {'L0 09v07':>8} | {'L0 Neff_g':>9}"
    )
    print("\n" + header)
    print("-" * len(header))
    for entry in results:
        m = entry["medians"]
        print(
            f"{entry['label']:<32} | "
            f"{m['kish_neff_over_n_07']:10.4f} | "
            f"{m['dynamic_range_07']:10.2e} | "
            f"{m['near_wall_pct_07']:6.2f} {m['wake_pct_07']:6.2f} {m['far_field_pct_07']:6.2f} | "
            f"{m['on_surface_exact_07']:10.3e} | "
            f"{m['outer_fringe_nominal_pct_07']:6.2f} | "
            f"{m['max_regional_drift_00_09_pct']:9.3f}% | "
            f"{m['layer0_drift_00_vs_07']:8.4f} {m['layer0_drift_09_vs_07']:8.4f} | "
            f"{m['layer0_slice_neff_07']:9.1f}"
        )


def main() -> int:
    t0 = perf_counter()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    val_entries: list[dict[str, Any]] = manifest["partitions"]["val"]
    val_ids = [str(entry["sample_id"]) for entry in val_entries]
    if len(val_ids) != N_VAL_CASES or len(set(val_ids)) != N_VAL_CASES:
        raise ValueError(
            f"Expected {N_VAL_CASES} distinct val cases, got {len(val_ids)}."
        )
    if float(protocol["conditioning"]["fixed_fidelity_raw"]) != FIDELITY_RAW:
        raise ValueError("Unexpected fixed_fidelity_raw in Stage 3 protocol.")

    # Verify all 48 val files exist in manifest (strict val-only whitelist).
    expected_rel = {
        f"datasets/multi-fidelity-airfoil/{sid}/{lvl}.h5"
        for sid in val_ids
        for lvl in LEVELS
    }
    manifest_paths = {row["relative_path"] for row in manifest["files"]}
    if not expected_rel.issubset(manifest_paths):
        raise ValueError("Missing whitelisted val files in manifest.")

    catalog = build_candidate_catalog()
    candidate_ids = [c.candidate_id for c in catalog]

    normalizer = AirfoilNormalizer.load_json(NORMALIZER_PATH)
    model, block0, scale1, shift1 = _load_frozen_baseline_cpu(CHECKPOINT_PATH)
    attn0: TransolverAttention = block0.attn

    per_cand_weights: dict[str, dict[str, list[dict[str, float]]]] = {
        cid: {lvl: [] for lvl in LEVELS} for cid in candidate_ids
    }
    per_cand_drift: dict[str, list[dict[str, float]]] = {
        cid: [] for cid in candidate_ids
    }
    per_cand_slice_neff_07: dict[str, list[float]] = {cid: [] for cid in candidate_ids}
    native_baseline_drifts: list[dict[str, float]] = []
    min_sdf_observed = float("inf")

    print(
        f"Stage 7B measure comparison: val only (n={len(val_ids)}), CPU float32, "
        f"{len(catalog)} candidate measures, fidelity={FIDELITY_RAW}",
        flush=True,
    )

    for case_idx, sample_id in enumerate(val_ids, 1):
        case_t0 = perf_counter()
        att0_by_level: dict[str, dict[str, Tensor]] = {}
        native_by_level: dict[str, Tensor] = {}

        for lvl in LEVELS:
            h5_path = DATA_DIR / sample_id / f"{lvl}.h5"
            sample = load_airfoil_hdf5(h5_path, dtype=np.float64)
            coords_phys = np.asarray(sample.coords, dtype=np.float64)
            sdf_1d = np.asarray(sample.sdf, dtype=np.float64).reshape(-1)
            min_sdf_observed = min(min_sdf_observed, float(np.min(sdf_1d)))

            areas = nodal_area_weights(coords_phys, sample.connectivity)
            region_masks = compute_physical_region_masks(coords_phys, sdf_1d)
            on_surface = np.asarray(sample.on_surface[:, 0] > 0.5, dtype=np.bool_)
            x = coords_phys[:, 0]
            y = coords_phys[:, 1]
            outer_fringe_nominal = np.asarray(
                (x < NOMINAL_X_MIN)
                | (x > NOMINAL_X_MAX)
                | (y < NOMINAL_Y_MIN)
                | (y > NOMINAL_Y_MAX),
                dtype=np.bool_,
            )

            measures = compute_candidate_measures(catalog, areas, sdf_1d, region_masks)
            for cid in candidate_ids:
                per_cand_weights[cid][lvl].append(
                    compute_weight_stats(
                        measures[cid], region_masks, on_surface, outer_fringe_nominal
                    )
                )

            coords_norm, features_norm, _ = normalizer.normalize_sample(sample)
            fx_mid, slice_weights = _extract_layer0_projections(
                model, block0, scale1, shift1, coords_norm, features_norm
            )
            att0_map, slice_neff_map, native_att0 = _evaluate_layer0_all_candidates(
                attn0,
                fx_mid,
                slice_weights,
                candidate_ids,
                measures,
                compute_slice_neff=(lvl == "07"),
                verify_against_direct=(case_idx == 1 and lvl == "07"),
            )
            att0_by_level[lvl] = att0_map
            native_by_level[lvl] = native_att0
            if lvl == "07" and slice_neff_map is not None:
                for cid in candidate_ids:
                    per_cand_slice_neff_07[cid].append(slice_neff_map[cid])

            del fx_mid, slice_weights

        # Compute post-SDPA Layer-0 slice drifts for this case.
        for cid in candidate_ids:
            ref = att0_by_level["07"][cid]
            ref_norm = float(torch.linalg.vector_norm(ref).item())
            if ref_norm <= 0.0:
                raise ValueError(f"Zero reference att_0 norm for {sample_id}/{cid}.")
            d_00_07 = (
                float(torch.linalg.vector_norm(att0_by_level["00"][cid] - ref).item())
                / ref_norm
            )
            d_09_07 = (
                float(torch.linalg.vector_norm(att0_by_level["09"][cid] - ref).item())
                / ref_norm
            )
            ref09 = att0_by_level["09"][cid]
            d_00_09 = float(
                torch.linalg.vector_norm(att0_by_level["00"][cid] - ref09).item()
            ) / float(torch.linalg.vector_norm(ref09).item())
            per_cand_drift[cid].append(
                {"00_vs_07": d_00_07, "09_vs_07": d_09_07, "00_vs_09": d_00_09}
            )

        nat_ref = native_by_level["07"]
        nat_norm = float(torch.linalg.vector_norm(nat_ref).item())
        native_baseline_drifts.append(
            {
                "00_vs_07": float(
                    torch.linalg.vector_norm(native_by_level["00"] - nat_ref).item()
                )
                / nat_norm,
                "09_vs_07": float(
                    torch.linalg.vector_norm(native_by_level["09"] - nat_ref).item()
                )
                / nat_norm,
            }
        )
        print(
            f"[{case_idx:02d}/{N_VAL_CASES}] {sample_id}: {perf_counter() - case_t0:.2f}s",
            flush=True,
        )

    candidate_results = [
        _aggregate_candidate(
            cand,
            per_cand_weights[cand.candidate_id],
            per_cand_drift[cand.candidate_id],
            per_cand_slice_neff_07[cand.candidate_id],
        )
        for cand in catalog
    ]

    elapsed_s = perf_counter() - t0
    report: dict[str, Any] = {
        "schema_version": "stage7b-measure-comparison-v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "device": "cpu",
        "dtype": "float32",
        "cuda_used": False,
        "runtime_seconds": float(elapsed_s),
        "partition": "val",
        "n_cases": len(val_ids),
        "val_sample_ids": val_ids,
        "test_cases_loaded": 0,
        "levels": list(LEVELS),
        "fidelity_raw": FIDELITY_RAW,
        "quadrature_eps": QUADRATURE_EPS,
        "nominal_box_chord": {
            "x_min": NOMINAL_X_MIN,
            "x_max": NOMINAL_X_MAX,
            "y_min": NOMINAL_Y_MIN,
            "y_max": NOMINAL_Y_MAX,
        },
        "min_sdf_observed_chord": float(min_sdf_observed),
        "provenance": {
            "git": git_provenance(ROOT),
            "manifest_path": str(MANIFEST_PATH.relative_to(ROOT)),
            "manifest_sha256": _sha256_file(MANIFEST_PATH),
            "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "protocol_sha256": _sha256_file(PROTOCOL_PATH),
            "checkpoint_path": str(CHECKPOINT_PATH.relative_to(ROOT)),
            "checkpoint_sha256": _sha256_file(CHECKPOINT_PATH),
            "normalizer_path": str(NORMALIZER_PATH.relative_to(ROOT)),
            "normalizer_sha256": _sha256_file(NORMALIZER_PATH),
        },
        "sanity_check_native_baseline_plus_1e5": {
            "drift_00_vs_07": _summarize(
                [row["00_vs_07"] for row in native_baseline_drifts]
            ),
            "drift_09_vs_07": _summarize(
                [row["09_vs_07"] for row in native_baseline_drifts]
            ),
        },
        "candidates": candidate_results,
        "per_case_layer0_drift": {
            cid: [
                {"sample_id": sid, **row}
                for sid, row in zip(val_ids, per_cand_drift[cid], strict=True)
            ]
            for cid in candidate_ids
        },
        "per_case_slice_neff_07": {
            cid: [
                {"sample_id": sid, "median_slice_kish_neff_07": val}
                for sid, val in zip(val_ids, per_cand_slice_neff_07[cid], strict=True)
            ]
            for cid in candidate_ids
        },
    }

    _write_json_atomic(report, OUTPUT_PATH)
    _print_summary_table(candidate_results)
    nat_00 = report["sanity_check_native_baseline_plus_1e5"]["drift_00_vs_07"]["median"]
    nat_09 = report["sanity_check_native_baseline_plus_1e5"]["drift_09_vs_07"]["median"]
    print(
        f"\nSanity check (native baseline +1e-5 denom, CPU fp32): "
        f"L0 00v07={nat_00:.6f}, L0 09v07={nat_09:.6f}"
    )
    print(f"Wrote {OUTPUT_PATH} in {elapsed_s:.2f}s (CPU only).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
