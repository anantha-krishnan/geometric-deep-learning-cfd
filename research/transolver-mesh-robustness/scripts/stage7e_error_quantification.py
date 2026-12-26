"""Run the frozen Stage 7E audit on pinned validation and local exploratory cases."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial, wraps
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.hdf5_io import AirfoilSample
from eval.metrics import (
    _extract_freestream_conditions,
    sample_physical_targets,
    surface_vertex_length_weights,
)
from eval.remapping import (
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
)
from models.transolver import AirfoilTransolver, TransolverAttention
from physics.forces import integrate_airfoil_forces
from physics.quadrature import nodal_area_weights
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _read_json_with_sha256,
    _write_json_atomic,
    predict_physical_fields,
)
from stage6_diagnostic_probes import PAIRS, SURFACE_GRID
from stage7a_diagnose_h1 import _AttentionCapture
from stage7d_ood_flowzone_and_slice_xray import (
    AUDIT,
    CAP,
    F64,
    FIDELITY,
    FLOW,
    LAYERS,
    PINNED,
    RUNS,
    WALL,
    Mask,
    Model,
    Record,
    audited_json,
    audited_ood,
    flow_zones,
    load_models,
    load_ood_sample,
    scales,
    table,
    validation_index,
)

OUT = ROOT / "artifacts" / "stage7e_error_quant"
LEVELS = ("00", "07", "09")
CHANNELS = (*FLOW, *WALL)
FORCES = ("abs_dCd", "abs_dCl")
SPEED_COHORTS = ("low_re", "controls", "high_re")
WAKE_COHORTS = ("controls", "high_aoa_all", "high_aoa_unflagged")
BUDGET_REGIONS = ("LE_upper_BL", "lower_TE_BL", "wake_wind", "far_field")
SLICE_CLASSES = ("S_nw", "S_wake", "S_far")
WAKE_SUBSETS = ("wake_wind", "tilted_only")
REPORT_LAYERS = ("L0", "L3", "L6", "L9", "L11", "layer_mean")
B_METRICS = (
    "volume_rel_l2",
    "volume_rel_l2_ux",
    "volume_rel_l2_uy",
    "volume_rel_l2_p",
    "surface_rel_l2_p",
    "surface_rel_l2_wss_x",
    *FORCES,
)
B_FIELDS = (
    "E_total",
    "E_slice_drift",
    "E_coord_alias",
    "reduction_pct",
    "slice_squared_share",
    "coord_squared_share",
    "cross_term",
    "metric_b_native_finer_ref",
    "metric_b_frozen_finer_ref",
)


class _InjectableCapture(_AttentionCapture):
    def __init__(self, donor: Tensor | None) -> None:
        super().__init__()
        self.donor = donor

    def __torch_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        result = super().__torch_function__(func, types, args, kwargs)
        donor = self.donor
        if donor is not None and func is F.scaled_dot_product_attention:
            if (donor.shape, donor.dtype, donor.device) != (
                result.shape,
                result.dtype,
                result.device,
            ):
                raise ValueError(
                    "Donor and recipient SDPA outputs must match in shape, dtype and device"
                )
            return donor
        return result


Observer = Callable[[int, Tensor, Tensor | None, Tensor | None], None]


@contextmanager
def trace_attention(
    model: AirfoilTransolver,
    *,
    donor: Mapping[int, Tensor] | None = None,
    observer: Observer | None = None,
) -> Generator[dict[int, Tensor]]:
    """Reuse the native H3/Baseline capture; swap only the post-SDPA value."""
    modules = [m for m in model.modules() if isinstance(m, TransolverAttention)]
    expected = set(range(model.config.num_layers))
    if (
        model.training
        or len(modules) != len(expected)
        or (donor is not None and set(donor) != expected)
    ):
        raise ValueError("Need an eval model and complete, layer-aligned donor tokens")
    traces: dict[int, Tensor] = {}

    def wrap(module: TransolverAttention, layer: int) -> Callable[..., Tensor]:
        forward = module.forward

        @wraps(forward)
        def capture(
            x: Tensor, mask: Tensor | None = None, node_weights: Tensor | None = None
        ) -> Tensor:
            with _InjectableCapture(
                None if donor is None else donor[layer]
            ) as observed:
                output = forward(x, mask=mask, node_weights=node_weights)
            if (
                layer in traces
                or observed.attended is None
                or observed.assignments is None
            ):
                raise RuntimeError(
                    f"Unexpected native attention capture at layer {layer}"
                )
            traces[layer] = observed.attended
            if observer is not None:
                observer(layer, observed.assignments, mask, node_weights)
            return output

        return capture

    with ExitStack() as stack:
        for layer, module in enumerate(modules):
            stack.enter_context(patch.object(module, "forward", wrap(module, layer)))
        yield traces
    if set(traces) != expected:
        raise RuntimeError("Missing attention layers")


def assert_parity(native: F64, traced: F64, label: str) -> float:
    maximum = float(np.max(np.abs(native - traced)))
    if maximum != 0:
        raise RuntimeError(f"{label}: expected exact prediction parity, got {maximum}")
    return maximum


def predict_for(bundle: Model, device: torch.device) -> Callable[[AirfoilSample], F64]:
    model, normalizer, beta, delta = bundle
    return partial(
        predict_physical_fields,
        model,
        normalizer=normalizer,
        fixed_fidelity=FIDELITY,
        device=device,
        autocast_bf16=True,
        quadrature_sdf_beta=beta,
        quadrature_sdf_delta=delta,
    )


def force_coefficients(
    sample: AirfoilSample, fields: F64, speed: float, angle: float
) -> F64:
    loads = integrate_airfoil_forces(
        fields[:, 2],
        fields[:, 3:5],
        sample.aero_to_internal,
        sample.aero_line_connectivity,
        sample.aero_line_length,
        sample.aero_line_normals,
        u_inf=speed,
        aoa_deg=angle,
    )
    return np.array([loads.cd_total, loads.cl_total])


def error_components(
    native: F64, frozen: F64, reference: F64 | None, finer_ref: F64 | None
) -> Record:
    """Decompose signed differences, using the same scale for every component."""
    native, frozen = native.ravel(), frozen.ravel()
    drift = native - frozen
    size = math.sqrt(native.size)

    def divisor(ref: F64 | None) -> float:
        return (
            1.0 if ref is None else max(float(np.linalg.norm(ref)) / size, 1e-12) * size
        )

    total, slice_drift, remaining = [
        float(np.linalg.norm(d)) for d in (native, drift, frozen)
    ]
    energies = slice_drift**2 + remaining**2
    cross = 2 * float(np.dot(drift, frozen))
    if not math.isclose(
        total**2, energies + cross, rel_tol=1e-10, abs_tol=1e-10 * energies
    ):
        raise ArithmeticError("Residual energy does not close with the cross-term")
    scale, finer_scale = divisor(reference), divisor(finer_ref)
    return {
        "E_total": total / scale,
        "E_slice_drift": slice_drift / scale,
        "E_coord_alias": remaining / scale,
        "reduction_pct": 100 * (1 - remaining / total) if total > 0 else None,
        "slice_squared_share": slice_drift**2 / energies if energies > 0 else None,
        "coord_squared_share": remaining**2 / energies if energies > 0 else None,
        "cross_term": cross / scale**2,
        "metric_b_native_finer_ref": total / finer_scale,
        "metric_b_frozen_finer_ref": remaining / finer_scale,
    }


def val_case(
    samples: Mapping[str, AirfoilSample], bundle: Model, device: torch.device, grid: F64
) -> Record:
    model, *_ = bundle
    predict = predict_for(bundle, device)
    ref = samples["07"]
    speed, angle = _extract_freestream_conditions(ref)
    for sample in samples.values():
        verify_conditions(sample, speed, angle)
    native = {"07": predict(ref)}
    with trace_attention(model) as donor:
        traced = predict(ref)
    trace_diff = assert_parity(native["07"], traced, f"{ref.sample_id}/07 trace")
    with trace_attention(model, donor=donor):
        injected = predict(ref)
    self_diff = assert_parity(
        native["07"], injected, f"{ref.sample_id}/07 self-injection"
    )
    frozen = {"07": injected}
    for level in ("09", "00"):
        sample = samples[level]
        native[level] = predict(sample)
        with trace_attention(model, donor=donor):
            frozen[level] = predict(sample)

    volumes, support, surfaces, loads = {}, {}, {}, {}
    for level, sample in samples.items():
        a, b = native[level], frozen[level]
        query_vol, support[level] = interpolate_volume_to_grid(
            sample.coords,
            sample.connectivity,
            np.column_stack((a[:, :3], b[:, :3])),
            grid,
        )
        wall = sample.aero_to_internal
        query_wall = interpolate_surface_to_arc_grid(
            sample.coords[wall],
            sample.aero_line_connectivity,
            np.column_stack((a[wall, 2:5], b[wall, 2:5])),
            n_grid=SURFACE_GRID,
        )
        volumes[level] = (query_vol[:, :3], query_vol[:, 3:])
        surfaces[level] = (query_wall[:, :3], query_wall[:, 3:])
        loads[level] = tuple(
            force_coefficients(sample, v, speed, angle) for v in (a, b)
        )

    pairs = {}
    for a, b in PAIRS:
        shared = support[a] & support[b]
        if not np.any(shared):
            raise ValueError(f"No shared cells for {ref.sample_id}/{a}_vs_{b}")
        va, vb = volumes[a], volumes[b]
        sa, sb = surfaces[a], surfaces[b]
        fa, fb = loads[a], loads[b]
        metrics = {}
        for metric, index in zip(B_METRICS[:4], (slice(None), 0, 1, 2), strict=True):
            x, x_cf = (v[shared, index] for v in va)
            y, y_cf = (v[shared, index] for v in vb)
            metrics[metric] = error_components(
                x - y, x_cf - y_cf, x if a == "07" else y, y
            )
        for metric, index in zip(B_METRICS[4:6], (0, 1), strict=True):
            x, x_cf = (v[:, index] for v in sa)
            y, y_cf = (v[:, index] for v in sb)
            metrics[metric] = error_components(
                x - y, x_cf - y_cf, x if a == "07" else y, y
            )
        for i, metric in enumerate(FORCES):
            metrics[metric] = error_components(
                np.array(fa[0][i] - fb[0][i]), np.array(fa[1][i] - fb[1][i]), None, None
            )
        pairs[f"{a}_vs_{b}"] = {
            "n_shared_volume_points": int(shared.sum()),
            "anchor_level": "07" if "07" in (a, b) else b,
            "metrics": metrics,
        }
    return {
        "sample_id": ref.sample_id,
        "u_inf": speed,
        "aoa_deg": angle,
        "trace_max_abs_diff": trace_diff,
        "self_injection_max_abs_diff": self_diff,
        "pairs": pairs,
    }


def disjoint_regions(xy: F64, sdf: F64, aoa_rad: float) -> tuple[dict[str, Mask], Mask]:
    zones = flow_zones(xy, sdf, aoa_rad)
    near, wake = zones["near_wall"], zones["wake_wind"]
    x, y = xy.T
    le = near & ((x <= 0.25) | (y >= 0.0))
    return dict(
        zip(BUDGET_REGIONS, (le, near & ~le, wake, ~(near | wake)), strict=True)
    ), wake & ~zones["wake_horiz"]


def regional_budget(
    error: F64, area: F64, regions: Mapping[str, Mask], scale: F64
) -> Record:
    masks = np.stack([regions[r] for r in BUDGET_REGIONS])
    if masks.shape != (len(BUDGET_REGIONS), len(area)) or not np.all(
        masks.sum(axis=0) == 1
    ):
        raise ValueError("Disjoint regions must cover each fluid node exactly once")
    squared = area[:, None] * np.square(error)
    total = squared.sum(axis=0)
    region_totals = np.zeros_like(total)
    budget = {}
    for region, keep in zip(BUDGET_REGIONS, masks, strict=True):
        mass = squared[keep].sum(axis=0)
        region_totals += mass
        total_area = float(area[keep].sum())
        budget[region] = {
            "n_nodes": int(keep.sum()),
            "area": total_area,
            "mse_share_pct": {
                c: float(100 * m / t) if t > 0 else None
                for c, m, t in zip(FLOW, mass, total, strict=True)
            },
            "rmse_nd": dict(
                zip(
                    FLOW,
                    (np.sqrt(mass / total_area) / scale).tolist()
                    if total_area > 0
                    else [None] * len(FLOW),
                    strict=True,
                )
            ),
        }
    if not np.allclose(region_totals, total, rtol=1e-11, atol=0):
        raise ArithmeticError("Squared-error budget does not close")
    return budget


def log_power_law(speed: F64, rmse: F64) -> Record:
    if (
        speed.ndim != 1
        or speed.shape != rmse.shape
        or len(speed) < 2
        or not (
            np.isfinite(speed).all()
            and np.isfinite(rmse).all()
            and np.all(speed > 0)
            and np.all(rmse > 0)
        )
    ):
        raise ValueError("OLS requires aligned finite positive speeds and errors")
    x, y = np.log(speed), np.log(rmse)
    xc, yc = x - x.mean(), y - y.mean()
    ssx, ssy = float(xc @ xc), float(yc @ yc)
    if ssx == 0:
        raise ValueError("OLS requires distinct speeds")
    slope = 0.0 if np.ptp(y) == 0 else float(xc @ yc) / ssx
    return {
        "n": len(x),
        "slope": slope,
        "intercept": float(y.mean() - slope * x.mean()),
        "r_squared": None
        if slope == 0.0 and np.ptp(y) == 0
        else 1 - float(np.square(yc - slope * xc).sum()) / ssy,
    }


def verify_conditions(sample: AirfoilSample, speed: float, angle: float) -> None:
    if not np.allclose(
        _extract_freestream_conditions(sample), (speed, angle), rtol=0, atol=1e-6
    ):
        raise ValueError(
            f"Freestream mismatch for {sample.sample_id}/{sample.fidelity_id}"
        )


def native_speed_errors(
    sample: AirfoilSample,
    fields: F64,
    error: F64,
    area: F64,
    speed: float,
    angle: float,
) -> Record:
    wall = sample.aero_to_internal
    length = surface_vertex_length_weights(
        len(wall), sample.aero_line_connectivity, sample.aero_line_length.reshape(-1)
    )
    vol = np.sqrt(np.average(np.square(error[:, :3]), axis=0, weights=area))
    surf = np.sqrt(np.average(np.square(error[wall, 2:5]), axis=0, weights=length))
    dim = np.r_[vol, surf]
    scale = scales(speed)
    nd = dim / np.r_[scale, np.repeat(scale[2], 3)]
    force_err = np.abs(
        force_coefficients(sample, fields, speed, angle)
        - [sample.cd_openfoam, sample.cl_openfoam]
    )
    return {
        "rmse_dim": dict(zip(CHANNELS, dim.tolist(), strict=True)),
        "rmse_nd": dict(zip(CHANNELS, nd.tolist(), strict=True)),
        **dict(zip(FORCES, force_err.tolist(), strict=True)),
    }


class RoutingObservations:
    """Keep per-token sufficient statistics, not node-by-slice arrays across layers."""

    def __init__(
        self,
        regions: Mapping[str, Mask],
        tilted: Mask,
        device: torch.device,
        *,
        controls: bool,
        quadrature: bool,
    ) -> None:
        self.quadrature = quadrature
        self.controls = controls
        self.pool: dict[int, F64] = {}
        self.route: dict[int, F64] = {}
        wake = regions["wake_wind"]
        self.counts = np.array([wake.sum(), tilted.sum()])
        near = regions["LE_upper_BL"] | regions["lower_TE_BL"]
        self.indicators = torch.as_tensor(
            np.stack([near, wake, regions["far_field"], wake, tilted]),
            dtype=torch.float32,
            device=device,
        )

    def __call__(
        self,
        layer: int,
        assignments: Tensor,
        mask: Tensor | None,
        node_weights: Tensor | None,
    ) -> None:
        batch, heads, nodes, slices = assignments.shape
        if (batch, heads, slices) != (1, 8, 256) or nodes != self.indicators.shape[1]:
            raise ValueError("Expected full-mesh routing with 8 heads and 256 slices")
        if self.quadrature != (node_weights is not None):
            raise ValueError("Pooling must use the model's native measure")
        if mask is not None and not bool(mask.all()):
            raise ValueError("Routing audit expects no padded nodes")
        with torch.autocast(device_type=assignments.device.type, enabled=False):
            masses = assignments.new_zeros((heads, 3, slices), dtype=torch.float32)
            deslice = assignments.new_zeros((heads, 2, slices), dtype=torch.float32)
            for start in range(0, nodes, 8192):
                part = slice(start, start + 8192)
                w = assignments[0, :, part, :].float()
                ind = self.indicators[:, part]
                deslice += ind[3:] @ w
                if self.controls:
                    qw = (
                        w
                        if node_weights is None
                        else w * node_weights[0, None, part, None].float()
                    )
                    masses += ind[:3] @ qw
            if self.controls:
                total = masses.sum(dim=1, keepdim=True)
                if bool((total <= 0).any()):
                    raise ArithmeticError("A control token has no pooling mass")
                self.pool[layer] = (masses / total).cpu().double().numpy()
            self.route[layer] = deslice.cpu().double().numpy() / np.maximum(
                self.counts[None, :, None], 1
            )


def routing_summary(
    rows: Sequence[Record],
    observations: Mapping[str, Mapping[str, RoutingObservations]],
) -> tuple[Record, Record, Record]:
    controls = [r["sample_id"] for r in rows if r["cohort"] == "controls"]
    classes: Record = {}
    cases: Record = {}
    for name in RUNS:
        by_id = observations[name]
        mean_pool = np.mean(
            [[by_id[sid].pool[l] for l in range(LAYERS)] for sid in controls], axis=0
        )
        label = mean_pool.argmax(axis=2)  # [layer, head, slice]; ties use class order
        classes[name] = {
            f"L{layer}": {
                cls: int(np.count_nonzero(label[layer] == j))
                for j, cls in enumerate(SLICE_CLASSES)
            }
            for layer in range(LAYERS)
        }
        for sid, observed in by_id.items():
            route = np.stack([observed.route[l] for l in range(LAYERS)])
            direct = np.stack(
                [
                    (route * (label[:, :, None, :] == j)).sum(axis=3).mean(axis=1)
                    for j in range(len(SLICE_CLASSES))
                ],
                axis=-1,
            )
            by_subset = {}
            for i, subset in enumerate(WAKE_SUBSETS):
                n = int(observed.counts[i])
                frac = direct[:, i, :]
                row: Record = {"n_nodes": n, "fractions": {}}
                if n > 0:
                    if not np.allclose(frac.sum(axis=1), 1.0, rtol=0, atol=2e-3):
                        raise ArithmeticError("Deslicing fractions do not close")
                    row["fractions"] = {
                        k: dict(zip(SLICE_CLASSES, f.tolist(), strict=True))
                        for k, f in zip(
                            [*(f"L{l}" for l in range(LAYERS)), "layer_mean"],
                            [*frac, frac.mean(axis=0)],
                            strict=True,
                        )
                    }
                by_subset[subset] = row
            cases.setdefault(sid, {})[name] = by_subset
    summary = {}
    for group in WAKE_COHORTS:
        members = cohort_members(rows, group)
        summary[group] = {name: {} for name in RUNS}
        for name in RUNS:
            for subset in WAKE_SUBSETS:
                selected = [cases[r["sample_id"]][name][subset] for r in members]
                summary[group][name][subset] = {
                    "n_cases": len(selected),
                    "n_nonempty": sum(v["n_nodes"] > 0 for v in selected),
                    "n_nodes_total": sum(v["n_nodes"] for v in selected),
                    "fractions": summarize([v["fractions"] for v in selected]),
                }
    return classes, cases, summary


def summarize(rows: Sequence[Record]) -> Record:
    out: Record = {}
    for key in dict.fromkeys(key for row in rows for key in row):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values and isinstance(values[0], dict):
            out[key] = summarize(values)
        else:
            out[key] = {
                "n": len(values),
                "mean": float(np.mean(values)) if values else None,
                "median": float(np.median(values)) if values else None,
            }
    return out


def cohort_members(rows: Sequence[Record], group: str) -> list[Record]:
    return [
        r
        for r in rows
        if r["cohort"] == group
        or (
            r["cohort"] == "high_aoa"
            and (
                group == "high_aoa_all"
                or (group == "high_aoa_unflagged" and not r["high_c_flags"])
            )
        )
    ]


def speed_summary(rows: Sequence[Record]) -> Record:
    members = [r for r in rows if r["cohort"] in SPEED_COHORTS]
    speeds = np.array([r["u_inf"] for r in members], dtype=np.float64)
    fits = {}
    for name in RUNS:
        fits[name] = {}
        for j, channel in enumerate(CHANNELS):
            dim, nd = (
                log_power_law(
                    speeds, np.array([r["speed"][name][kind][channel] for r in members])
                )
                for kind in ("rmse_dim", "rmse_nd")
            )
            k = 1 if j < 2 else 2
            if not math.isclose(
                nd["slope"], dim["slope"] - k, rel_tol=0, abs_tol=1e-12
            ):
                raise ArithmeticError(
                    f"Nondimensional slope identity failed for {name}/{channel}"
                )
            fits[name][channel] = {"dimensional": dim, "nondimensional": nd, "k": k}
    return {
        "n": len(members),
        "fits": fits,
        "cohorts": {
            g: {
                "n": len(group),
                "u_inf_median": float(np.median([r["u_inf"] for r in group])),
                "metrics": summarize([r["speed"] for r in group]),
            }
            for g in SPEED_COHORTS
            for group in (cohort_members(members, g),)
        },
    }


def run_ood(
    selection: Record,
    receipts: Mapping[str, Record],
    models: Mapping[str, Model],
    device: torch.device,
) -> tuple[Record, Record, Record]:
    rows: list[Record] = []
    observations: dict[str, dict[str, RoutingObservations]] = {
        name: {} for name in models
    }
    parity = {}
    for case in selection["selected"]:
        sid, speed, angle, group = (
            case[key] for key in ("sample_id", "u_inf", "aoa_deg", "cohort")
        )
        in_speed, in_wake = group in SPEED_COHORTS, group in ("high_aoa", "controls")
        if not (in_speed or in_wake):
            continue
        sample = load_ood_sample(case, receipts[sid], "07")
        verify_conditions(sample, speed, angle)
        area = nodal_area_weights(sample.coords, sample.connectivity)
        target = sample_physical_targets(sample)
        scale = scales(speed)
        row: Record = {
            key: case[key]
            for key in (
                "sample_id",
                "cohort",
                "u_inf",
                "aoa_deg",
                "reynolds",
                "high_c_flags",
            )
        }
        row["n_nodes"] = len(area)
        regions, tilted = disjoint_regions(
            sample.coords, sample.sdf, math.radians(angle)
        )
        for name, bundle in models.items():
            model, *_ = bundle
            predict = predict_for(bundle, device)
            if in_wake:
                observed = RoutingObservations(
                    regions,
                    tilted,
                    device,
                    controls=group == "controls",
                    quadrature=model.config.use_area_quadrature,
                )
                with trace_attention(model, observer=observed):
                    pred = predict(sample)
                observations[name][sid] = observed
                model_parity = parity.setdefault(name, {})
                if group not in model_parity:
                    model_parity[group] = {
                        "sample_id": sid,
                        "max_abs_diff": assert_parity(
                            predict(sample), pred, f"{name}/{sid}/07 routing trace"
                        ),
                    }
                row.setdefault("budget", {})[name] = regional_budget(
                    pred[:, :3] - target[:, :3], area, regions, scale
                )
            else:
                pred = predict(sample)
            if in_speed:
                row.setdefault("speed", {})[name] = native_speed_errors(
                    sample, pred, pred - target, area, speed, angle
                )
        rows.append(row)
        print(f"OOD {len(rows)}/25 {sid} [{group}] complete", flush=True)
    count_groups = (
        "low_re",
        "controls",
        "high_re",
        "high_aoa_all",
        "high_aoa_unflagged",
    )
    if tuple(len(cohort_members(rows, g)) for g in count_groups) != (4, 6, 5, 10, 6):
        raise ValueError("Unexpected stage-7e OOD cohort counts")
    classes, routing_cases, routing = routing_summary(rows, observations)
    for row in rows:
        if row["sample_id"] in routing_cases:
            row["routing"] = routing_cases[row["sample_id"]]
    budgets = {
        g: {
            "n": len(group),
            "sample_ids": [r["sample_id"] for r in group],
            "metrics": summarize([r["budget"] for r in group]),
        }
        for g in WAKE_COHORTS
        for group in (cohort_members(rows, g),)
    }
    return (
        speed_summary(rows),
        {"budget": budgets, "slice_class_counts": classes, "routing": routing},
        {
            "audited_n": len(selection["selected"]),
            "n_inferred": len(rows),
            "inferred_level": "07",
            "trace_parity": parity,
            "cases": rows,
            "not_in_prespecified_checks": [
                c["sample_id"] for c in selection["selected"] if c["cohort"] == "thick"
            ],
        },
    )


def routing_contrasts(summary: Record) -> Record:
    def delta(a: Record, b: Record) -> Record:
        return {
            layer: {
                cls: 100 * (stats["mean"] - b[layer][cls]["mean"])
                for cls, stats in row.items()
            }
            for layer, row in a.items()
            if layer in b
        }

    return {
        "high_aoa_minus_controls_pp": {
            group: {
                name: {
                    sub: delta(
                        summary[group][name][sub]["fractions"],
                        summary["controls"][name][sub]["fractions"],
                    )
                    for sub in WAKE_SUBSETS
                }
                for name in RUNS
            }
            for group in WAKE_COHORTS[1:]
        },
        "h3_minus_baseline_pp": {
            group: {
                sub: delta(
                    summary[group]["h3"][sub]["fractions"],
                    summary[group]["baseline"][sub]["fractions"],
                )
                for sub in WAKE_SUBSETS
            }
            for group in WAKE_COHORTS
        },
    }


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.6g}"


def markdown(result: Record) -> str:
    val, speed, wake, ood = (
        result[k] for k in ("check1_val", "check2_speed", "check3_wake", "ood")
    )
    lines = [
        "# Stage 7E: frozen-slice intervention, speed scaling, and wake routing",
        "",
        "Frozen seed-43 Baseline and H3; CUDA bf16 autocast, eval/no-grad, fidelity 0.7, allocator cap 80%.",
        f"Used {val['n']} validation triplets. Audited all {ood['audited_n']} exploratory cases and inferred only the {ood['n_inferred']} eligible level-07 cases (the thick cohort is outside these checks). No confirmatory test data, downloads, or training.",
        f"Maximum H3 validation trace / self-injection change: **{val['trace_max_abs_diff']} / {val['self_injection_max_abs_diff']}**. "
        + "OOD native-vs-traced checks on "
        + ", ".join(
            f"{name}/{group}/{v['sample_id']}: {v['max_abs_diff']}"
            for name, groups in ood["trace_parity"].items()
            for group, v in groups.items()
        )
        + ".",
        "",
        "## 1. H3 validation: exact intervention decomposition",
        "",
        "On each recipient mesh, all 12 post-SDPA tensors are replaced by the native 07 tensors; routing weights and pointwise operations are still evaluated on the recipient's counterfactual state, not copied from 07. The 00-vs-09 comparison freezes both sides: slice drift is the change in the signed cross-mesh contrast (not the sum of individual effects).",
        "Volume uses pairwise shared fluid points on the 240x120 grid; surface uses the 512-point periodic arc grid. Loads are integrated on native meshes. Relative L2 uses one fixed native denominator for all three terms: 07 if in the pair, otherwise 09. The final two columns repeat total and residual on the protocol's finer-native denominator; using a fixed denominator keeps the reduction comparable.",
        "`total vector = drift vector + remaining vector`, but the terms are not generally orthogonal. The two requested squared-magnitude shares divide by the sum of component squares, not total squared disagreement. The signed cross-term closes the identity per case. The residual includes all pathways not removed by the intervention (including pointwise features, routing and remapping); it does not isolate `coord_scale=1000`.",
        "Every cell: case median / mean. Squared shares are fractions, reductions are percentages. Negative reduction means disagreement increased when frozen.",
        "",
    ]
    table(
        lines,
        (
            "Pair",
            "Metric",
            "Total",
            "Slice drift",
            "Remaining",
            "Reduction %",
            "Slice share",
            "Remaining share",
            "Cross-term",
            "Protocol B native",
            "Fixed-ref B frozen",
        ),
        (
            [
                pair,
                metric,
                *[
                    f"{fmt(row[key]['median'])} / {fmt(row[key]['mean'])}"
                    for key in B_FIELDS
                ],
            ]
            for pair, metrics in val["summary"].items()
            for metric, row in metrics.items()
        ),
    )
    lines += [
        "## 2. Native level-07 six-channel speed scaling (15 cases)",
        "",
        "Absolute force coefficient errors use OpenFOAM references. Flow uses lumped nodal area; surface uses lumped vertex arc length. Dimensional velocity is in m/s, pressure and shear are kinematic (m^2/s^2). Nondimensional RMSE divides by U_inf for velocities and 0.5 U_inf^2 otherwise. No pressure re-gauging.",
        "Untuned pooled OLS log-log fits are descriptive: speed and Reynolds number/cohort covary. The slope identity `b_nd = b_dim - k` follows from scaling; independent support for a mechanism must come from the pattern of slopes/fit quality, not the identity. Dynamic similarity gives `(k, 0)`; an additive dimensional floor gives `(0, -k)`.",
        "",
    ]
    table(
        lines,
        ("Model", "Channel", "k", "b_dim", "R^2 dim", "b_nd", "R^2 nd"),
        (
            [
                name,
                channel,
                str(row["k"]),
                *[
                    fmt(row[scale][metric])
                    for scale in ("dimensional", "nondimensional")
                    for metric in ("slope", "r_squared")
                ],
            ]
            for name, channels in speed["fits"].items()
            for channel, row in channels.items()
        ),
    )
    for group, row in speed["cohorts"].items():
        lines += [
            f"### {group}: n={row['n']}, median U_inf={fmt(row['u_inf_median'])} m/s",
            "",
        ]
        table(
            lines,
            (
                "Model",
                "Channel / load",
                "Dimensional RMSE",
                "Nondimensional RMSE or abs. load error",
            ),
            (
                [
                    name,
                    channel,
                    fmt(stats["rmse_dim"][channel]["median"]),
                    fmt(stats["rmse_nd"][channel]["median"]),
                ]
                if channel in CHANNELS
                else [name, channel, "-", fmt(stats[channel]["median"])]
                for name, stats in row["metrics"].items()
                for channel in (*CHANNELS, *FORCES)
            ),
        )
    lines += [
        "## 3A. Disjoint native 07 squared-error budget",
        "",
        "Near wall is SDF <= 0.05. `LE_upper_BL` takes near-wall nodes with x <= 0.25 or y >= 0; `lower_TE_BL` takes the remainder. `wake_wind` uses the Stage 7D trailing-edge-relative rotation by -AoA, excludes the near wall, and keeps s_w >= 0 and |n_w| <= 0.5. All remaining nodes are `far_field`, including horizontal-only wake outside the wind-aligned partition.",
        "Mean of per-case area-weighted squared-error shares closes to 100% per channel (aside from display rounding); regional nondimensional RMSE is a case median. Cases are weighted equally; unflagged uses the original CFD flags and is nested inside high-AoA all.",
        "",
    ]
    table(
        lines,
        (
            "Cohort (n)",
            "Model",
            "Region",
            "Channel",
            "Mean MSE share %",
            "Median RMSE nd",
        ),
        (
            [
                f"{group} ({row['n']})",
                name,
                region,
                channel,
                fmt(stats["mse_share_pct"][channel]["mean"]),
                fmt(stats["rmse_nd"][channel]["median"]),
            ]
            for group, row in wake["budget"].items()
            for name, regions in row["metrics"].items()
            for region, stats in regions.items()
            for channel in FLOW
        ),
    )
    lines += [
        "## 3B. Wake-to-slice routing",
        "",
        "Each model's 2,048 tokens per layer are labelled by their dominant mean pooling-mass share across the six controls. Baseline uses unit node measure; H3 uses its native SDF-weighted nodal area measure. The near-wall class combines the two BL regions. Ties use the displayed class order.",
        "Routing uses raw unweighted deslicing softmax probabilities. Fractions are averaged over selected nodes and heads within each case, then over nonempty cases; layer_mean weights all 12 layers equally. Tilted-only nodes are in the wind wake but outside the horizontal wake. Changes compare cohort means in percentage points. This measures routing overlap with control-derived classes; it does not show that reassigning tokens would reduce error.",
        "",
    ]
    table(
        lines,
        ("Model", "Layer", *SLICE_CLASSES),
        (
            [name, layer, *[str(row[cls]) for cls in SLICE_CLASSES]]
            for name, layers in wake["slice_class_counts"].items()
            for layer, row in layers.items()
        ),
    )
    table(
        lines,
        (
            "Cohort",
            "Model",
            "Wake nodes",
            "Cases",
            "Layer",
            *SLICE_CLASSES,
            "Delta S_wake vs controls (pp)",
            "Delta S_far vs controls (pp)",
        ),
        (
            [
                group,
                name,
                subset,
                f"{row['n_nonempty']}/{row['n_cases']}",
                layer,
                *[fmt(frac.get(cls, {}).get("mean")) for cls in SLICE_CLASSES],
                fmt(delta.get("S_wake")),
                fmt(delta.get("S_far")),
            ]
            for group, models in wake["routing"].items()
            for name, subsets in models.items()
            for subset, row in subsets.items()
            for layer in REPORT_LAYERS
            for frac in (row["fractions"].get(layer, {}),)
            for delta in (
                wake["contrasts"]["high_aoa_minus_controls_pp"]
                .get(group, {})
                .get(name, {})
                .get(subset, {})
                .get(layer, {}),
            )
        ),
    )
    table(
        lines,
        (
            "Cohort",
            "Wake nodes",
            "Layer",
            *(f"H3 - Baseline {cls} (pp)" for cls in SLICE_CLASSES),
        ),
        (
            [group, subset, layer, *[fmt(delta[cls]) for cls in SLICE_CLASSES]]
            for group, subsets in wake["contrasts"]["h3_minus_baseline_pp"].items()
            for subset, layers in subsets.items()
            for layer in REPORT_LAYERS
            if layer in layers
            for delta in (layers[layer],)
        ),
    )
    p = result["provenance"]
    lines += [
        f"CUDA peak allocated: {p['peak_allocated_bytes'] / 2**30:.3f} GiB; peak reserved: {p['peak_reserved_bytes'] / 2**30:.3f} GiB; elapsed: {p['elapsed_seconds']:.2f} s.",
        "",
    ]
    return "\n".join(lines)


@torch.no_grad()
def main() -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    selection, receipts, checkpoints = audited_ood()
    source = selection["inputs_sha256"]
    manifest = audited_json(
        ROOT / "configs" / "stage3_split_manifest.json", source["split"]
    )
    protocol = audited_json(
        ROOT / "configs" / "stage3_eval_protocol.json", source["protocol"]
    )
    vol, arc = (
        protocol["common_domain"][k] for k in ("volume_grid", "surface_arc_grid")
    )
    if (
        vol != selection["protocol_grid"]["volume_grid"]
        or (vol["nx"], vol["ny"], arc["n_grid"]) != (240, 120, SURFACE_GRID)
        or protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
    ):
        raise ValueError("Unexpected Metric B grid or conditioning")
    grid, _ = make_common_volume_grid(
        (vol["x_bounds"][0], vol["x_bounds"][1]),
        (vol["y_bounds"][0], vol["y_bounds"][1]),
        vol["nx"],
        vol["ny"],
    )
    prior, val_digest = _read_json_with_sha256(
        ROOT / "artifacts" / RUNS["h3"] / "eval_val" / "stage5_summary.json"
    )
    val_ids, index = validation_index(manifest, prior)
    if set(val_ids) & receipts.keys():
        raise ValueError("Validation and exploratory OOD cases must be separate")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bf16 is required; no CPU fallback")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    models = load_models(checkpoints, source, selection["dataset_revision"], device)
    for model, *_ in models.values():
        cfg = model.config
        if (cfg.num_layers, cfg.num_heads, cfg.slice_num) != (LAYERS, 8, 256):
            raise ValueError("Unexpected routing architecture")
    val = []
    for i, sid in enumerate(val_ids, 1):
        samples = {
            level: _load_verified_sample(ROOT, index, sid, level, True)
            for level in LEVELS
        }
        val.append(val_case(samples, models["h3"], device, grid))
        print(f"val {i}/16 {sid} complete", flush=True)
    speed, wake, ood = run_ood(selection, receipts, models, device)
    wake["contrasts"] = routing_contrasts(wake["routing"])
    result = {
        "provenance": {
            "models": checkpoints,
            "dataset_revision": selection["dataset_revision"],
            "audit_sha256": {**PINNED, **AUDIT},
            "source_input_sha256": source,
            "val_summary_sha256": val_digest,
            "volume_grid": vol,
            "surface_grid": arc,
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
        "check1_val": {
            "n": len(val),
            "levels": list(LEVELS),
            "donor_level": "07",
            "trace_max_abs_diff": max(r["trace_max_abs_diff"] for r in val),
            "self_injection_max_abs_diff": max(
                r["self_injection_max_abs_diff"] for r in val
            ),
            "cases": val,
            "summary": {
                pair: summarize([r["pairs"][pair]["metrics"] for r in val])
                for a, b in PAIRS
                for pair in (f"{a}_vs_{b}",)
            },
        },
        "check2_speed": speed,
        "check3_wake": wake,
        "ood": ood,
    }
    report = markdown(result)
    OUT.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(result, OUT / "error_quantification.json")
    (OUT / "error_quantification_summary.md").write_text(report, encoding="utf-8")
    print(f"Wrote {OUT}; {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
