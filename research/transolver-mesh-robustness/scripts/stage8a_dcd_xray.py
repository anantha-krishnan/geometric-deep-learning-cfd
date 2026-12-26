"""Run the frozen Stage 8A drag audit on local validation and selected OOD cases."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.normalization import AirfoilNormalizer
from eval.metrics import _extract_freestream_conditions
from eval.remapping import (
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
)
from models.transolver import TransolverConfig
from physics.forces import ForceBreakdown, integrate_airfoil_forces
from physics.quadrature import sdf_compensated_area_weights, surface_arc_length_order
from stage5_evaluate_baseline import _load_verified_sample, predict_physical_fields
from stage7c_xray_h3 import validation_index
from stage7e_error_quantification import (
    SLICE_CLASSES,
    WAKE_SUBSETS,
    assert_parity,
    disjoint_regions,
    error_components,
    summarize,
    trace_attention,
    verify_conditions,
)
from stage8a_evaluate_s1_ood import (
    BETA,
    DELTA,
    F64,
    FIDELITY,
    GIB,
    LEVELS,
    PINS,
    RUN,
    AirfoilSample,
    AirfoilTransolver,
    Record,
    SE2FeatureNormalizer,
    file_sha256_and_size,
    load_frozen,
    load_local_mesh,
    load_s1,
    predict_s1,
    read_verified,
)

from physics import se2_features

OUT = RUN / "xray_dcd"
OOD_PRIOR_PIN = "c01f8026f74a66a8495d067d1f106c9543b1aacc057aabfbabb5cc28d7a073bb"
VAL_PRIOR_PIN = "508b63daf7338fa153ef8131f6201490b53aa6fa6a965b51392be437e4a64431"
CAP = 0.80
LAYERS = 12
PAIRS = (("00", "07"), ("07", "09"), ("00", "09"))
ARCS = ("LE", "mid_upper", "mid_lower", "TE")
LOADS = ("cd_total", "cd_pressure", "cd_viscous", "cl_total")
VARIANTS = ("native", "pin_xle_to_07", "pin_xle_to_origin", "frozen_07_sdpa")
METRICS = ("abs_dCd", "abs_dCd_p", "abs_dCl", "surf_Cp", "vol_Cp", "volume_rel_l2")
FORCE_COHORTS = ("val", "high_aoa", "high_aoa_unflagged")
ROUTE_COHORTS = ("controls", "high_aoa", "low_re")
COUNTS = dict(
    zip((*FORCE_COHORTS, "controls", "low_re"), (16, 10, 6, 6, 4), strict=True)
)
ORIGIN_ANCHORS = (np.array([0.0, 0.0]), np.array([1.0, 0.0]))
Anchors = tuple[F64, F64]


def arc_ids(midpoints: F64) -> NDArray[np.int64]:
    x, y = midpoints.T
    return np.select((x < 0.05, x > 0.90, y >= 0), (0, 3, 1), default=2)


@dataclass(frozen=True, slots=True)
class Polyline:
    xy: F64
    edges: NDArray[np.int64]
    length: F64
    normals: F64

    @classmethod
    def from_sample(cls, sample: AirfoilSample) -> Polyline:
        return cls(
            sample.coords[sample.aero_to_internal, :2],
            sample.aero_line_connectivity,
            sample.aero_line_length,
            sample.aero_line_normals,
        )

    def integrate(
        self,
        wall: F64,
        speed: float,
        angle: float,
        keep: NDArray[np.bool_] | slice = slice(None),
    ) -> ForceBreakdown:
        return integrate_airfoil_forces(
            wall[:, 0],
            wall[:, 1:3],
            np.arange(len(self.xy)),
            self.edges[keep],
            self.length[keep],
            self.normals[keep],
            u_inf=speed,
            aoa_deg=angle,
        )

    def arc_drag(self, wall: F64, speed: float, angle: float) -> F64:
        labels = arc_ids(self.xy[self.edges].mean(axis=1))
        parts = np.zeros((len(ARCS), 2))
        for i in range(len(ARCS)):
            keep = labels == i
            if np.any(keep):
                f = self.integrate(wall, speed, angle, keep)
                parts[i] = f.cd_pressure, f.cd_viscous
        total = self.integrate(wall, speed, angle)
        if np.any(
            np.abs(parts.sum(axis=0) - [total.cd_pressure, total.cd_viscous]) >= 1e-12
        ):
            raise ArithmeticError("Four-arc drag sum does not close")
        return parts

    def grid_arc_ids(self, n_grid: int) -> NDArray[np.int64]:
        order, s = surface_arc_length_order(self.xy, self.edges, close_loop=True)
        seg = np.searchsorted(s, np.arange(n_grid) / n_grid, side="right") - 1
        return arc_ids((self.xy[order[seg]] + self.xy[order[seg + 1]]) / 2)


def remap_wall(source: Polyline, target: Polyline, wall: F64) -> F64:
    """Periodically interpolate p and both lab-frame WSS components, TE to TE."""
    order, s = surface_arc_length_order(source.xy, source.edges, close_loop=True)
    dest, query = surface_arc_length_order(target.xy, target.edges)
    if len(order) != len(source.xy) + 1 or len(dest) != len(target.xy):
        raise ValueError("Expected every surface vertex to belong to the boundary loop")
    result = np.empty((len(dest), wall.shape[1]), dtype=np.float64)
    for i in range(wall.shape[1]):
        result[dest, i] = np.interp(query, s, wall[order, i])
    return result


def load_vector(force: ForceBreakdown) -> F64:
    return np.array([getattr(force, key) for key in LOADS], dtype=np.float64)


def force_delta(a: F64, b: F64) -> Record:
    d = b - a
    return {
        k: {"signed": float(v), "absolute": abs(float(v))}
        for k, v in zip(LOADS, d, strict=True)
    }


def rmse(v: F64) -> float:
    return float(np.sqrt(np.mean(np.square(v))))


def drag_check(
    samples: Mapping[str, AirfoilSample],
    fields: Mapping[str, F64],
    n_grid: int,
) -> Record:
    speed, angle = _extract_freestream_conditions(samples["07"])
    # Use each mesh's native freestream, as in the Stage 5 force integrals.
    conditions = {k: _extract_freestream_conditions(s) for k, s in samples.items()}
    poly = {k: Polyline.from_sample(s) for k, s in samples.items()}
    wall = {k: fields[k][s.aero_to_internal, 2:5] for k, s in samples.items()}
    loads = {
        k: load_vector(poly[k].integrate(v, *conditions[k])) for k, v in wall.items()
    }
    ar = {k: poly[k].arc_drag(wall[k], *conditions[k]) for k in ("07", "09")}
    delta = ar["09"] - ar["07"]
    diff = np.diff(
        np.stack(
            [
                interpolate_surface_to_arc_grid(
                    poly[k].xy, poly[k].edges, wall[k], n_grid=n_grid
                )
                for k in ("07", "09")
            ]
        ),
        axis=0,
    )[0] / (0.5 * speed**2)
    wind = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    arc_mask = poly["07"].grid_arc_ids(n_grid)
    arc_rows = {}
    for j, arc in enumerate(ARCS):
        p, f = map(float, delta[j])
        v = diff[arc_mask == j]
        arc_rows[arc] = {
            "cd_pressure_07": float(ar["07"][j, 0]),
            "cd_pressure_09": float(ar["09"][j, 0]),
            "cd_viscous_07": float(ar["07"][j, 1]),
            "cd_viscous_09": float(ar["09"][j, 1]),
            "signed_dCd_p": p,
            "abs_dCd_p": abs(p),
            "signed_dCd_f": f,
            "abs_dCd_f": abs(f),
            "n_grid": len(v),
            "Cp_rmse": rmse(v[:, 0]) if len(v) else None,
            "cf_vector_rmse": rmse(np.linalg.norm(v[:, 1:3], axis=1))
            if len(v)
            else None,
            "cf_drag_rmse": rmse(v[:, 1:3] @ wind) if len(v) else None,
        }
    mapped = load_vector(
        poly["07"].integrate(
            remap_wall(poly["09"], poly["07"], wall["09"]), *conditions["07"]
        )
    )
    if not np.allclose(
        loads["09"] - loads["07"],
        (loads["09"] - mapped) + (mapped - loads["07"]),
        rtol=0,
        atol=1e-12,
    ):
        raise ArithmeticError("Signed geometry + field drag does not close")
    return {
        "native_loads": {
            k: dict(zip(LOADS, v.tolist(), strict=True)) for k, v in loads.items()
        },
        "pairs": {f"{a}_vs_{b}": force_delta(loads[a], loads[b]) for a, b in PAIRS},
        "arcs_07_vs_09": arc_rows,
        "polyline_07_vs_09": {
            "native": force_delta(loads["07"], loads["09"]),
            "geometry": force_delta(mapped, loads["09"]),
            "field": force_delta(loads["07"], mapped),
            "pred09_on_poly07": dict(zip(LOADS, mapped.tolist(), strict=True)),
        },
    }


@dataclass(frozen=True, slots=True)
class S1Input:
    coords: Tensor
    mask: Tensor
    fidelity: Tensor
    weights: Tensor
    device: torch.device

    @classmethod
    def from_sample(cls, sample: AirfoilSample, device: torch.device) -> S1Input:
        coords = (
            torch.from_numpy(sample.coords.astype(np.float32)).unsqueeze(0).to(device)
        )
        mask = torch.ones(coords.shape[:2], dtype=torch.bool, device=device)
        fidelity = torch.tensor([[FIDELITY]], dtype=torch.float32, device=device)
        weights = sdf_compensated_area_weights(
            sample.coords, sample.connectivity, sample.sdf, beta=BETA, delta=DELTA
        )
        total = float(weights.sum())
        if not np.isfinite(weights).all() or not math.isfinite(total) or total <= 0:
            raise ValueError("Invalid native quadrature measure")
        return cls(
            coords,
            mask,
            fidelity,
            torch.from_numpy((weights / total).astype(np.float32))
            .unsqueeze(0)
            .to(device),
            device,
        )

    def features(
        self,
        sample: AirfoilSample,
        norm: SE2FeatureNormalizer,
        anchors: Anchors | None = None,
    ) -> tuple[Tensor, Tensor]:
        kwargs = {"r_anchor_delta": norm.r_anchor_delta, "sdf_delta": norm.sdf_delta}
        if anchors is None:
            raw, rot = se2_features.build_se2_features(sample, **kwargs)
        else:
            # Override just the detector; geometry-dependent inputs remain the recipient's.
            with patch.object(
                se2_features, "detect_airfoil_le_te", return_value=anchors
            ):
                raw, rot = se2_features.build_se2_features(sample, **kwargs)
        return (
            torch.from_numpy(norm.normalize_features(raw)).unsqueeze(0).to(self.device),
            torch.from_numpy(rot).to(self.device),
        )

    @torch.no_grad()
    def predict(
        self,
        model: AirfoilTransolver,
        norm: SE2FeatureNormalizer,
        features: tuple[Tensor, Tensor],
    ) -> F64:
        if model.training:
            raise ValueError("Expected an eval model")
        x, rot = features
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.device.type == "cuda",
        ):
            pred = model(
                self.coords, x, self.mask, self.fidelity, node_weights=self.weights
            )
        physical = norm.denormalize_and_rotate_targets_to_lab(pred[0].float(), rot)
        result = np.asarray(physical.cpu().numpy(), dtype=np.float64)
        if not np.isfinite(result).all():
            raise FloatingPointError("Nonfinite S1 prediction")
        return result


def metric_inputs(
    samples: Mapping[str, AirfoilSample],
    variants: Mapping[str, Mapping[str, F64]],
    grid: F64,
    n_grid: int,
) -> tuple[dict[str, tuple[F64, F64, F64]], dict[str, NDArray[np.bool_]]]:
    out, supports = {}, {}
    for k, sample in samples.items():
        values = [variants[v][k] for v in VARIANTS]
        poly = Polyline.from_sample(sample)
        wall = sample.aero_to_internal
        conditions = _extract_freestream_conditions(sample)
        # Batch variant channels on one native triangulation per level.
        vol, supports[k] = interpolate_volume_to_grid(
            sample.coords,
            sample.connectivity,
            np.column_stack([x[:, :3] for x in values]),
            grid,
        )
        surf = interpolate_surface_to_arc_grid(
            poly.xy,
            poly.edges,
            np.column_stack([x[wall, 2] for x in values]),
            n_grid=n_grid,
        )
        forces = np.stack(
            [load_vector(poly.integrate(x[wall, 2:5], *conditions)) for x in values]
        )
        out[k] = (
            forces,
            surf.T,
            vol.reshape(len(grid), len(values), 3).transpose(1, 0, 2),
        )
    return out, supports


def counterfactual_metrics(
    samples: Mapping[str, AirfoilSample],
    variants: Mapping[str, Mapping[str, F64]],
    grid: F64,
    n_grid: int,
) -> tuple[Record, Record, Record]:
    data, support = metric_inputs(samples, variants, grid, n_grid)
    speed, _ = _extract_freestream_conditions(samples["07"])
    q = 0.5 * speed**2
    pins, frozen, counts = {}, {}, {}
    for a, b in PAIRS:
        pair = f"{a}_vs_{b}"
        shared = support[a] & support[b]
        counts[pair] = int(shared.sum())
        if not counts[pair]:
            raise ValueError("Missing shared volume support")
        fa, sa, va = data[a]
        fb, sb, vb = data[b]
        va, vb = va[:, shared], vb[:, shared]
        residuals = [
            *(fb - fa)[:, [0, 1, 3]].T,
            (sb - sa) / q,
            (vb - va)[:, :, 2] / q,
            vb - va,
        ]
        pins[pair] = {
            v: {
                m: rmse(d[i]) for m, d in zip(METRICS[:-1], residuals[:-1], strict=True)
            }
            for i, v in enumerate(VARIANTS[:-1])
        }
        if a == "00" and b == "07":
            continue
        frozen[pair] = {}
        for metric, d in zip(METRICS, residuals, strict=True):
            native, replay = np.asarray(d[0]), np.asarray(d[-1])
            ref, finer = None, None
            if metric == "volume_rel_l2":
                ref, finer = (va if a == "07" else vb)[0], vb[0]
            elif metric.endswith("Cp"):
                # Stage 7E uses relative norms; a fixed unit reference yields Cp RMSE.
                ref = finer = np.ones_like(native)
            decomposition = error_components(native, replay, ref, finer)
            decomposition["E_remaining"] = decomposition.pop("E_coord_alias")
            decomposition["remaining_squared_share"] = decomposition.pop(
                "coord_squared_share"
            )
            frozen[pair][metric] = decomposition
    return pins, frozen, counts


class Routing:
    """Collect Stage 7E regional measures plus the full per-head/per-slice Kish N_eff."""

    def __init__(
        self, sample: AirfoilSample, angle: float, device: torch.device
    ) -> None:
        regions, tilted = disjoint_regions(
            sample.coords, sample.sdf, math.radians(angle)
        )
        near = regions["LE_upper_BL"] | regions["lower_TE_BL"]
        wake, far = regions["wake_wind"], regions["far_field"]
        self.ind = torch.as_tensor(
            np.stack([near, wake, far, wake, tilted]),
            device=device,
            dtype=torch.float32,
        )
        self.nodes = (int(wake.sum()), int(tilted.sum()))
        self.layers: dict[int, tuple[F64, F64, F64]] = {}

    def __call__(
        self,
        layer: int,
        assignments: Tensor,
        mask: Tensor | None,
        node_weights: Tensor | None,
    ) -> None:
        batch, heads, nodes, ns = assignments.shape
        if (
            (batch, heads, ns) != (1, 8, 256)
            or nodes != self.ind.shape[1]
            or node_weights is None
            or (mask is not None and not bool(mask.all()))
        ):
            raise ValueError("Expected native full-mesh weighted S1 assignments")
        with torch.autocast(device_type=assignments.device.type, enabled=False):
            bin_mass = assignments.new_zeros((heads, 3, ns), dtype=torch.float32)
            wake = assignments.new_zeros((heads, 2, ns), dtype=torch.float32)
            squares = assignments.new_zeros((heads, ns), dtype=torch.float32)
            for start in range(0, nodes, 8192):
                part = slice(start, start + 8192)
                w = assignments[0, :, part, :].float()
                ind = self.ind[:, part]
                wake += ind[3:] @ w
                qw = w * node_weights[0, None, part, None].float()
                bin_mass += ind[:3] @ qw
                squares += qw.square().sum(dim=1)
            mass = bin_mass.sum(dim=1)
            if bool((mass <= 0).any()) or bool((squares <= 0).any()):
                raise ArithmeticError("A token has zero native pooling mass")
            self.layers[layer] = (
                (bin_mass / mass[:, None, :]).cpu().double().numpy(),
                (
                    wake.cpu().double().numpy()
                    / np.maximum(self.nodes, 1)[None, :, None]
                ),
                (mass.square() / squares).cpu().double().numpy(),
            )


def routing_fractions(
    wake: F64, labels: NDArray[np.int64], nodes: tuple[int, int]
) -> Record:
    total = {}
    for i, subset in enumerate(WAKE_SUBSETS):
        if not nodes[i]:
            total[subset] = {cls: None for cls in SLICE_CLASSES}
            continue
        frac = [
            (wake[:, i, :] * (labels == j)).sum(axis=1).mean().item() for j in range(3)
        ]
        if not math.isclose(sum(frac), 1.0, abs_tol=2e-3):
            raise ArithmeticError("Wake routing fractions do not close")
        total[subset] = dict(zip(SLICE_CLASSES, frac, strict=True))
    return total


def token_counts(labels: NDArray[np.int64]) -> Record:
    return {
        cls: int(np.count_nonzero(labels == j)) for j, cls in enumerate(SLICE_CLASSES)
    }


def finish_routing(
    observations: Mapping[str, dict[str, Routing]], cases: Sequence[Record]
) -> Record:
    controls = [r["sample_id"] for r in cases if r["cohort"] == "controls"]
    templates = {
        k: {
            i: np.mean(
                [observations[sid][k].layers[i][0] for sid in controls], axis=0
            ).argmax(axis=1)
            for i in range(LAYERS)
        }
        for k in ("07", "09")
    }
    for row in cases:
        sid = row["sample_id"]
        if sid not in observations:
            continue
        row["routing"] = {}
        for k, observed in observations[sid].items():
            layers = {}
            for i, (pool, wake, kish) in observed.layers.items():
                own = pool.argmax(axis=1)
                layers[f"L{i}"] = {
                    "token_counts": token_counts(own),
                    "case_local_routes": routing_fractions(wake, own, observed.nodes),
                    "control_label_routes": routing_fractions(
                        wake, templates[k][i], observed.nodes
                    ),
                    "kish_median": float(np.median(kish)),
                    "kish_neff_by_head_and_slice": kish.tolist(),
                }
            row["routing"][k] = {
                "wake_node_counts": dict(
                    zip(WAKE_SUBSETS, observed.nodes, strict=True)
                ),
                "layers": layers,
            }
    return {
        k: {f"L{i}": token_counts(labels) for i, labels in t.items()}
        for k, t in templates.items()
    }


def post_sdpa_drift(a: Mapping[int, Tensor], b: Mapping[int, Tensor]) -> Record:
    anchor, other = (
        torch.stack([x[i] for i in range(LAYERS)]).float().flatten(1) for x in (a, b)
    )
    drift = torch.linalg.vector_norm(other - anchor, dim=1) / torch.linalg.vector_norm(
        anchor, dim=1
    )
    if not bool(torch.isfinite(drift).all()):
        raise FloatingPointError("Nonfinite relative slice drift")
    values = drift.cpu().double().tolist()
    return {
        **{f"L{i}": v for i, v in enumerate(values)},
        "layer_mean": sum(values) / LAYERS,
    }


def run_case(
    samples: Mapping[str, AirfoilSample],
    cohort: str,
    flags: list[str],
    s1: AirfoilTransolver,
    norm: SE2FeatureNormalizer,
    h3: Callable[[AirfoilSample], F64],
    device: torch.device,
    grid: F64,
    n_grid: int,
    *,
    evaluator_parity: bool,
) -> tuple[Record, dict[str, Routing]]:
    ref = samples["07"]
    speed, angle = _extract_freestream_conditions(ref)
    for sample in samples.values():
        verify_conditions(sample, speed, angle)
    row: Record = {
        "sample_id": ref.sample_id,
        "cohort": cohort,
        "high_c_flags": flags,
        "u_inf": speed,
        "aoa_deg": angle,
        "levels": list(samples),
    }
    inputs = {k: S1Input.from_sample(s, device) for k, s in samples.items()}
    features = {k: inputs[k].features(s, norm) for k, s in samples.items()}

    def predict(k: str, anchors: Anchors | None = None) -> F64:
        feats = (
            features[k]
            if anchors is None
            else inputs[k].features(samples[k], norm, anchors)
        )
        return inputs[k].predict(s1, norm, feats)

    observers = (
        {k: Routing(samples[k], angle, device) for k in ("07", "09")}
        if cohort in ROUTE_COHORTS
        else {}
    )
    native = {"07": predict("07")}
    with trace_attention(s1, observer=observers.get("07")) as donor:
        traced = predict("07")
    row["trace_max_abs_diff"] = assert_parity(
        native["07"], traced, f"{ref.sample_id}/07 trace"
    )
    with trace_attention(s1, donor=donor):
        injected = predict("07")
    row["self_injection_max_abs_diff"] = assert_parity(
        native["07"], injected, f"{ref.sample_id}/07 self-injection"
    )
    with trace_attention(s1, observer=observers.get("09")) as trace09:
        native["09"] = predict("09")
    row["post_sdpa_rel_l2_07_vs_09"] = post_sdpa_drift(donor, trace09)
    if cohort not in FORCE_COHORTS:
        return row, observers

    native["00"] = predict("00")
    if evaluator_parity:
        row["native_evaluator_max_abs_diff"] = {
            k: assert_parity(
                native[k],
                predict_s1(s1, samples[k], norm, device),
                f"{ref.sample_id}/{k} Stage 8A",
            )
            for k in LEVELS
        }
    frozen = {"07": injected}
    for k in ("00", "09"):
        with trace_attention(s1, donor=donor):
            frozen[k] = predict(k)
    native_anchors = {
        k: se2_features.detect_airfoil_le_te(
            s.coords[s.aero_to_internal], s.aero_line_connectivity
        )
        for k, s in samples.items()
    }
    pin07 = {
        k: (native[k] if k == "07" else predict(k, native_anchors["07"]))
        for k in LEVELS
    }
    origin = {k: predict(k, ORIGIN_ANCHORS) for k in LEVELS}
    row["anchors"] = {
        k: {"x_le": a.tolist(), "x_te": b.tolist()}
        for k, (a, b) in native_anchors.items()
    }
    row["force"] = {
        "h3": drag_check(samples, {k: h3(s) for k, s in samples.items()}, n_grid),
        "s1_h3": drag_check(samples, native, n_grid),
    }
    row["anchor_pinning"], row["frozen_slices"], row["shared_volume_points"] = (
        counterfactual_metrics(
            samples,
            dict(zip(VARIANTS, (native, pin07, origin, frozen), strict=True)),
            grid,
            n_grid,
        )
    )
    return row, observers


def load_h3(expected: Record, device: torch.device) -> Callable[[AirfoilSample], F64]:
    folder = RUN.parents[1] / "stage7_h3" / "h3_sdf_quadrature_lvl07_seed43"
    ckpt, norm, record = (
        folder / f for f in ("best_checkpoint.pt", "normalizer.json", "run_record.json")
    )
    for p, key in (
        (ckpt, "checkpoint_sha256"),
        (norm, "normalizer_sha256"),
        (record, "run_record_sha256"),
    ):
        if file_sha256_and_size(p)[0] != expected[key]:
            raise ValueError(f"Unexpected H3 input: {p}")
    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = TransolverConfig(**raw["model_config"])
    train = raw["config"]
    if (
        raw["step"],
        raw["model_config"],
        train["seed"],
        train["train_level"],
        train["fixed_fidelity"],
        train["quadrature_sdf_beta"],
        train["quadrature_sdf_delta"],
    ) != (expected["step"], expected["model_config"], 43, "07", FIDELITY, BETA, DELTA):
        raise ValueError("Unexpected H3 frozen configuration")
    model = AirfoilTransolver(cfg)
    model.load_state_dict(raw["model"], strict=True)
    return partial(
        predict_physical_fields,
        model.requires_grad_(False).eval().to(device),
        normalizer=AirfoilNormalizer.load_json(norm),
        fixed_fidelity=FIDELITY,
        device=device,
        autocast_bf16=True,
        quadrature_sdf_beta=BETA,
        quadrature_sdf_delta=DELTA,
    )


def summarize_cases(cases: Sequence[Record]) -> Record:
    result = {}
    for cohort, n in COUNTS.items():
        rows = [
            r
            for r in cases
            if r["cohort"] == cohort
            or (
                cohort == "high_aoa_unflagged"
                and r["cohort"] == "high_aoa"
                and not r["high_c_flags"]
            )
        ]
        if len(rows) != n:
            raise ValueError(f"Unexpected cohort count for {cohort}")
        stats: Record = {
            "n": n,
            "sample_ids": [r["sample_id"] for r in rows],
            "post_sdpa_rel_l2_07_vs_09": summarize(
                [r["post_sdpa_rel_l2_07_vs_09"] for r in rows]
            ),
        }
        if "force" in rows[0]:
            for key in ("force", "anchor_pinning", "frozen_slices"):
                stats[key] = summarize([r[key] for r in rows])
            stats["pressure_sign_07_vs_09"] = {}
            for model in ("h3", "s1_h3"):
                signed = [
                    r["force"][model]["pairs"]["07_vs_09"]["cd_pressure"]["signed"]
                    for r in rows
                ]
                stats["pressure_sign_07_vs_09"][model] = {
                    "positive": sum(v > 0 for v in signed),
                    "negative": sum(v < 0 for v in signed),
                    "zero": sum(v == 0 for v in signed),
                }
        if "routing" in rows[0]:
            stats["routing"] = {
                k: summarize(
                    [
                        {
                            layer: {
                                name: value
                                for name, value in fields.items()
                                if name != "kish_neff_by_head_and_slice"
                            }
                            for layer, fields in r["routing"][k]["layers"].items()
                        }
                        for r in rows
                    ]
                )
                for k in ("07", "09")
            }
            stats["case_layers_with_wake_tokens"] = {
                k: sum(
                    f["token_counts"]["S_wake"] > 0
                    for r in rows
                    for f in r["routing"][k]["layers"].values()
                )
                for k in ("07", "09")
            }
        result[cohort] = stats
    return result


def med(tree: Record, *keys: str) -> float:
    for k in keys:
        tree = tree[k]
    return tree["median"]


def table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    def line(items: Sequence[object]) -> str:
        return (
            "| "
            + " | ".join(
                "—" if x is None else f"{x:.7g}" if isinstance(x, float) else str(x)
                for x in items
            )
            + " |"
        )

    return "\n".join(
        [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows)]
    )


def report(result: Record) -> str:
    summaries = result["cohorts"]
    parts = [
        "# Stage 8A drag X-ray: frozen S1+H3 vs H3",
        "All cells are medians across physical cases unless noted. `high_aoa_unflagged` excludes the four pre-existing high-C flags. Only validation and the specified exploratory OOD cohorts were loaded; no training or download. Forces are signed as finer minus coarser before taking magnitudes. The medians of magnitudes do not add.",
        "## 1. Drag, surface arcs and polyline transport",
        table(
            (
                "Cohort",
                "n",
                "Model",
                "Mesh pair",
                "abs dCd",
                "abs dCd_p",
                "abs dCd_f",
                "signed dCd_p",
                "+ / − / 0 pressure cases (07–09)",
            ),
            [
                (
                    g,
                    summaries[g]["n"],
                    model,
                    pair,
                    *(med(t, c, "absolute") for c in LOADS[:3]),
                    med(t, "cd_pressure", "signed"),
                    " / ".join(
                        str(x)
                        for x in summaries[g]["pressure_sign_07_vs_09"][model].values()
                    )
                    if pair == "07_vs_09"
                    else None,
                )
                for g in FORCE_COHORTS
                for model, m in summaries[g]["force"].items()
                for pair, t in m["pairs"].items()
            ],
        ),
        "07–09 arc assignments for force use each native segment midpoint. The periodic arc-grid RMSE samples are grouped by the 07 segment containing each query; pressure is uncentered, and c_f is WSS/q (2D vector RMSE and wind-parallel scalar RMSE). Open-arc signed pressure loads are gauge-dependent; the closed integrated force is gauge-invariant.",
        table(
            (
                "Cohort",
                "Model",
                "Arc",
                "abs dCd_p",
                "signed dCd_p",
                "abs dCd_f",
                "Cp RMSE",
                "c_f vector RMSE",
                "c_f drag RMSE",
            ),
            [
                (
                    g,
                    model,
                    arc,
                    *(
                        med(m["arcs_07_vs_09"][arc], k)
                        for k in (
                            "abs_dCd_p",
                            "signed_dCd_p",
                            "abs_dCd_f",
                            "Cp_rmse",
                            "cf_vector_rmse",
                            "cf_drag_rmse",
                        )
                    ),
                )
                for g in FORCE_COHORTS
                for model, m in summaries[g]["force"].items()
                for arc in ARCS
            ],
        ),
        "The fixed-field geometry term holds the 09 field fixed as a function of normalized arc length (periodic interpolation onto 07 vertices). It therefore includes the effect of resampling that representation. Signed native = signed geometry + signed field; magnitude columns can cancel and do not add.",
        table(
            (
                "Cohort",
                "Model",
                "Coefficient",
                "abs native",
                "abs geometry",
                "abs field",
                "signed geometry",
                "signed field",
            ),
            [
                (
                    g,
                    model,
                    load,
                    *(
                        med(m["polyline_07_vs_09"], k, load, "absolute")
                        for k in ("native", "geometry", "field")
                    ),
                    *(
                        med(m["polyline_07_vs_09"], k, load, "signed")
                        for k in ("geometry", "field")
                    ),
                )
                for g in FORCE_COHORTS
                for model, m in summaries[g]["force"].items()
                for load in LOADS[:3]
            ],
        ),
        "## 2. Anchor pinning (S1+H3)",
        "Only the two feature anchors change. `pin_xle_to_07` leaves the 07 prediction untouched. `pin_xle_to_origin` pins both anchors on all three meshes. Surface/volume Cp are RMSE on the pinned periodic arc grid and shared native-fluid volume grid, respectively.",
        table(
            ("Cohort", "Mesh pair", "Variant", *METRICS[:-1]),
            [
                (g, pair, variant, *(med(t, k) for k in METRICS[:-1]))
                for g in FORCE_COHORTS
                for pair, p in summaries[g]["anchor_pinning"].items()
                for variant, t in p.items()
            ],
        ),
        "## 3. Frozen 07 post-SDPA and native routing (S1+H3)",
        f"07 trace and self-injection maximum absolute differences: **{result['trace_max_abs_diff']:.1f} and {result['self_injection_max_abs_diff']:.1f}**, respectively, across {len(result['cases'])} cases.",
        "L0–L11 post-SDPA outputs are replayed on recipient meshes with native assignments/deslicing and residual paths. The Stage 7E energy identity retains the cross term: E_total² = E_slice_drift² + E_remaining² + cross. This is not an orthogonality assumption. Volume rel-L2 uses the fixed native 07 anchor for 07–09 and native 09 for 00–09; the JSON also includes the finer-reference view for both pairs. Positive reduction means replay reduced the discrepancy.",
        table(
            (
                "Cohort",
                "Mesh pair",
                "Metric",
                "E_total",
                "E_slice_drift",
                "E_remaining",
                "reduction %",
                "slice squared share",
                "remaining squared share",
                "cross term",
            ),
            [
                (
                    g,
                    pair,
                    metric,
                    *(
                        med(t, k)
                        for k in (
                            "E_total",
                            "E_slice_drift",
                            "E_remaining",
                            "reduction_pct",
                            "slice_squared_share",
                            "remaining_squared_share",
                            "cross_term",
                        )
                    ),
                )
                for g in FORCE_COHORTS
                for pair, p in summaries[g]["frozen_slices"].items()
                for metric, t in p.items()
            ],
        ),
        "### Native slice drift: 07–09 relative L2",
        table(
            ("Layer", *COUNTS),
            [
                (
                    layer,
                    *(
                        med(summaries[g]["post_sdpa_rel_l2_07_vs_09"], layer)
                        for g in COUNTS
                    ),
                )
                for layer in (*(f"L{i}" for i in range(LAYERS)), "layer_mean")
            ],
        ),
        "### Native pooling and wake routing",
        "Per-head/slice Kish uses native SDF quadrature times assignment weight. Case-local dominant class is argmax pooling fraction among near-wall (S_nw), wind wake (S_wake) and remainder (S_far). Control labels are computed by mean pool fraction across six controls before argmax (Stage 7E convention). Routing is the unweighted mean assignment of wind-wake nodes; JSON also includes tilted-only routes and all per-head/slice Kish values.",
        table(
            (
                "Mesh",
                "Control-template case-layer S_wake > 0",
                *(f"{g} case-layers with S_wake > 0" for g in ROUTE_COHORTS),
            ),
            [
                (
                    k,
                    sum(
                        t["S_wake"] > 0
                        for t in result["control_template_token_counts"][k].values()
                    ),
                    *(
                        summaries[g]["case_layers_with_wake_tokens"][k]
                        for g in ROUTE_COHORTS
                    ),
                )
                for k in ("07", "09")
            ],
        ),
        table(
            (
                "Cohort",
                "Mesh",
                "Layer",
                "Kish N_eff",
                "S_nw count",
                "S_wake count",
                "S_far count",
                "Wake → S_nw %",
                "Wake → S_wake %",
                "Wake → S_far %",
                "Wake → control S_wake %",
            ),
            [
                (
                    g,
                    k,
                    layer,
                    med(t, "kish_median"),
                    *(med(t, "token_counts", c) for c in SLICE_CLASSES),
                    *(
                        100 * med(t, "case_local_routes", "wake_wind", c)
                        for c in SLICE_CLASSES
                    ),
                    100 * med(t, "control_label_routes", "wake_wind", "S_wake"),
                )
                for g in ROUTE_COHORTS
                for k, p in summaries[g]["routing"].items()
                for layer, t in p.items()
            ],
        ),
        "## Reproduction",
        f"CUDA bf16, eval/no-grad, fidelity 0.7, allocator cap 0.80; {result['provenance']['gpu']}. CUDA analysis wall time {result['provenance']['elapsed_seconds']:.1f} s before serialization/plots. Model hashes, case membership, and per-case results are in `s1_dcd_xray.json`.",
        "![Force and arc breakdown](dcd_force_arc_breakdown.png)\n\n![Counterfactuals and slices](dcd_counterfactuals_and_slices.png)",
    ]
    return "\n\n".join(parts) + "\n"


def plots(result: Record) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    co = result["cohorts"]
    models = ("h3", "s1_h3")
    colors = ("#4a6c8d", "#ca6038")
    names = ("H3", "S1+H3")
    group_names = {
        "val": "Validation",
        "high_aoa": "High AoA",
        "high_aoa_unflagged": "High AoA, unflagged",
        "controls": "Controls",
        "low_re": "Low Re",
    }

    def grouped(
        ax,
        labels: Sequence[str],
        series: Sequence[Sequence[float]],
        width: float = 0.29,
    ) -> None:
        x = np.arange(len(labels))
        for j, (name, y) in enumerate(zip(names, series, strict=True)):
            ax.bar(x + (j - 0.5) * width, y, width, label=name, color=colors[j])
        ax.set_xticks(x, labels)
        ax.grid(axis="y", alpha=0.2)

    fig, axs = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
    for i, g in enumerate(FORCE_COHORTS):
        force = co[g]["force"]
        grouped(
            axs[i, 0],
            ("Total", "Pressure", "Viscous"),
            [
                [
                    med(force[m], "pairs", "07_vs_09", load, "absolute")
                    for load in LOADS[:3]
                ]
                for m in models
            ],
        )
        grouped(
            axs[i, 1],
            ("LE", "Mid upper", "Mid lower", "TE"),
            [
                [med(force[m], "arcs_07_vs_09", arc, "signed_dCd_p") for arc in ARCS]
                for m in models
            ],
        )
        grouped(
            axs[i, 2],
            ("Native", "Geometry", "Field"),
            [
                [
                    med(force[m], "polyline_07_vs_09", term, "cd_total", "absolute")
                    for term in ("native", "geometry", "field")
                ]
                for m in models
            ],
        )
        axs[i, 0].set_ylabel(
            f"{group_names[g]} (n={co[g]['n']})\nCoefficient difference"
        )
        axs[i, 1].axhline(0, color="0.4", linewidth=0.8)
    for ax, title in zip(
        axs[0],
        (
            "Absolute drag components",
            "Signed arc pressure drag",
            "Absolute total-drag transport",
        ),
        strict=True,
    ):
        ax.set_title(title)
    axs[0, 0].legend(frameon=False)
    fig.suptitle("07 → 09 drag X-ray · case medians", fontweight="bold")
    fig.savefig(OUT / "dcd_force_arc_breakdown.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, pair in zip(axs[0], ("07_vs_09", "00_vs_09"), strict=True):
        x = np.arange(len(FORCE_COHORTS))
        labels = ("Native", "Pin to 07", "Pin to origin", "Freeze 07 slices")
        for j, label in enumerate(labels):
            y = [
                med(co[g], "anchor_pinning", pair, VARIANTS[j], "abs_dCd")
                if j < 3
                else med(co[g], "frozen_slices", pair, "abs_dCd", "E_remaining")
                for g in FORCE_COHORTS
            ]
            ax.bar(
                x + (j - 1.5) * 0.18,
                y,
                0.18,
                label=label,
                color=("#4a6c8d", "#7eaa8a", "#b5a15e", "#ca6038")[j],
            )
        ax.set_xticks(x, [group_names[g] for g in FORCE_COHORTS])
        ax.set_title(pair.replace("_vs_", " → "))
        ax.set_ylabel("Absolute total drag difference")
        ax.grid(axis="y", alpha=0.2)
    axs[0, 0].legend(frameon=False, fontsize=8)
    layers = [f"L{i}" for i in range(LAYERS)]
    for g in ("val", *ROUTE_COHORTS):
        axs[1, 0].plot(
            layers,
            [med(co[g], "post_sdpa_rel_l2_07_vs_09", k) for k in layers],
            marker="o",
            markersize=3,
            label=group_names[g],
        )
    axs[1, 0].set(title="Native post-SDPA drift (07 → 09)", ylabel="Relative L2")
    for g in ROUTE_COHORTS:
        axs[1, 1].plot(
            layers,
            [med(co[g], "routing", "07", k, "kish_median") for k in layers],
            marker="o",
            markersize=3,
            label=group_names[g],
        )
    axs[1, 1].set(title="Native 07 slice support", ylabel="Median Kish effective nodes")
    for ax in axs[1]:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(
        "S1+H3 interventions and slice diagnostics · case medians", fontweight="bold"
    )
    fig.savefig(OUT / "dcd_counterfactuals_and_slices.png", dpi=160)
    plt.close(fig)


def main() -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bf16 required; no CPU fallback")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    _, selection, receipts, linked = load_frozen()
    source = selection["inputs_sha256"]
    val_prior = read_verified(RUN / "eval_val" / "stage5_summary.json", VAL_PRIOR_PIN)
    ood_prior = read_verified(RUN / "eval_ood" / "s1_ood_summary.json", OOD_PRIOR_PIN)[
        "provenance"
    ]
    manifest = read_verified(
        ROOT / "configs" / "stage3_split_manifest.json", source["split"]
    )
    protocol = read_verified(
        ROOT / "configs" / "stage3_eval_protocol.json", source["protocol"]
    )
    val_ids, index = validation_index(manifest, val_prior)
    if set(val_ids) & receipts.keys():
        raise ValueError("Validation and exploratory OOD cohorts overlap")
    common = protocol["common_domain"]
    vol, arc = common["volume_grid"], common["surface_arc_grid"]
    if (
        any(
            common[k] != selection["protocol_grid"][k]
            for k in ("volume_grid", "surface_arc_grid")
        )
        or protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
    ):
        raise ValueError("Unexpected Metric B grids or conditioning")
    grid, _ = make_common_volume_grid(
        tuple(vol["x_bounds"]), tuple(vol["y_bounds"]), vol["nx"], vol["ny"]
    )
    h3_meta = ood_prior["frozen_models"]["h3"]
    s1, norm, s1_meta = load_s1(selection, device)
    if s1_meta != ood_prior["s1_h3"] or (
        s1.config.num_layers,
        s1.config.num_heads,
        s1.config.slice_num,
    ) != (LAYERS, 8, 256):
        raise ValueError("Unexpected S1 checkpoint/normalizer or architecture")
    h3 = load_h3(h3_meta, device)
    rows: list[Record] = []
    observations = {}
    ood = [
        c
        for c in selection["selected"]
        if c["group"] in ("approximate_control", "high_aoa", "low_re")
    ]
    jobs = [(sid, "val", None) for sid in val_ids] + [
        (
            c["sample_id"],
            "controls" if c["group"] == "approximate_control" else c["group"],
            c,
        )
        for c in ood
    ]
    for sid, cohort, case in jobs:
        if torch.cuda.mem_get_info(device)[0] < 5 * GIB:
            raise RuntimeError("Shared-GPU headroom below 5 GiB; stopped")
        levels = LEVELS if cohort in FORCE_COHORTS else ("07", "09")
        if case is None:
            samples = {
                k: _load_verified_sample(ROOT, index, sid, k, True) for k in levels
            }
            flags = []
        else:
            samples = {
                k: load_local_mesh(case, k, receipts[sid]["files"][k]) for k in levels
            }
            flags = linked[sid]["high_c_flags"]
        row, routing = run_case(
            samples,
            cohort,
            flags,
            s1,
            norm,
            h3,
            device,
            grid,
            arc["n_grid"],
            evaluator_parity=not rows,
        )
        rows.append(row)
        if routing:
            observations[sid] = routing
        print(f"{len(rows):2d}/{len(jobs)} {sid} [{cohort}] complete", flush=True)
    template_counts = finish_routing(observations, rows)
    result = {
        "provenance": {
            "models": {"h3": h3_meta, "s1_h3": s1_meta},
            "dataset_revision": selection["dataset_revision"],
            "protocol_inputs_sha256": source,
            "receipts_sha256": {str(k.relative_to(ROOT)): v for k, v in PINS.items()},
            "stage8a_val_summary_sha256": VAL_PRIOR_PIN,
            "stage8a_ood_summary_sha256": OOD_PRIOR_PIN,
            "volume_grid": vol,
            "surface_grid": arc,
            "reference_level": "07",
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
        "cohorts": summarize_cases(rows),
        "cases": rows,
        "control_template_token_counts": template_counts,
        "trace_max_abs_diff": max(r["trace_max_abs_diff"] for r in rows),
        "self_injection_max_abs_diff": max(
            r["self_injection_max_abs_diff"] for r in rows
        ),
    }
    markdown = report(result)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "s1_dcd_xray.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    (OUT / "s1_dcd_xray_summary.md").write_text(markdown, encoding="utf-8")
    plots(result)
    print(f"Wrote {OUT}; {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
