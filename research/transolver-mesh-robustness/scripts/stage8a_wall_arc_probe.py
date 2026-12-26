"""Probe wall quadrature on frozen Stage 8A S1+H3 (validation and high AoA only)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import stage8a_dcd_xray as xray
import torch
from eval.metrics import (
    _extract_freestream_conditions,
    evaluate_native_accuracy,
    surface_vertex_length_weights,
)
from numpy.typing import NDArray
from physics.quadrature import sdf_compensated_area_weights
from stage8a_evaluate_s1_ood import (
    BETA,
    DELTA,
    F64,
    FIDELITY,
    FROZEN,
    GIB,
    LEVELS,
    PAIRS,
    PINS,
    RUN,
    SOURCE,
    AirfoilSample,
    AirfoilTransolver,
    Record,
    SE2FeatureNormalizer,
    c_flags,
    load_local_mesh,
    load_s1,
    predict_s1,
    read_verified,
)
from torch import Tensor

FIXED_SHARE = 0.0085
VARIANTS = ("native", "wall_ds_match_07", "wall_ds_fixed_const", "zero_wall_weight")
COHORTS = {"val": 16, "high_aoa": 10, "high_aoa_unflagged": 6}
METRIC_B = (
    "abs_dCd",
    "abs_dCd_p",
    "signed_dCd_p",
    "abs_dCl",
    "surf_Cp",
    "vol_Cp",
    "volume_rel_l2",
)
METRIC_A = ("abs_err_cd_vs_of", "surf_Cp")
REPORT_LAYERS = ("L0", "L6", "L8", "L9", "L10", "L11", "layer_mean")
E024_DRAG = {
    "val": (0.0008201611774027876, 0.0027441164271403704),
    "high_aoa": (0.0052343023454801945, 0.013440977114370064),
    "high_aoa_unflagged": (0.005398800295815383, 0.014808311204251782),
}
S1_HASHES = {
    "best_checkpoint.pt": "7590647e9c3eafa5af1782320ad42c256dcc4bb181efeed928746f007570d753",
    "se2_normalizer.json": "73615570e2a4ab0aa21df26f2a73f3adbf4717876261c9310117a0e5d37acd0e",
    "run_record.json": "4b29a007ff76ee9346664fa41bd4b63d44b526ff668cdee995c327fb928794f6",
}


def normalize(weights: F64) -> F64:
    total = float(weights.sum())
    if (
        not np.isfinite(weights).all()
        or (weights < 0).any()
        or not math.isfinite(total)
        or total <= 0
    ):
        raise ValueError(
            "Quadrature weights must be finite, nonnegative and have positive total mass"
        )
    return weights / total


@dataclass(frozen=True, slots=True)
class MeshMeasure:
    native: F64
    ds: F64
    interior: NDArray[np.bool_]
    wall_share: float

    @classmethod
    def from_sample(cls, sample: AirfoilSample) -> MeshMeasure:
        on_surface = sample.on_surface.reshape(-1)
        wall = on_surface == 1
        interior = on_surface == 0
        ids = sample.aero_to_internal
        if (
            on_surface.size != len(sample.coords)
            or not np.all(wall | interior)
            or not np.array_equal(np.sort(ids), np.flatnonzero(wall))
        ):
            raise ValueError(
                f"Wall flag / aero_to_internal mismatch: {sample.sample_id}/{sample.fidelity_id}"
            )
        native = normalize(
            sdf_compensated_area_weights(
                sample.coords, sample.connectivity, sample.sdf, beta=BETA, delta=DELTA
            )
        )
        ds = np.zeros_like(native)
        ds[ids] = normalize(
            surface_vertex_length_weights(
                len(ids), sample.aero_line_connectivity, sample.aero_line_length
            )
        )
        return cls(native, ds, interior, float(native[wall].sum()))

    def with_wall_share(self, share: float) -> F64:
        weights = share * self.ds
        weights[self.interior] = (1.0 - share) * normalize(self.native[self.interior])
        weights = normalize(weights)
        if not math.isclose(
            float(weights[~self.interior].sum()), share, rel_tol=0.0, abs_tol=1e-15
        ):
            raise ArithmeticError("Reweighted wall mass does not match its target")
        return weights


def metric_b(
    samples: dict[str, AirfoilSample],
    predictions: dict[str, dict[str, F64]],
    grid: F64,
    arc_points: int,
    q: float,
) -> tuple[Record, dict[str, int]]:
    # The X-ray batch helper uses its own four labels for the channel slots.
    slots = dict(zip(xray.VARIANTS, (predictions[v] for v in VARIANTS), strict=True))
    data, supports = xray.metric_inputs(samples, slots, grid, arc_points)
    result: Record = {v: {} for v in VARIANTS}
    counts = {}
    for a, b in PAIRS:
        pair = f"{a}_vs_{b}"
        shared = supports[a] & supports[b]
        counts[pair] = int(shared.sum())
        if not counts[pair]:
            raise ValueError(f"Missing shared volume support on {pair}")
        fa, sa, va = data[a]
        fb, sb, vb = data[b]
        for i, variant in enumerate(VARIANTS):
            forces = fb[i] - fa[i]  # LOADS order: Cd, Cd_p, Cd_f, Cl
            finer = vb[i, shared]
            dvol = finer - va[i, shared]
            # E024's Metric B reference is the finer mesh (not the replay denominator).
            rel_l2 = xray.error_components(dvol, dvol, finer, finer)[
                "metric_b_native_finer_ref"
            ]
            result[variant][pair] = dict(
                zip(
                    METRIC_B,
                    (
                        abs(float(forces[0])),
                        abs(float(forces[1])),
                        float(forces[1]),
                        abs(float(forces[3])),
                        xray.rmse((sb[i] - sa[i]) / q),
                        xray.rmse(dvol[:, 2] / q),
                        rel_l2,
                    ),
                    strict=True,
                )
            )
    return result, counts


def run_case(
    samples: dict[str, AirfoilSample],
    model: AirfoilTransolver,
    norm: SE2FeatureNormalizer,
    device: torch.device,
    grid: F64,
    arc_points: int,
    *,
    compare_evaluator: bool,
) -> Record:
    ref = samples["07"]
    speed, angle = _extract_freestream_conditions(ref)
    for sample in samples.values():
        xray.verify_conditions(sample, speed, angle)
    q = 0.5 * speed**2
    measures = {k: MeshMeasure.from_sample(s) for k, s in samples.items()}
    shares = {k: m.wall_share for k, m in measures.items()}
    predictions: dict[str, dict[str, F64]] = {v: {} for v in VARIANTS}
    traces: dict[str, dict[str, dict[int, Tensor]]] = {v: {} for v in VARIANTS}
    for k, sample in samples.items():
        measure = measures[k]
        native_input = xray.S1Input.from_sample(sample, device)
        features = native_input.features(sample, norm)
        for variant, share in zip(
            VARIANTS,
            (None, None if k == "07" else shares["07"], FIXED_SHARE, 0.0),
            strict=True,
        ):
            if k == "07" and variant == "wall_ds_match_07":
                predictions[variant][k] = predictions["native"][k]
                traces[variant][k] = traces["native"][k]
                continue
            probe = (
                native_input
                if share is None
                else replace(
                    native_input,
                    weights=torch.from_numpy(
                        measure.with_wall_share(share).astype(np.float32)
                    )
                    .unsqueeze(0)
                    .to(device),
                )
            )
            if k in ("07", "09"):
                with xray.trace_attention(model) as trace:
                    prediction = probe.predict(model, norm, features)
                traces[variant][k] = trace
            else:
                prediction = probe.predict(model, norm, features)
            predictions[variant][k] = prediction
        if compare_evaluator:
            xray.assert_parity(
                predict_s1(model, sample, norm, device),
                predictions["native"][k],
                f"{sample.sample_id}/{k}",
            )

    pair_metrics, counts = metric_b(samples, predictions, grid, arc_points, q)
    native_a: Record = {}
    for v in ("native", "wall_ds_fixed_const", "zero_wall_weight"):
        accuracy = evaluate_native_accuracy(ref, predictions[v]["07"])
        native_a[v] = {
            "abs_err_cd_vs_of": accuracy["abs_err_cd_vs_of"],
            "surf_Cp": accuracy["surface_weighted_rmse_p"] / q,
        }
    native_a["wall_ds_match_07"] = native_a["native"]
    return {
        "f_wall": shares,
        "shared_volume_points": counts,
        "variants": {
            v: {
                "metric_b": pair_metrics[v],
                "post_sdpa_rel_l2_07_vs_09": xray.post_sdpa_drift(
                    traces[v]["07"], traces[v]["09"]
                ),
                "metric_a_07": native_a[v],
            }
            for v in VARIANTS
        },
    }


def case_median(rows: list[Record], *keys: str) -> float:
    def value(row: Record) -> float:
        for key in keys[:-1]:
            row = row[key]
        return float(row[keys[-1]])

    return float(np.median([value(r) for r in rows]))


def cohort_medians(cases: list[Record]) -> Record:
    result: Record = {}
    for cohort, n in COHORTS.items():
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
            raise ValueError(f"Expected {n} cases for {cohort}")

        result[cohort] = {
            "n": n,
            "sample_ids": [r["sample_id"] for r in rows],
            "f_wall": {k: case_median(rows, "f_wall", k) for k in LEVELS},
            "variants": {
                v: {
                    "metric_b": {
                        pair: {
                            m: case_median(rows, "variants", v, "metric_b", pair, m)
                            for m in METRIC_B
                        }
                        for pair in (f"{a}_vs_{b}" for a, b in PAIRS)
                    },
                    "post_sdpa_rel_l2_07_vs_09": {
                        k: case_median(
                            rows, "variants", v, "post_sdpa_rel_l2_07_vs_09", k
                        )
                        for k in (*(f"L{i}" for i in range(xray.LAYERS)), "layer_mean")
                    },
                    "metric_a_07": {
                        m: case_median(rows, "variants", v, "metric_a_07", m)
                        for m in METRIC_A
                    },
                }
                for v in VARIANTS
            },
        }
    return result


def report(result: Record) -> str:
    cohorts = result["cohorts"]
    parts = [
        "# Stage 8A wall arc quadrature probe",
        "Frozen S1+H3; only validation and exploratory high AoA meshes (00, 07, 09). The unflagged subset is part of high AoA. All values are case medians. Only pooling quadrature changes; wall nodes remain in every forward and force integral.",
        f"CUDA bf16, eval/no-grad, fidelity {FIDELITY}, allocator cap {xray.CAP:.2f}. Run time {result['provenance']['elapsed_seconds']:.2f} s. Native drag matched the E024 case medians exactly for both pairs (val 0.000820, high AoA 0.005234 on 07 vs 09, rounded).",
        "## Native wall weight share",
        xray.table(
            ("Cohort", "n", *LEVELS),
            [
                (g, s["n"], *(s["f_wall"][k] for k in LEVELS))
                for g, s in cohorts.items()
            ],
        ),
    ]
    for a, b in PAIRS:
        pair = f"{a}_vs_{b}"
        parts.extend(
            (
                f"## Metric B: {pair}",
                "Signed pressure drag is finer minus coarser. Cp is common-grid RMSE; volume relative L2 uses the finer mesh on shared support.",
                xray.table(
                    ("Cohort", "Variant", *METRIC_B),
                    [
                        (g, v, *(d["metric_b"][pair][m] for m in METRIC_B))
                        for g, s in cohorts.items()
                        for v, d in s["variants"].items()
                    ],
                ),
            )
        )
    parts.extend(
        (
            "## Post-SDPA slice drift: 07_vs_09",
            "Relative L2 against the 07 trace; `layer_mean` averages all 12 layers per case before the cohort median.",
            xray.table(
                ("Cohort", "Variant", *REPORT_LAYERS),
                [
                    (g, v, *(d["post_sdpa_rel_l2_07_vs_09"][k] for k in REPORT_LAYERS))
                    for g, s in cohorts.items()
                    for v, d in s["variants"].items()
                ],
            ),
            "## Metric A: native-mesh 07 accuracy",
            "`surf_Cp` is arc-length-weighted pressure RMSE divided by dynamic pressure. `wall_ds_match_07` reuses the native 07 prediction exactly.",
            xray.table(
                ("Cohort", "Variant", *METRIC_A),
                [
                    (g, v, *(d["metric_a_07"][k] for k in METRIC_A))
                    for g, s in cohorts.items()
                    for v, d in s["variants"].items()
                ],
            ),
        )
    )
    return "\n\n".join(parts) + "\n"


def main() -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bf16 required; no CPU fallback")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(xray.CAP, device)
    torch.cuda.reset_peak_memory_stats(device)

    receipt_path = SOURCE / "metric_c_cases.json"
    selection_path = SOURCE / "selection.json"
    selection = read_verified(selection_path, PINS[selection_path])
    receipt = read_verified(receipt_path, PINS[receipt_path])
    if receipt["selection_sha256"] != PINS[selection_path]:
        raise ValueError("Mesh receipts are not for the pinned selection")
    frozen = read_verified(FROZEN, PINS[FROZEN])
    flags = {
        r["sample_id"]: r["high_c_flags"]
        for r in frozen["progress"]
        if r["group"] == "high_aoa" and r["status"] == "complete"
    }
    high = {
        c["sample_id"]: c for c in selection["selected"] if c["group"] == "high_aoa"
    }
    receipts = {r["sample_id"]: r for r in receipt["cases"] if r["sample_id"] in high}
    if (
        len(high) != COHORTS["high_aoa"]
        or high.keys() != flags.keys()
        or high.keys() != receipts.keys()
        or sum(not f for f in flags.values()) != COHORTS["high_aoa_unflagged"]
        or any(flags[sid] != c_flags(r["metrics"]) for sid, r in receipts.items())
    ):
        raise ValueError("Unexpected high-AoA coverage or high-C flags")

    hashes = selection["inputs_sha256"]
    val = read_verified(RUN / "eval_val" / "stage5_summary.json", xray.VAL_PRIOR_PIN)
    manifest = read_verified(
        xray.ROOT / "configs" / "stage3_split_manifest.json", hashes["split"]
    )
    protocol = read_verified(
        xray.ROOT / "configs" / "stage3_eval_protocol.json", hashes["protocol"]
    )
    val_ids, index = xray.validation_index(manifest, val)
    test_ids = {str(r["sample_id"]) for r in manifest["partitions"]["test"]}
    if set(val_ids) & high.keys() or test_ids.intersection([*val_ids, *high]):
        raise ValueError(
            "Probe cohorts overlap each other or the excluded test partition"
        )
    common = protocol["common_domain"]
    if (
        protocol["conditioning"]["fixed_fidelity_raw"] != 0.7
        or FIDELITY != 0.7
        or any(
            common[k] != selection["protocol_grid"][k]
            for k in ("volume_grid", "surface_arc_grid")
        )
    ):
        raise ValueError("Unexpected Metric B grids or fidelity")
    vol = common["volume_grid"]
    grid, _ = xray.make_common_volume_grid(
        tuple(vol["x_bounds"]), tuple(vol["y_bounds"]), vol["nx"], vol["ny"]
    )
    model, norm, model_meta = load_s1(selection, device)
    if model_meta["sha256"] != S1_HASHES or model.config.num_layers != xray.LAYERS:
        raise ValueError("Checkpoint or normalizer differs from the E024 S1+H3 run")

    cases: list[Record] = []
    jobs = [(sid, "val") for sid in val_ids] + [(sid, "high_aoa") for sid in high]
    for sid, cohort in jobs:
        if torch.cuda.mem_get_info(device)[0] < 5 * GIB:
            raise RuntimeError("Shared-GPU headroom below 5 GiB; stopped")
        if cohort == "val":
            samples = {
                k: xray._load_verified_sample(xray.ROOT, index, sid, k, True)
                for k in LEVELS
            }
        else:
            samples = {
                k: load_local_mesh(high[sid], k, receipts[sid]["files"][k])
                for k in LEVELS
            }
        row = run_case(
            samples,
            model,
            norm,
            device,
            grid,
            common["surface_arc_grid"]["n_grid"],
            compare_evaluator=not cases,
        )
        cases.append(
            {
                "sample_id": sid,
                "cohort": cohort,
                "high_c_flags": flags.get(sid, []),
                **row,
            }
        )
        print(f"{len(cases):2d}/{len(jobs)} {sid} [{cohort}] complete", flush=True)

    cohorts = cohort_medians(cases)
    for g, expected in E024_DRAG.items():
        native_b = cohorts[g]["variants"]["native"]["metric_b"]
        actual = tuple(native_b[f"{a}_vs_{b}"]["abs_dCd"] for a, b in PAIRS)
        if actual != expected:
            raise ValueError(
                f"{g}: E024 native drag parity failed: got {actual}, expected {expected}"
            )
    elapsed = perf_counter() - start
    result = {
        "provenance": {
            "model": model_meta,
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "autocast": "bf16",
            "cuda_allocator_fraction": xray.CAP,
            "fidelity_raw": FIDELITY,
            "elapsed_seconds": elapsed,
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "levels": LEVELS,
            "fixed_wall_share": FIXED_SHARE,
            "manifest_protocol_sha256": hashes,
            "e024_native_abs_dCd_exact_parity": True,
        },
        "cohorts": cohorts,
        "cases": cases,
    }
    out: Path = xray.OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / "wall_arc_probe.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (out / "wall_arc_probe_summary.md").write_text(report(result), encoding="utf-8")
    print(
        f"Native E024 drag parity: exact. CUDA probe complete in {elapsed:.2f} s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
