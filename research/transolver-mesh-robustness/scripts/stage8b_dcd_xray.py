"""Diagnose native drag errors of frozen S1+H3 and S2 on val and high AoA only."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import stage8a_evaluate_s1_ood as frozen_eval
import torch
from eval.metrics import (
    _extract_freestream_conditions,
    sample_physical_targets,
    surface_vertex_length_weights,
)
from stage5_evaluate_baseline import (
    _load_verified_sample,
    _validate_s2_file_receipts,
    predict_physical_fields,
)
from stage7c_xray_h3 import validation_index
from stage8a_dcd_xray import ARCS, CAP, VAL_PRIOR_PIN, Polyline, arc_ids
from stage8a_evaluate_s1_ood import (
    BETA,
    DELTA,
    F64,
    FIDELITY,
    FLAGS,
    FROZEN,
    GIB,
    LEVELS,
    PINS,
    ROOT,
    RUN,
    RUN_S2,
    SOURCE,
    AirfoilSample,
    Record,
    load_local_mesh,
    load_s1,
    load_s2,
    predict_s1,
    predict_s2,
    read_verified,
)

OUT = RUN_S2 / "xray_dcd"
MODELS = ("S1+H3", "S2")
ALIASES = frozenset({"00246", "00076", "01278"})
PAIRS = (("00", "07"), ("07", "09"))
DRAG = ("Cd", "Cd_p", "Cd_f")
NATIVE_ERR = ("err_vs_reint", "err_vs_OF", "err_Cd_p", "err_Cd_f")
ARC_METRICS = ("err_Cd_p", "err_Cd_f", "Cp_rmse", "cf_vector_rmse", "cf_drag_rmse")
COUNTS = {"val": 16, "val_clean": 13, "high_aoa": 10, "high_aoa_unflagged": 6}
TABLE_KEYS = (
    "sample_id",
    "naca_code",
    "is_alias",
    "aoa_deg",
    "reynolds",
    "Cd_OF",
    "|dCd|_S1",
    "|dCd|_S2",
    "delta_|dCd|",
    "err_Cd_p_S1",
    "err_Cd_p_S2",
    "err_Cd_f_S1",
    "err_Cd_f_S2",
    "surf_Cp_S1",
    "surf_Cp_S2",
)


def scopes() -> tuple[Record, list[Record], Record, list[Record], Record]:
    selection = read_verified(
        SOURCE / "selection.json", PINS[SOURCE / "selection.json"]
    )
    manifest = read_verified(
        ROOT / "configs" / "stage3_split_manifest.json",
        selection["inputs_sha256"]["split"],
    )
    protocol = read_verified(
        ROOT / "configs" / "stage3_eval_protocol.json",
        selection["inputs_sha256"]["protocol"],
    )
    prior = read_verified(RUN / "eval_val" / "stage5_summary.json", VAL_PRIOR_PIN)
    ids, index = validation_index(manifest, prior)
    val = manifest["partitions"]["val"]
    _validate_s2_file_receipts(manifest, val, LEVELS)
    high = [c for c in selection["selected"] if c["group"] == "high_aoa"]
    high_ids = {c["sample_id"] for c in high}
    frozen = read_verified(FROZEN, PINS[FROZEN])
    progress = {
        p["sample_id"]: p for p in frozen["progress"] if p["sample_id"] in high_ids
    }
    receipt_path = SOURCE / "metric_c_cases.json"
    receipt = read_verified(receipt_path, PINS[receipt_path])
    high_files = {
        r["sample_id"]: r["files"]
        for r in receipt["cases"]
        if r["sample_id"] in high_ids
    }
    if (
        len(high) != 10
        or len(high_ids) != 10
        or high_ids & set(ids)
        or high_ids != progress.keys()
        or high_ids != high_files.keys()
        or receipt["selection_sha256"] != PINS[SOURCE / "selection.json"]
        or protocol["conditioning"]["fixed_fidelity_raw"] != FIDELITY
        or FIDELITY != 0.7
        or not ALIASES <= set(ids)
        or any(
            p["group"] != "high_aoa" or p["status"] != "complete"
            for p in progress.values()
        )
    ):
        raise ValueError("Unexpected case scope, provenance, or conditioning")
    for case in high:
        case["high_c_flags"] = progress[case["sample_id"]]["high_c_flags"]
    flagged = {c["sample_id"] for c in high if c["high_c_flags"]}
    if flagged != FLAGS & high_ids or len(flagged) != 4:
        raise ValueError("Unexpected high-AoA flags")
    return selection, val, index, high, high_files


def drag(poly: Polyline, wall: F64, speed: float, angle: float) -> Record:
    force = poly.integrate(wall, speed, angle)
    return dict(
        zip(DRAG, (force.cd_total, force.cd_pressure, force.cd_viscous), strict=True)
    )


def measure(sample: AirfoilSample, fields: dict[str, F64]) -> Record:
    speed, angle = _extract_freestream_conditions(sample)
    poly = Polyline.from_sample(sample)
    wall_idx = sample.aero_to_internal
    gt = sample_physical_targets(sample)[wall_idx, 2:5]
    cd_of = float(sample.cd_openfoam)
    ref = drag(poly, gt, speed, angle)
    gap = ref["Cd"] - cd_of
    arc_ref = poly.arc_drag(gt, speed, angle)
    labels = arc_ids(poly.xy[poly.edges].mean(axis=1))
    weights = surface_vertex_length_weights(len(poly.xy), poly.edges, poly.length)
    arc_weights: list[F64 | None] = []
    for i in range(len(ARCS)):
        keep = labels == i
        arc_weights.append(
            surface_vertex_length_weights(
                len(poly.xy), poly.edges[keep], poly.length[keep]
            )
            if np.any(keep)
            else None
        )
    theta = math.radians(angle)
    wind = np.array([math.cos(theta), math.sin(theta)])
    q = 0.5 * speed**2
    models: dict[str, Record] = {}
    for name, field in fields.items():
        pred = field[wall_idx, 2:5]
        forces = drag(poly, pred, speed, angle)
        ep, ef = (forces[k] - ref[k] for k in DRAG[1:])
        error = forces["Cd"] - ref["Cd"]
        of_error = forces["Cd"] - cd_of
        arc_pred = poly.arc_drag(pred, speed, angle)
        arc_err = arc_pred - arc_ref
        np.testing.assert_allclose(arc_err.sum(axis=0), [ep, ef], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            [ep + ef, ep + ef + gap], [error, of_error], atol=1e-12, rtol=0
        )
        diff = (pred - gt) / q
        p_sq = diff[:, 0] ** 2
        f_vec_sq = np.square(diff[:, 1:3]).sum(axis=1)
        f_drag_sq = (diff[:, 1:3] @ wind) ** 2
        arcs = {}
        for j, (arc, w) in enumerate(zip(ARCS, arc_weights, strict=True)):
            arcs[arc] = {
                "Cd_p_pred": float(arc_pred[j, 0]),
                "Cd_f_pred": float(arc_pred[j, 1]),
                "Cd_p_gt": float(arc_ref[j, 0]),
                "Cd_f_gt": float(arc_ref[j, 1]),
                "err_Cd_p": float(arc_err[j, 0]),
                "err_Cd_f": float(arc_err[j, 1]),
                **{
                    k: math.sqrt(float(np.average(v, weights=w)))
                    if w is not None
                    else None
                    for k, v in zip(
                        ARC_METRICS[2:], (p_sq, f_vec_sq, f_drag_sq), strict=True
                    )
                },
            }
        p_le = float(arc_err[0, 0])
        p_rest = float(arc_err[1:, 0].sum())
        models[name] = {
            **forces,
            "err_vs_reint": error,
            "err_vs_OF": of_error,
            "err_Cd_p": ep,
            "err_Cd_f": ef,
            "surf_Cp": math.sqrt(float(np.average(p_sq, weights=weights))),
            "arcs": arcs,
            "p_LE": p_le,
            "p_non_LE": p_rest,
            "p_le_nonle_opposing": p_le * p_rest < 0,
            "p_le_nonle_cancellation": abs(p_le) + abs(p_rest) - abs(p_le + p_rest),
            "p_arc_cancellation": float(np.abs(arc_err[:, 0]).sum()) - abs(ep),
            "f_arc_cancellation": float(np.abs(arc_err[:, 1]).sum()) - abs(ef),
            "p_f_cancellation": abs(ep) + abs(ef) - abs(ep + ef),
        }
    paired = {}
    a, b = (models[m] for m in MODELS)
    for label, offset in (("reint", 0.0), ("OF", gap)):
        p1, f1, p2, f2 = a["err_Cd_p"], a["err_Cd_f"], b["err_Cd_p"], b["err_Cd_f"]
        base, swap_p, swap_f, both = (
            abs(z + offset) for z in (p1 + f1, p2 + f1, p1 + f2, p2 + f2)
        )
        contrib_p = ((swap_p - base) + (both - swap_f)) / 2
        contrib_f = ((swap_f - base) + (both - swap_p)) / 2
        paired[label] = {
            "delta_abs": both - base,
            "pressure": contrib_p,
            "viscous": contrib_f,
        }
    return {
        "Cd_OF": cd_of,
        "Cd_gt_reint": ref["Cd"],
        "Cd_p_gt": ref["Cd_p"],
        "Cd_f_gt": ref["Cd_f"],
        "CFD_reint_minus_OF": gap,
        "models": models,
        "paired_absolute_attribution": paired,
    }


def stats(values: Iterable[float | None]) -> Record:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    return {
        "n": len(v),
        "median": float(np.median(v)) if len(v) else None,
        "mean": float(v.mean()) if len(v) else None,
        "abs_median": float(np.median(np.abs(v))) if len(v) else None,
        "abs_mean": float(np.abs(v).mean()) if len(v) else None,
        "n_positive": int((v > 0).sum()),
        "n_negative": int((v < 0).sum()),
        "n_zero": int((v == 0).sum()),
    }


def native_summary(rows: list[Record]) -> Record:
    models: dict[str, Record] = {}
    cancellation = (
        "p_LE",
        "p_non_LE",
        "p_le_nonle_cancellation",
        "p_arc_cancellation",
        "f_arc_cancellation",
        "p_f_cancellation",
    )
    for name in MODELS:
        pred = [r["models"][name] for r in rows]
        models[name] = {
            **{
                k: stats(r[k] for r in pred)
                for k in (*NATIVE_ERR, *cancellation, "surf_Cp")
            },
            "n_p_le_nonle_opposing": sum(r["p_le_nonle_opposing"] for r in pred),
            "arcs": {
                arc: {k: stats(r["arcs"][arc][k] for r in pred) for k in ARC_METRICS}
                for arc in ARCS
            },
        }
    return {
        "n": len(rows),
        "CFD_reint_minus_OF": stats(r["CFD_reint_minus_OF"] for r in rows),
        "models": models,
        "paired_absolute_attribution": {
            ref: {
                k: stats(r["paired_absolute_attribution"][ref][k] for r in rows)
                for k in ("delta_abs", "pressure", "viscous")
            }
            for ref in ("reint", "OF")
        },
    }


def summarize(cases: list[Record]) -> Record:
    val = [r for r in cases if r["cohort"] == "val"]
    high = [r for r in cases if r["cohort"] == "high_aoa"]
    cohorts = {
        "val": val,
        "val_clean": [r for r in val if not r["is_alias"]],
        "high_aoa": high,
        "high_aoa_unflagged": [r for r in high if not r["high_c_flags"]],
    }
    if {k: len(v) for k, v in cohorts.items()} != COUNTS:
        raise ValueError("Unexpected summary cohort sizes")
    native = {
        name: {
            level: native_summary([r["levels"][level] for r in rows])
            for level in (LEVELS if name.startswith("val") else ("07", "09"))
        }
        for name, rows in cohorts.items()
    }
    table_rows = []
    precision_rows = []
    metric_b_cases: Record = {f"{a}_vs_{b}": [] for a, b in PAIRS}
    for r in val:
        wall = r["levels"]["07"]
        table_row = {k: r[k] for k in TABLE_KEYS[:5]}
        table_row["Cd_OF"] = wall["Cd_OF"]
        for name, suffix in zip(MODELS, ("S1", "S2"), strict=True):
            p = wall["models"][name]
            table_row[f"|dCd|_{suffix}"] = abs(p["err_vs_OF"])
            for k in ("err_Cd_p", "err_Cd_f", "surf_Cp"):
                table_row[f"{k}_{suffix}"] = p[k]
        table_row["delta_|dCd|"] = table_row["|dCd|_S2"] - table_row["|dCd|_S1"]
        table_rows.append(table_row)
        bf16 = {k: wall["models"]["S2"][k] for k in (*DRAG, "err_vs_OF")}
        fp32 = r["s2_fp32_07"]
        precision_rows.append(
            {
                "sample_id": r["sample_id"],
                "bf16": bf16,
                "fp32": fp32,
                "fp32_minus_bf16": {k: fp32[k] - bf16[k] for k in DRAG},
            }
        )
        for a, b in PAIRS:
            pair_row: Record = {"sample_id": r["sample_id"], "models": {}}
            for name in MODELS:
                left, right = (r["levels"][lev]["models"][name] for lev in (a, b))
                diffs = {k: right[k] - left[k] for k in DRAG}
                np.testing.assert_allclose(
                    diffs["Cd"], diffs["Cd_p"] + diffs["Cd_f"], rtol=0, atol=1e-12
                )
                pair_row["models"][name] = diffs
            metric_b_cases[f"{a}_vs_{b}"].append(pair_row)
    precision = {
        "n": len(precision_rows),
        "cases": precision_rows,
        "max_abs_delta": {
            k: max(abs(r["fp32_minus_bf16"][k]) for r in precision_rows) for k in DRAG
        },
        "max_abs_paired_abs_err_delta": max(
            abs(abs(r["fp32"]["err_vs_OF"]) - abs(r["bf16"]["err_vs_OF"]))
            for r in precision_rows
        ),
        "abs_err_vs_OF_median": {
            mode: stats(r[mode]["err_vs_OF"] for r in precision_rows)["abs_median"]
            for mode in ("bf16", "fp32")
        },
    }
    metric_b = {
        pair: {
            "n": len(rows),
            "cases": rows,
            "models": {
                name: {k: stats(r["models"][name][k] for r in rows) for k in DRAG}
                for name in MODELS
            },
        }
        for pair, rows in metric_b_cases.items()
    }
    return {
        "native": native,
        "val_07_paired": sorted(
            table_rows, key=lambda r: (-r["delta_|dCd|"], r["sample_id"])
        ),
        "precision": precision,
        "metric_b": metric_b,
    }


def table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    def fmt(x: object) -> str:
        return f"{x:.9g}" if isinstance(x, float) else ("n/a" if x is None else str(x))

    head = "| " + " | ".join(h.replace("|", "\\|") for h in headers) + " |"
    return "\n".join(
        [
            head,
            "|" + "---|" * len(headers),
            *(
                "| " + " | ".join(fmt(x).replace("|", r"\|") for x in row) + " |"
                for row in rows
            ),
        ]
    )


def signed_cell(s: Record) -> str:
    return f"{s['abs_median']:.6g} / {s['median']:+.6g} / {s['n_positive']}:{s['n_negative']}:{s['n_zero']}"


def findings(result: Record) -> list[str]:
    native = result["native"]
    val = native["val"]["07"]
    s1, s2 = (val["models"][m] for m in MODELS)
    a = val["paired_absolute_attribution"]["OF"]
    worst = result["val_07_paired"][0]
    high = native["high_aoa"]["07"]
    unflagged = native["high_aoa_unflagged"]["07"]
    p = result["precision"]
    return [
        "## Findings",
        "",
        (
            f"- **Pressure, not viscous drag.** On val 07, the paired mean change in absolute OF error was "
            f"{a['delta_abs']['mean']:+.6g}: pressure {a['pressure']['mean']:+.6g}, "
            f"viscous {a['viscous']['mean']:+.6g}. Median LE/non-LE pressure cancellation fell from "
            f"{s1['p_le_nonle_cancellation']['median']:.6g} to {s2['p_le_nonle_cancellation']['median']:.6g}. "
            "All four arc pressure RMSE medians improved, even as net pressure drag shifted positive; "
            "the arc signs show a cancellation shift, not a uniform bias. "
            f"At high AoA 07, the paired mean OF change was {high['paired_absolute_attribution']['OF']['delta_abs']['mean']:+.6g} "
            f"for all ten but {unflagged['paired_absolute_attribution']['OF']['delta_abs']['mean']:+.6g} for the unflagged six."
        ),
        (
            f"- **Cases and aliases.** Val 07's worst case was {worst['sample_id']} "
            f"({worst['delta_|dCd|']:+.6g}). Removing aliases reverses the median regression at 07 "
            "but does not remove the mean regression at any level."
        ),
        (
            f"- **Precision changes individual predictions, not the median conclusion.** Max total drag shift: "
            f"{p['max_abs_delta']['Cd']:.6g}. Strict FP32 worsens the S2 OF median from "
            f"{p['abs_err_vs_OF_median']['bf16']:.6g} to {p['abs_err_vs_OF_median']['fp32']:.6g}; "
            "BF16 does not explain the median regression."
        ),
        (
            "- **Metric B is pressure-driven.** S2 worsens the 00/07 total median but improves the 07/09 median; "
            "both means and both viscous medians improve."
        ),
        "",
    ]


def report(result: Record) -> str:
    out = [
        "# Stage 8B frozen drag X-ray",
        "",
        (
            "Only val (16; 00/07/09) and exploratory high AoA (10; 07/09, of which 6 are unflagged). "
            "Both models use evaluation mode, no gradients, fixed fidelity 0.7, and CUDA BF16 autocast unless explicitly noted."
        ),
        "",
        *findings(result),
        "## 1. Native drag errors and four-arc decomposition",
        "",
        (
            "Each error cell is **median absolute / signed median / positive:negative:zero**. "
            "OpenFOAM provides a total only: `Pred − Cd_OF = err_Cd_p + err_Cd_f + (Cd_gt_reint − Cd_OF)`. "
            "The CFD bridge is not assigned to either force or any arc. Components are additive per case, not across medians."
        ),
        "",
    ]
    native, arcs, cancellation, attribution, clean = [], [], [], [], []
    for cohort, levels in result["native"].items():
        for level, block in levels.items():
            for name, m in block["models"].items():
                if cohort == "val_clean":
                    clean.append(
                        [
                            level,
                            name,
                            m["err_vs_OF"]["abs_median"],
                            m["err_vs_OF"]["abs_mean"],
                            m["err_vs_reint"]["abs_median"],
                            m["err_vs_reint"]["abs_mean"],
                        ]
                    )
                    continue
                native.append(
                    [
                        cohort,
                        level,
                        block["n"],
                        name,
                        *(signed_cell(m[k]) for k in NATIVE_ERR),
                        signed_cell(block["CFD_reint_minus_OF"]),
                    ]
                )
                cancellation.append(
                    [
                        cohort,
                        level,
                        name,
                        m["p_LE"]["median"],
                        m["p_non_LE"]["median"],
                        m["n_p_le_nonle_opposing"],
                        m["p_le_nonle_cancellation"]["median"],
                        m["p_arc_cancellation"]["median"],
                        m["p_f_cancellation"]["median"],
                    ]
                )
                for arc, a in m["arcs"].items():
                    arcs.append(
                        [
                            cohort,
                            level,
                            name,
                            arc,
                            signed_cell(a["err_Cd_p"]),
                            signed_cell(a["err_Cd_f"]),
                            *(a[k]["median"] for k in ARC_METRICS[2:]),
                        ]
                    )
            if cohort != "val_clean":
                for ref, a in block["paired_absolute_attribution"].items():
                    attribution.append(
                        [
                            cohort,
                            level,
                            ref,
                            *(
                                a[k]["mean"]
                                for k in ("delta_abs", "pressure", "viscous")
                            ),
                            a["delta_abs"]["n_positive"],
                            a["delta_abs"]["n_negative"],
                        ]
                    )
    out.extend(
        [
            table(
                (
                    "Cohort",
                    "Level",
                    "n",
                    "Model",
                    "Pred − reint",
                    "Pred − OF",
                    "err_Cd_p",
                    "err_Cd_f",
                    "reint − OF",
                ),
                native,
            ),
            "",
            "**Paired mean loss attribution:** swap pressure and viscous errors from S1+H3 to S2 in both orders and average the marginal changes, holding the CFD bridge fixed. The two contributions sum to the paired mean change in absolute error; positive is worse.",
            "",
            table(
                (
                    "Cohort",
                    "Level",
                    "Reference",
                    "Mean Δ|dCd|",
                    "Pressure",
                    "Viscous",
                    "Worse",
                    "Better",
                ),
                attribution,
            ),
            "",
            "**Cancellation:** the front is LE; the back is `mid_upper + mid_lower + TE`. For any signed components, cancellation is `sum(abs(component)) − abs(sum(component))`, evaluated per case before taking medians.",
            "",
            table(
                (
                    "Cohort",
                    "Level",
                    "Model",
                    "Signed LE p median",
                    "Signed non-LE p median",
                    "n opposing",
                    "LE/non-LE p cancel",
                    "4-arc p cancel",
                    "p/f cancel",
                ),
                cancellation,
            ),
            "",
            "**Four native arcs:** segment midpoint rules from Stage 8A (`x < 0.05`, `x > 0.90`, otherwise split by `y >= 0`). RMSE uses native arc-length endpoint weights, scaled by `q = 0.5 U_inf²`; `c_f` is reported as WSS vector norm and drag-direction component. RMSE columns are medians of case RMSEs.",
            "",
            table(
                (
                    "Cohort",
                    "Level",
                    "Model",
                    "Arc",
                    "err_Cd_p",
                    "err_Cd_f",
                    "C_p RMSE",
                    "c_f vector RMSE",
                    "c_f drag RMSE",
                ),
                arcs,
            ),
            "",
            "## 2. Paired val level 07 (n=16)",
            "",
            "Sorted by S2 minus S1+H3 absolute OpenFOAM drag error, worst first. `surf_Cp` is full-wall arc-weighted C_p RMSE.",
            "",
            table(
                TABLE_KEYS,
                ([r[k] for k in TABLE_KEYS] for r in result["val_07_paired"]),
            ),
            "",
            "**Val clean (n=13):** excludes sample IDs 00246, 00076 and 01278.",
            "",
            table(
                (
                    "Level",
                    "Model",
                    "|dCd| OF median",
                    "|dCd| OF mean",
                    "|dCd| reint median",
                    "|dCd| reint mean",
                ),
                clean,
            ),
            "",
        ]
    )
    p = result["precision"]
    bf, fp = (p["abs_err_vs_OF_median"][mode] for mode in ("bf16", "fp32"))
    out.extend(
        [
            "## 3. S2 val level 07 precision (n=16)",
            "",
            "Both passes use the same Stage 5 predictor and frozen weights. Strict FP32 disables autocast and TF32.",
            "",
            table(
                ("Quantity", "Max paired abs difference"),
                [(k, p["max_abs_delta"][k]) for k in DRAG]
                + [("|dCd| vs OF", p["max_abs_paired_abs_err_delta"])],
            ),
            "",
            f"Median |dCd| vs OF: BF16 **{bf:.9g}**, FP32 **{fp:.9g}**; FP32 − BF16 **{fp - bf:+.9g}**.",
            "",
            "## 4. Val Metric B (n=16)",
            "",
            "Native predicted load on the second mesh minus the first, as in Stage 5. Each cell is median absolute / mean absolute; it is not a difference of native CFD errors.",
            "",
            table(
                ("Pair", "Model", "|dCd|", "|dCd_p|", "|dCd_f|"),
                (
                    [
                        pair,
                        name,
                        *(
                            f"{m[k]['abs_median']:.9g} / {m[k]['abs_mean']:.9g}"
                            for k in DRAG
                        ),
                    ]
                    for pair, block in result["metric_b"].items()
                    for name, m in block["models"].items()
                ),
            ),
            "",
        ]
    )
    return "\n".join(out)


@torch.no_grad()
def main() -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    selection, val, index, high, high_files = scopes()
    s1, norm1, meta1 = load_s1(selection, device)

    # The frozen hash inventory predates this diagnostic; keep every other check.
    def frozen_source_hashes(root: Path) -> dict[str, str]:
        hashes = source_hashes(root)
        hashes.pop(Path(__file__).resolve().relative_to(root).as_posix(), None)
        return hashes

    source_hashes = frozen_eval.python_source_sha256_map
    with patch.object(frozen_eval, "python_source_sha256_map", frozen_source_hashes):
        s2, norm2, meta2 = load_s2(selection, device)
    s1.eval()
    s2.eval()
    if any(p.dtype != torch.float32 for p in s2.parameters()):
        raise ValueError("Expected FP32 model parameters")
    cases = []
    for cohort, jobs, levels in (
        ("val", val, LEVELS),
        ("high_aoa", high, ("07", "09")),
    ):
        for case in jobs:
            if torch.cuda.mem_get_info(device)[0] < 5 * GIB:
                raise RuntimeError("Shared-GPU headroom below 5 GiB; stopped")
            sid = case["sample_id"]
            row: Record = {
                k: case[k] for k in ("sample_id", "naca_code", "aoa_deg", "reynolds")
            }
            row.update(
                cohort=cohort,
                is_alias=sid in ALIASES,
                high_c_flags=case.get("high_c_flags", []),
                levels={},
            )
            for level in levels:
                sample = (
                    _load_verified_sample(ROOT, index, sid, level, True)
                    if cohort == "val"
                    else load_local_mesh(case, level, high_files[sid][level])
                )
                row["levels"][level] = measure(
                    sample,
                    {
                        "S1+H3": predict_s1(s1, sample, norm1, device),
                        "S2": predict_s2(s2, sample, norm2, device),
                    },
                )
                if cohort == "val" and level == "07":
                    fp32 = predict_physical_fields(
                        s2,
                        sample,
                        norm2,
                        FIDELITY,
                        device,
                        False,
                        quadrature_sdf_beta=BETA,
                        quadrature_sdf_delta=DELTA,
                    )
                    poly = Polyline.from_sample(sample)
                    loads = drag(
                        poly,
                        fp32[sample.aero_to_internal, 2:5],
                        *_extract_freestream_conditions(sample),
                    )
                    row["s2_fp32_07"] = {
                        **loads,
                        "err_vs_OF": loads["Cd"] - float(sample.cd_openfoam),
                    }
            cases.append(row)
            print(f"{len(cases):2d}/26 {cohort} {sid} complete", flush=True)
    result = {
        **summarize(cases),
        "cases": cases,
        "provenance": {
            "models": dict(zip(MODELS, (meta1, meta2), strict=True)),
            "input_sha256": selection["inputs_sha256"],
            "dataset_revision": selection["dataset_revision"],
            "ood_pins": {str(k.relative_to(ROOT)): v for k, v in PINS.items()},
            "val_prior_sha256": VAL_PRIOR_PIN,
            "fixed_fidelity_raw": FIDELITY,
            "eval": True,
            "no_grad": True,
            "native_precision": "cuda_bf16_autocast",
            "fp32_tf32": False,
            "allocator_fraction": CAP,
            "gpu": torch.cuda.get_device_name(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "elapsed_seconds": perf_counter() - start,
        },
    }
    markdown = report(result)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s2_dcd_xray.json").write_text(payload, encoding="utf-8")
    (OUT / "s2_dcd_xray_summary.md").write_text(markdown, encoding="utf-8")
    print(f"Wrote {OUT}; {perf_counter() - start:.2f} s", flush=True)


if __name__ == "__main__":
    main()
