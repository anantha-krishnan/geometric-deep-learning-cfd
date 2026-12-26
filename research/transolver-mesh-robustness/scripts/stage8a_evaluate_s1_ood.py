"""Screen frozen S1+H3 on the 33 pinned, local exploratory OOD cases only."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval.metrics import _extract_freestream_conditions
from evaluate_exploratory_ood import c_flags, nondimensional_rmse, nonfinite_as_null
from physics.quadrature import sdf_compensated_area_weights
from stage5_evaluate_baseline import (
    AirfoilSample,
    AirfoilTransolver,
    SE2FeatureNormalizer,
    TransolverConfig,
    build_se2_features,
    compare_pair_on_common_domain,
    evaluate_native_accuracy,
    file_sha256_and_size,
    load_airfoil_hdf5,
    make_common_volume_grid,
    predict_physical_fields,
)

Record = dict[str, Any]
F64 = NDArray[np.float64]
ARTIFACTS = ROOT / "artifacts"
SOURCE = ARTIFACTS / "exploratory_cfd_v1"
FROZEN = ARTIFACTS / "exploratory_ood_seed43_v1_continuation" / "summary.json"
RUN = ARTIFACTS / "stage8_s1" / "s1_se2_h3_lvl07_seed43"
MODELS = ("baseline", "h3", "s1_h3")
LEVELS = ("00", "07", "09")
PAIRS = (("07", "09"), ("00", "09"))
FIDELITY = 0.7
BETA, DELTA = 1.0, 1e-4
GIB = 1024**3
PINS = {
    FROZEN: "c640bf41c637ebb0b07a98e2506e23922ff3217e6d135877ae6869475738d5d6",
    SOURCE
    / "selection.json": "05751cb51b510365a2f962825af892f3ffb58d2d65d536202a185bf851d03b9f",
    SOURCE
    / "metric_c_cases.json": "ec57b861b606b006cf4b5981fc360ed14924eca53550df820705936636e5c8ff",
}
COHORTS = {
    "controls": ("approximate_control", 6, False),
    "high_aoa all": ("high_aoa", 10, False),
    "high_aoa unflg": ("high_aoa", 6, True),
    "high_re": ("high_re", 5, False),
    "low_re": ("low_re", 4, False),
    "thick all": ("thick", 8, False),
    "thick unflg": ("thick", 6, True),
}
FLAGS = {"00919", "01867", "00478", "01723", "00085", "00652"}
CHANNELS = {
    "vol u_x": ("volume_ux", 1),
    "vol u_y": ("volume_uy", 1),
    "vol p (C_p)": ("volume_p", 2),
    "surf p (C_p)": ("surface_p", 2),
    "wss_x (c_f)": ("surface_wss_x", 2),
    "wss_y (c_f)": ("surface_wss_y", 2),
}
FIELDS = {label: f"nd_rmse_{field}" for label, (field, _) in CHANNELS.items()}
A_KEYS = {**FIELDS, "|dCd|": "abs_err_cd_vs_of", "|dCl|": "abs_err_cl_vs_of"}
B_KEYS = {
    **{label: key for label, key in FIELDS.items() if label != "wss_y (c_f)"},
    "|dCd|": "abs_diff_cd",
    "|dCl|": "abs_diff_cl",
}
METRICS = {"A": A_KEYS, "B": B_KEYS}


def read_verified(path: Path, digest: str) -> Record:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256: {path}")
    return json.loads(raw)


def load_frozen() -> tuple[Record, Record, Record, dict[str, Record]]:
    frozen, selection, receipt = (
        read_verified(path, pin) for path, pin in PINS.items()
    )
    selected = selection["selected"]
    progress = frozen["progress"]
    ids = [case["sample_id"] for case in selected]
    if (
        len(ids) != 33
        or len(set(ids)) != 33
        or ids != [p["sample_id"] for p in progress]
        or frozen["status_counts"] != {"complete": 33}
        or {p["sample_id"] for p in progress if p["high_c_flags"]} != FLAGS
        or Counter(case["group"] for case in selected) != selection["selected_counts"]
        or receipt["selection_sha256"] != PINS[SOURCE / "selection.json"]
    ):
        raise ValueError("Unexpected exploratory cohort, coverage, or flags")
    receipts = {r["sample_id"]: r for r in receipt["cases"]}
    if set(receipts) != set(ids):
        raise ValueError("Receipt IDs differ from the pinned selection")
    linked = {}
    allowed = {FROZEN.parent, ARTIFACTS / "exploratory_ood_seed43_v1"}
    for case, status in zip(selected, progress, strict=True):
        sid = case["sample_id"]
        path = Path(status["result_path"]).resolve()
        cfd = receipts[sid]["metrics"]
        if (
            not sid.isascii()
            or not sid.isdecimal()
            or len(sid) != 5
            or path.name != f"{sid}.json"
            or path.parent.name != "cases"
            or path.parent.parent not in allowed
            or status["group"] != case["group"]
            or status["status"] != "complete"
            or set(status["levels_completed"]) != set(LEVELS)
            or set(status["pairs_completed"]) != {"00_vs_07", "07_vs_09", "00_vs_09"}
            or set(receipts[sid]["files"]) != set(LEVELS)
        ):
            raise ValueError(f"Unexpected frozen result or mesh receipt for {sid}")
        saved = read_verified(path, status["result_sha256"])
        if (
            saved["case"] != case
            or saved["status"] != "complete"
            or saved["C"] != cfd
            or saved["high_c_flags"] != status["high_c_flags"]
            or saved["high_c_flags"] != c_flags(cfd)
        ):
            raise ValueError(f"Frozen case, CFD, or flags differ for {sid}")
        for a, b in PAIRS:
            pair = f"{a}_vs_{b}"
            raw_c = cfd[pair]
            if saved["B"][pair]["cfd"] != {
                **raw_c,
                **nondimensional_rmse(raw_c, case["u_inf"], native=False),
            }:
                raise ValueError(
                    f"Frozen Metric C differs from source for {sid}/{pair}"
                )
        linked[sid] = saved
    return frozen, selection, receipts, linked


def load_s1(
    selection: Record, device: torch.device
) -> tuple[AirfoilTransolver, SE2FeatureNormalizer, Record]:
    checkpoint_path = RUN / "best_checkpoint.pt"
    normalizer_path = RUN / "se2_normalizer.json"
    record_path = RUN / "run_record.json"
    record = json.loads(record_path.read_bytes())
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model_config = TransolverConfig(**ckpt["model_config"])
    meta = record["manifest_meta"]
    if (
        record["run_id"] != RUN.name
        or record["status"] != "completed"
        or record["best_step"] != ckpt["step"]
        or config != record["config"]
        or ckpt["model_config"] != record["model_config"]
        or (config["seed"], config["train_level"], config["fixed_fidelity"])
        != (43, "07", FIDELITY)
        or (config["quadrature_sdf_beta"], config["quadrature_sdf_delta"])
        != (BETA, DELTA)
        or not model_config.use_se2_features
        or not model_config.use_area_quadrature
        or meta["split_manifest_sha256"] != selection["inputs_sha256"]["split"]
        or meta["eval_protocol_sha256"] != selection["inputs_sha256"]["protocol"]
        or meta["dataset_revision"] != selection["dataset_revision"]
    ):
        raise ValueError("Unexpected frozen S1 configuration or provenance")
    normalizer = SE2FeatureNormalizer.load_json(normalizer_path)
    model = AirfoilTransolver(model_config)
    model.load_state_dict(ckpt["model"], strict=True)
    provenance = {
        "run_id": RUN.name,
        "step": ckpt["step"],
        "model_config": ckpt["model_config"],
        "quadrature_sdf_beta": BETA,
        "quadrature_sdf_delta": DELTA,
        "sha256": {
            p.name: file_sha256_and_size(p)[0]
            for p in (checkpoint_path, normalizer_path, record_path)
        },
    }
    return model.requires_grad_(False).eval().to(device), normalizer, provenance


@torch.no_grad()
def predict_s1(
    model: AirfoilTransolver,
    sample: AirfoilSample,
    norm: SE2FeatureNormalizer,
    device: torch.device,
) -> F64:
    raw, rot = build_se2_features(
        sample, r_anchor_delta=norm.r_anchor_delta, sdf_delta=norm.sdf_delta
    )
    coords = torch.from_numpy(sample.coords.astype(np.float32)).unsqueeze(0).to(device)
    features = torch.from_numpy(norm.normalize_features(raw)).unsqueeze(0).to(device)
    mask = torch.ones(coords.shape[:2], dtype=torch.bool, device=device)
    fidelity = torch.tensor([[FIDELITY]], dtype=torch.float32, device=device)
    weights = sdf_compensated_area_weights(
        sample.coords, sample.connectivity, sample.sdf, beta=BETA, delta=DELTA
    )
    total = float(weights.sum())
    if not np.isfinite(weights).all() or not math.isfinite(total) or total <= 0:
        raise ValueError(
            f"Invalid SDF weights for {sample.sample_id}/{sample.fidelity_id}"
        )
    node_weights = (
        torch.from_numpy((weights / total).astype(np.float32)).unsqueeze(0).to(device)
    )
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        pred = model(coords, features, mask, fidelity, node_weights=node_weights)
    physical = norm.denormalize_and_rotate_targets_to_lab(
        pred[0].float(), torch.from_numpy(rot).to(device)
    )
    result = np.asarray(physical.cpu().numpy(), dtype=np.float64)
    if not np.isfinite(result).all():
        raise FloatingPointError(
            f"Non-finite S1 prediction for {sample.sample_id}/{sample.fidelity_id}"
        )
    return result


def load_local_mesh(case: Record, level: str, entry: Record) -> AirfoilSample:
    sid = case["sample_id"]
    base = SOURCE / "hdf5"
    path = base / sid / f"{level}.h5"
    if path.resolve() != path or file_sha256_and_size(path) != (
        entry["sha256"],
        entry["bytes"],
    ):
        raise ValueError(f"Local HDF5 receipt mismatch for {sid}/{level}")
    sample = load_airfoil_hdf5(path)
    if (
        (sample.sample_id, sample.fidelity_id) != (sid, level)
        or len(sample.coords) != int(case["expected_levels"][level]["n_nodes"])
        or not np.allclose(
            _extract_freestream_conditions(sample),
            (case["u_inf"], case["aoa_deg"]),
            rtol=0,
            atol=1e-6,
        )
    ):
        raise ValueError(f"Local HDF5 metadata mismatch for {sid}/{level}")
    return sample


def evaluate_cases(
    selection: Record,
    receipts: dict[str, Record],
    linked: dict[str, Record],
    model: AirfoilTransolver,
    norm: SE2FeatureNormalizer,
    device: torch.device,
) -> tuple[list[Record], list[str]]:
    protocol = selection["protocol_grid"]
    v = protocol["volume_grid"]
    grid, _ = make_common_volume_grid(
        (v["x_bounds"][0], v["x_bounds"][1]),
        (v["y_bounds"][0], v["y_bounds"][1]),
        v["nx"],
        v["ny"],
    )
    n_surf = protocol["surface_arc_grid"]["n_grid"]
    rows = []
    parity = []
    for case in selection["selected"]:
        sid, speed = case["sample_id"], case["u_inf"]
        saved = linked[sid]
        row: Record = {
            "case": case,
            "high_c_flags": saved["high_c_flags"],
            "A": {},
            "B": {},
        }
        samples, predictions = {}, {}
        if torch.cuda.mem_get_info(device)[0] < 5 * GIB:
            raise RuntimeError("Shared-GPU headroom below 5 GiB; stopped")
        for level in LEVELS:
            sample = load_local_mesh(case, level, receipts[sid]["files"][level])
            pred = predict_s1(model, sample, norm, device)
            if not rows:
                stage5 = predict_physical_fields(
                    model,
                    sample,
                    norm,
                    FIDELITY,
                    device,
                    True,
                    quadrature_sdf_beta=BETA,
                    quadrature_sdf_delta=DELTA,
                )
                np.testing.assert_array_equal(
                    pred, stage5, err_msg=f"Stage 5 parity: {sid}/{level}"
                )
                parity.append(f"{sid}/{level}")
            samples[level], predictions[level] = sample, pred
            native = evaluate_native_accuracy(sample, pred)
            row["A"][level] = {name: saved["A"][level][name] for name in MODELS[:2]}
            row["A"][level]["s1_h3"] = nonfinite_as_null(
                {**native, **nondimensional_rmse(native, speed, native=True)}
            )
        for a, b in PAIRS:
            pair = f"{a}_vs_{b}"
            frozen_b = saved["B"][pair]
            raw = compare_pair_on_common_domain(
                samples[a],
                predictions[a],
                samples[b],
                predictions[b],
                grid,
                n_surf_grid=n_surf,
            )
            if any(
                raw[key] != frozen_b["cfd"][key]
                for key in ("n_shared_points", "n_surf_grid")
            ):
                raise ValueError(f"Common-grid coverage mismatch for {sid}/{pair}")
            row["B"][pair] = {name: frozen_b[name] for name in (*MODELS[:2], "cfd")}
            row["B"][pair]["s1_h3"] = {
                **raw,
                **nondimensional_rmse(raw, speed, native=False),
            }
        rows.append(row)
        print(f"{len(rows):2d}/33 {sid} [{case['group']}] complete", flush=True)
    return rows, parity


def cohort_rows(rows: list[Record], label: str) -> list[Record]:
    group, count, unflagged = COHORTS[label]
    selected = [
        r
        for r in rows
        if r["case"]["group"] == group and (not unflagged or not r["high_c_flags"])
    ]
    if len(selected) != count:
        raise ValueError(f"Unexpected case count for {label}: {len(selected)}")
    return selected


def paired(left: list[float], right: list[float]) -> Record:
    changes = [a - b for a, b in zip(left, right, strict=True)]
    return {
        "median": statistics.median(changes),
        "improved": sum(d < 0 for d in changes),
        "n": len(changes),
    }


def summarize(rows: list[Record], frozen: Record, section: str, mesh: str) -> Record:
    table = {}
    models = MODELS if section == "A" else (*MODELS, "cfd")
    for label, (group, _, unflagged) in COHORTS.items():
        members = cohort_rows(rows, label)
        stats = {}
        for channel, metric in METRICS[section].items():
            values = {
                model: [float(row[section][mesh][model][metric]) for row in members]
                for model in models
            }
            medians = {
                model: statistics.median(series) for model, series in values.items()
            }
            if not unflagged:
                saved = frozen["by_group"][group]["metrics"][section][mesh]
                for model in models:
                    if model != "s1_h3":
                        entry = saved[model][metric]
                        if (medians[model], len(members)) != (
                            entry["median"],
                            entry["n"],
                        ):
                            raise ValueError(
                                f"Frozen median/count differs for {label}/{mesh}/{channel}/{model}"
                            )
                        medians[model] = entry["median"]
            entry = {
                "medians": medians,
                "s1_minus_h3": paired(values["s1_h3"], values["h3"]),
            }
            if section == "B":
                entry["s1_minus_cfd"] = paired(values["s1_h3"], values["cfd"])
            else:
                entry["s1_multiplier_vs_controls"] = medians["s1_h3"] / (
                    medians["s1_h3"]
                    if label == "controls"
                    else table["controls"]["metrics"][channel]["medians"]["s1_h3"]
                )
            stats[channel] = entry
        table[label] = {
            "sample_ids": [r["case"]["sample_id"] for r in members],
            "n": len(members),
            "metrics": stats,
        }
        if section == "A":
            table[label]["ranked_multiplier_vs_controls"] = sorted(
                stats,
                key=lambda channel: stats[channel]["s1_multiplier_vs_controls"],
                reverse=True,
            )
    return table


def log_power_law(speed: F64, values: F64) -> Record:
    if not (np.isfinite(values).all() and np.all(values > 0)):
        raise ValueError("Log-log OLS requires finite positive errors")
    x, y = np.log(speed), np.log(values)
    xc, yc = x - x.mean(), y - y.mean()
    slope = float(xc @ yc) / float(xc @ xc)
    return {
        "b": slope,
        "intercept": float(y.mean() - slope * x.mean()),
        "r_squared": None
        if np.ptp(y) == 0
        else 1 - float(np.square(yc - slope * xc).sum()) / float(yc @ yc),
    }


def speed_scaling(rows: list[Record]) -> Record:
    members = [
        r
        for r in rows
        if r["case"]["group"] in {"low_re", "approximate_control", "high_re"}
    ]
    speed = np.asarray([r["case"]["u_inf"] for r in members], dtype=np.float64)
    if (
        len(speed) != 15
        or not np.isfinite(speed).all()
        or not np.all(speed > 0)
        or np.ptp(speed) == 0
    ):
        raise ValueError("Unexpected speed-fit cohort")
    fits = {}
    for label, (suffix, exponent) in CHANNELS.items():
        region, channel = suffix.split("_", 1)
        dim_key = f"{region}_weighted_rmse_{channel}"
        stats = {}
        for name in MODELS:
            native = [r["A"]["07"][name] for r in members]
            dim, nd = (
                log_power_law(
                    speed, np.asarray([r[key] for r in native], dtype=np.float64)
                )
                for key in (dim_key, FIELDS[label])
            )
            if not math.isclose(nd["b"], dim["b"] - exponent, rel_tol=0, abs_tol=1e-12):
                raise ArithmeticError(
                    f"Speed-scaling identity failed for {name}/{label}"
                )
            stats[name] = {"dimensional": dim, "nondimensional": nd}
        fits[label] = {"k": exponent, **stats}
    return {
        "n": len(members),
        "sample_ids": [r["case"]["sample_id"] for r in members],
        "u_inf_range": [float(speed.min()), float(speed.max())],
        "fits": fits,
    }


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.6g}"


def markdown(result: Record) -> str:
    lines = [
        "# Stage 8A — 33-case exploratory OOD screen",
        "",
        "Frozen seed-43 S1+H3; **33 cases / 99 local meshes**; CUDA bf16, 80% allocator cap, eval/no-grad, fidelity 0.7. Baseline and H3 were not rerun. Gates: none; this is a descriptive screen, not confirmation or convergence evidence.",
        "",
        "Five disjoint cohorts; `unflg` rows are nested sensitivity subsets. Six pinned high-C flags (from 07 vs 09): "
        + ", ".join(sorted(result["high_c_flags"]))
        + ".",
        "",
        "All cells are medians across physical cases. Δ is the median of casewise S1 minus comparator; improved counts strict reductions (ties are not wins). RMSE uses `u/U_inf`, `p/q`, `wss/q`, `q = 0.5 U_inf²`.",
        "",
        "Metric A loads are absolute errors vs native OpenFOAM coefficients. B and C loads compare native integrated coefficients across the two meshes, matching the frozen comparison; the JSON also retains raw OpenFOAM coefficient differences in C. A uses native area/length weights; B and C use the pinned common volume/arc grids.",
        "",
    ]
    for section in ("A", "B"):
        for mesh, table in result[section].items():
            is_a = section == "A"
            lines.extend(
                [
                    f"## Metric {section} — `{mesh}`",
                    "",
                    "| Cohort | Metric | Baseline | H3 | S1+H3 | Δ S1−H3 | Improved/n | "
                    + (
                        "S1 vs controls (rank) |"
                        if is_a
                        else "CFD C | Δ S1−C | S1<C/n |"
                    ),
                    "|---|---|---:|---:|---:|---:|---:|"
                    + ("---:|" if is_a else "---:|---:|---:|"),
                ]
            )
            for cohort, summary in table.items():
                for channel, entry in summary["metrics"].items():
                    med, change = entry["medians"], entry["s1_minus_h3"]
                    cells = [
                        cohort,
                        channel.replace("|", "\\|"),
                        *(fmt(med[name]) for name in MODELS),
                        fmt(change["median"]),
                        f"{change['improved']}/{change['n']}",
                    ]
                    if is_a:
                        rank = (
                            summary["ranked_multiplier_vs_controls"].index(channel) + 1
                        )
                        cells.append(
                            f"{fmt(entry['s1_multiplier_vs_controls'])}× (#{rank})"
                            if cohort != "controls"
                            else "1× (reference)"
                        )
                    else:
                        cfd = entry["s1_minus_cfd"]
                        cells.extend(
                            [
                                fmt(med["cfd"]),
                                fmt(cfd["median"]),
                                f"{cfd['improved']}/{cfd['n']}",
                            ]
                        )
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    lines.extend(
        [
            "## Level-07 speed scaling — 15 low-Re, control and high-Re cases",
            "",
            "Pooled log-log OLS, `RMSE ∝ U_inf^b`; cells are `b_dim / b_nd / R²_dim / R²_nd`. Speed and Reynolds cohort covary, and `b_nd = b_dim − k` follows from the normalization, not from an independent fit result.",
            "",
            "| Metric | k | Baseline | H3 | S1+H3 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for channel, fits in result["speed_scaling"]["fits"].items():
        cells = [channel, str(fits["k"])]
        for name in MODELS:
            dim, nd = fits[name]["dimensional"], fits[name]["nondimensional"]
            cells.append(
                " / ".join(
                    fmt(value)
                    for value in (dim["b"], nd["b"], dim["r_squared"], nd["r_squared"])
                )
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([*lines, ""])


def main() -> None:
    start = perf_counter()
    frozen, selection, receipts, linked = load_frozen()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with bf16 is required; no CPU or FP32 fallback")
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.80, device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 8 * GIB:
        raise RuntimeError("Shared-GPU admission refused: free CUDA memory below 8 GiB")
    torch.cuda.reset_peak_memory_stats(device)
    model, normalizer, provenance = load_s1(selection, device)
    rows, parity = evaluate_cases(
        selection, receipts, linked, model, normalizer, device
    )
    result = {
        "status": "complete",
        "coverage": {
            "n_cases": len(rows),
            "n_meshes": sum(len(r["A"]) for r in rows),
            "levels": LEVELS,
        },
        "provenance": {
            "inputs_sha256": {
                str(path.relative_to(ROOT)): pin for path, pin in PINS.items()
            },
            "frozen_models": frozen["provenance"]["expected_models"],
            "frozen_case_sha256": {
                p["sample_id"]: p["result_sha256"] for p in frozen["progress"]
            },
            "s1_h3": provenance,
            "protocol_grid": selection["protocol_grid"],
            "parity_with_stage5_exact": parity,
        },
        "inference": {
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "dtype": "bf16 autocast",
            "model_eval": not model.training,
            "no_grad": True,
            "fidelity_raw": FIDELITY,
            "cuda_memory_fraction": 0.8,
            "initial_free_bytes": free,
            "total_bytes": total,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        },
        "high_c_flags": {
            r["case"]["sample_id"]: r["high_c_flags"] for r in rows if r["high_c_flags"]
        },
        "A": {
            level: summarize(rows, frozen, "A", level) for level in ("07", "00", "09")
        },
        "B": {
            pair: summarize(rows, frozen, "B", pair)
            for a, b in PAIRS
            for pair in (f"{a}_vs_{b}",)
        },
        "speed_scaling": speed_scaling(rows),
        "cases": rows,
        "wall_seconds": perf_counter() - start,
    }
    json_text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    md_text = markdown(result)
    out = RUN / "eval_ood"
    out.mkdir(exist_ok=True)
    (out / "s1_ood_summary.json").write_text(json_text, encoding="utf-8")
    (out / "s1_ood_summary.md").write_text(md_text, encoding="utf-8")
    print(
        f"Complete: {result['coverage']}; {result['wall_seconds']:.2f} s; reports in {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
