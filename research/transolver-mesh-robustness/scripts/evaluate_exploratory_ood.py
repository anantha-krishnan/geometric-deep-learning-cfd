"""Bounded, paired frozen-checkpoint inference on the audited exploratory cohort."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic, process_time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts" / "exploratory_cfd_v1"
RUNS = {
    "baseline": "stage4_baseline/baseline_lvl07_seed43",
    "h3": "stage7_h3/h3_sdf_quadrature_lvl07_seed43",
}
PINNED = {
    "selection.json": "05751cb51b510365a2f962825af892f3ffb58d2d65d536202a185bf851d03b9f",
    "metric_c_cases.json": "ec57b861b606b006cf4b5981fc360ed14924eca53550df820705936636e5c8ff",
}
PRIOR = ROOT / "artifacts" / "exploratory_ood_seed43_v1"
PRIOR_HASHES = {
    "run_status.json": "8a9edadbb5280b8b1900190844fba80cd784ff01175300ca858a4fb29425729b",
    "summary.json": "6db9d1ba90f202c3a07203b31cdb642f713772f5ff6e0a299ddf0a991eb99991",
    "worker.json": "1b38791798b678d8d65125f26b6cdeb4547c615364cb22b4b7d452aa692afe29",
}
LEVELS = ("00", "07", "09")
PAIRS = (("00", "07"), ("07", "09"), ("00", "09"))
CAP = 0.20
GIB = 1024**3
MAX_SECONDS = 360
# Descriptive flags for the fine pair only; not pass/fail or convergence thresholds.
HIGH_C = {
    "volume_rel_l2": 0.05,
    "surface_rel_l2": 0.05,
    "abs_diff_cd": 0.005,
    "abs_diff_cl": 0.05,
}


def write(path: Path, obj: Any) -> None:
    part = path.with_suffix(".json.part")
    part.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nonfinite_as_null(row: dict[str, Any]) -> dict[str, Any]:
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v
        for k, v in row.items()
    }


def nondimensional_rmse(
    row: dict[str, Any], speed: float, *, native: bool
) -> dict[str, float]:
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Expected positive finite freestream speed")
    q = 0.5 * speed**2
    kind = "weighted_rmse" if native else "rmse"
    return {
        f"nd_rmse_{region}_{channel}": float(row[f"{region}_{kind}_{channel}"])
        / (speed if channel in ("ux", "uy") else q)
        for region, channels in (
            ("volume", ("ux", "uy", "p")),
            ("surface", ("p", "wss_x", "wss_y")),
        )
        for channel in channels
    }


def c_flags(metrics: dict[str, Any]) -> list[str]:
    return [key for key, cut in HIGH_C.items() if metrics["07_vs_09"][key] >= cut]


def delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    return {
        k: float(v - a[k])
        for k, v in b.items()
        if k in a
        and k.startswith(("volume_", "surface_", "nd_rmse_", "region_", "abs_"))
        and isinstance(v, (float, int))
        and isinstance(a[k], (float, int))
    }


def paired_block(
    baseline: dict[str, Any], h3: dict[str, Any], cfd: dict[str, Any] | None = None
) -> dict[str, Any]:
    block = {"baseline": baseline, "h3": h3, "h3_minus_baseline": delta(baseline, h3)}
    if cfd is not None:
        block.update(
            {
                "cfd": cfd,
                "baseline_minus_c": delta(cfd, baseline),
                "h3_minus_c": delta(cfd, h3),
            }
        )
    return block


def group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Completed paired cases only; explicit field-level denominators."""
    result: dict[str, Any] = {}
    for section in ("A", "B"):
        buckets: dict[tuple[str, str, str], list[float]] = {}
        for row in rows:
            for key, block in row[section].items():
                for metric, values in block.items():
                    for field, value in values.items():
                        if field.startswith(
                            ("volume_", "surface_", "nd_rmse_", "abs_")
                        ) and isinstance(value, (float, int)):
                            buckets.setdefault((key, metric, field), []).append(value)
        result[section] = {}
        for (key, metric, field), values in buckets.items():
            result[section].setdefault(key, {}).setdefault(metric, {})[field] = {
                "n": len(values),
                "median": statistics.median(values),
                "n_negative": sum(v < 0 for v in values),
            }
    return result


def remaining_cases(
    selection: list[dict[str, Any]], reused: dict[str, Any]
) -> list[dict[str, Any]]:
    return [c for c in selection if c["sample_id"] not in reused]


def prior_cases(
    selected: list[dict[str, Any]], by_id: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    for name, digest in PRIOR_HASHES.items():
        if sha256(PRIOR / name) != digest:
            raise ValueError(f"Original run checksum mismatch: {name}")
    progress = load(PRIOR / "summary.json")["progress"]
    if [p["sample_id"] for p in progress] != [c["sample_id"] for c in selected]:
        raise ValueError("Original run order does not match the frozen selection")
    reused: dict[str, Any] = {}
    partial: dict[str, Any] = {}
    for c, p in zip(selected, progress, strict=True):
        sid = c["sample_id"]
        file = PRIOR / "cases" / f"{sid}.json"
        if p["status"] == "not_started":
            if file.exists():
                raise ValueError(f"Unexpected original case artifact: {sid}")
            continue
        row = load(file)
        if (
            row["case"] != c
            or row["status"] != p["status"]
            or row["C"] != by_id[sid]["metrics"]
            or row["high_c_flags"] != c_flags(row["C"])
        ):
            raise ValueError(
                f"Original case artifact does not match audited metadata: {sid}"
            )
        target = reused if row["status"] == "complete" else partial
        if target is reused and (
            list(row["A"]) != list(LEVELS)
            or list(row["B"]) != [f"{a}_vs_{b}" for a, b in PAIRS]
        ):
            raise ValueError(f"Original complete case has missing metrics: {sid}")
        target[sid] = {"path": str(file), "sha256": sha256(file)}
    if len(reused) != 21 or set(partial) != {"00097"}:
        raise ValueError("Unexpected original case coverage")
    return reused, partial


def summarize(
    selection: list[dict[str, Any]], out: Path, reused: dict[str, Any] | None = None
) -> dict[str, Any]:
    progress = []
    completed: list[dict[str, Any]] = []
    for c in selection:
        sid = c["sample_id"]
        file = out / "cases" / f"{sid}.json"
        previous = (reused or {}).get(sid)
        if previous is not None:
            if file.exists():
                raise ValueError(f"Refusing to merge repeated completed case: {sid}")
            file = Path(previous["path"])
            if sha256(file) != previous["sha256"]:
                raise ValueError(f"Original case changed during continuation: {sid}")
        row = (
            load(file) if file.exists() else {"status": "not_started", "A": {}, "B": {}}
        )
        progress.append(
            {
                "sample_id": sid,
                "group": c["group"],
                "status": row["status"],
                "levels_completed": list(row["A"]),
                "pairs_completed": list(row["B"]),
                "high_c_flags": row.get("high_c_flags", c.get("high_c_flags", [])),
                "error": row.get("error"),
            }
        )
        if file.exists():
            progress[-1]["result_path"] = str(file)
            progress[-1]["result_sha256"] = sha256(file)
        if row["status"] == "complete":
            completed.append(row)
    groups: dict[str, Any] = {}
    for group in dict.fromkeys(c["group"] for c in selection):
        expected = [p for p in progress if p["group"] == group]
        done = [r for r in completed if r["case"]["group"] == group]
        groups[group] = {
            "status_counts": dict(Counter(r["status"] for r in expected)),
            "high_c_flagged_complete": sum(bool(r["high_c_flags"]) for r in done),
            "metrics": group_metrics(done),
        }
    return {
        "status_counts": dict(Counter(r["status"] for r in progress)),
        "progress": progress,
        "by_group": groups,
        "complete_case_paired_metrics": group_metrics(completed),
    }


def worker(out: Path, selection: dict[str, Any], cfd: dict[str, Any]) -> int:
    import torch
    from screen_exploratory_cfd import file_sha256_and_size, load_airfoil_hdf5
    from stage5_evaluate_baseline import (
        AirfoilNormalizer,
        AirfoilTransolver,
        TransolverConfig,
        compare_pair_on_common_domain,
        evaluate_native_accuracy,
        make_common_volume_grid,
        predict_physical_fields,
    )

    start, cpu = monotonic(), process_time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and bf16 are required for the frozen evaluation path")
    device = torch.device("cuda:0")
    free, total = torch.cuda.mem_get_info(device)
    if free < 8 * GIB:
        raise RuntimeError(f"Shared-GPU admission refused: free bytes {free} < 8 GiB")
    torch.cuda.set_per_process_memory_fraction(CAP, device)
    torch.cuda.reset_peak_memory_stats(device)
    resource: dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_total_bytes": total,
        "gpu_initial_free_bytes": free,
        "gpu_min_observed_free_bytes": free,
        "gpu_allocator_cap_bytes": int(CAP * total),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "python": sys.version,
    }
    config = selection["protocol_grid"]["volume_grid"]
    grid, _ = make_common_volume_grid(
        tuple(config["x_bounds"]), tuple(config["y_bounds"]), config["nx"], config["ny"]
    )
    n_surf = selection["protocol_grid"]["surface_arc_grid"]["n_grid"]
    models = {}
    provenance: dict[str, Any] = {}
    for name, suffix in RUNS.items():
        run = ROOT / "artifacts" / suffix
        record_path, ckpt_path, norm_path = (
            run / "run_record.json",
            run / "best_checkpoint.pt",
            run / "normalizer.json",
        )
        record = load(record_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        actual = ckpt["config"]
        beta, eps = (
            actual.get("quadrature_sdf_beta", 0.0),
            actual.get("quadrature_sdf_delta", 1e-4),
        )
        cfg = TransolverConfig(**ckpt["model_config"])
        manifest = record["manifest_meta"]
        if (
            (actual["seed"], actual["train_level"], actual["fixed_fidelity"])
            != (43, "07", 0.7)
            or (cfg.use_area_quadrature, cfg.coord_scale, beta, eps)
            != (name == "h3", 1000.0, float(name == "h3"), 1e-4)
            or record["status"] != "completed"
            or ckpt["step"] != record["best_step"]
            or manifest["split_manifest_sha256"] != selection["inputs_sha256"]["split"]
            or manifest["eval_protocol_sha256"]
            != selection["inputs_sha256"]["protocol"]
            or manifest["dataset_revision"] != selection["dataset_revision"]
        ):
            raise ValueError(f"Unexpected checkpoint provenance: {ckpt_path}")
        model = AirfoilTransolver(cfg)
        model.load_state_dict(ckpt["model"], strict=True)
        models[name] = (
            model.requires_grad_(False).eval().to(device),
            AirfoilNormalizer.load_json(norm_path),
            beta,
            eps,
        )
        provenance[name] = {
            "run_id": record["run_id"],
            "step": ckpt["step"],
            "training_git": record["git"]["commit"],
            "checkpoint_sha256": file_sha256_and_size(ckpt_path)[0],
            "normalizer_sha256": file_sha256_and_size(norm_path)[0],
            "run_record_sha256": file_sha256_and_size(record_path)[0],
            "model_config": ckpt["model_config"],
            "quadrature_sdf_beta": beta,
            "quadrature_sdf_delta": eps,
        }
        del ckpt

    def resource_snapshot() -> None:
        available, _ = torch.cuda.mem_get_info(device)
        resource["gpu_min_observed_free_bytes"] = min(
            resource["gpu_min_observed_free_bytes"], available
        )
        resource["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        resource["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        resource["worker_elapsed_seconds"] = monotonic() - start
        resource["worker_cpu_seconds"] = process_time() - cpu
        write(out / "worker.json", {"models": provenance, "resources": resource})

    resource_snapshot()
    expected = load(out / "run_status.json").get("expected_models")
    if expected is not None and provenance != expected:
        raise ValueError(
            "Continuation model, normalizer or training provenance differs"
        )
    for case in selection["selected"]:
        sid = case["sample_id"]
        receipt = cfd[sid]
        speed = case["u_inf"]
        path = out / "cases" / f"{sid}.json"
        row: dict[str, Any] = {
            "case": case,
            "status": "in_progress",
            "A": {},
            "B": {},
            "high_c_flags": c_flags(receipt["metrics"]),
            "C": receipt["metrics"],
        }
        write(path, row)
        try:
            if torch.cuda.mem_get_info(device)[0] < 5 * GIB:
                raise RuntimeError("Shared-GPU headroom below 5 GiB; stopped")
            samples = {}
            predictions: dict[str, dict[str, Any]] = {name: {} for name in RUNS}
            for level in LEVELS:
                h5 = SOURCE / "hdf5" / sid / f"{level}.h5"
                entry = receipt["files"][level]
                if file_sha256_and_size(h5) != (entry["sha256"], entry["bytes"]):
                    raise ValueError(f"Exploratory receipt mismatch: {sid}/{level}")
                sample = load_airfoil_hdf5(h5)
                if sample.fidelity_id != level or len(sample.coords) != int(
                    case["expected_levels"][level]["n_nodes"]
                ):
                    raise ValueError(f"Unexpected HDF5 identity or size: {sid}/{level}")
                samples[level] = sample
                metrics = {}
                for name, (model, norm, beta, eps) in models.items():
                    pred = predict_physical_fields(
                        model,
                        sample,
                        norm,
                        0.7,
                        device,
                        True,
                        quadrature_sdf_beta=beta,
                        quadrature_sdf_delta=eps,
                    )
                    predictions[name][level] = pred
                    native = evaluate_native_accuracy(sample, pred)
                    metrics[name] = nonfinite_as_null(
                        {**native, **nondimensional_rmse(native, speed, native=True)}
                    )
                row["A"][level] = paired_block(metrics["baseline"], metrics["h3"])
                write(path, row)
                resource_snapshot()
            for a, b in PAIRS:
                key = f"{a}_vs_{b}"
                metrics = {}
                for name, pred_by_level in predictions.items():
                    raw = compare_pair_on_common_domain(
                        samples[a],
                        pred_by_level[a],
                        samples[b],
                        pred_by_level[b],
                        grid,
                        n_surf_grid=n_surf,
                    )
                    metrics[name] = {
                        **raw,
                        **nondimensional_rmse(raw, speed, native=False),
                    }
                raw_c = receipt["metrics"][key]
                c_metrics = {**raw_c, **nondimensional_rmse(raw_c, speed, native=False)}
                row["B"][key] = paired_block(
                    metrics["baseline"], metrics["h3"], c_metrics
                )
                write(path, row)
        except (
            RuntimeError,
            ValueError,
            OSError,
            KeyError,
            TypeError,
            FloatingPointError,
        ) as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write(path, row)
            resource_snapshot()
            print(f"{sid}: {row['error']}", flush=True)
            return 1
        row["status"] = "complete"
        write(path, row)
        resource_snapshot()
        print(
            f"{sid} [{case['group']}]: complete; high C {row['high_c_flags']}",
            flush=True,
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--continue-original", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1 <= args.seconds <= MAX_SECONDS:
        parser.error(f"seconds must be within 1–{MAX_SECONDS}")
    for name, sha in PINNED.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Audited artifact checksum mismatch: {name}")
    selection = load(SOURCE / "selection.json")
    cfd_record = load(SOURCE / "metric_c_cases.json")
    cfd = {r["sample_id"]: r for r in cfd_record["cases"]}
    selected = selection["selected"]
    if (
        set(cfd) != {c["sample_id"] for c in selected}
        or len(selected) != 33
        or cfd_record["selection_sha256"] != PINNED["selection.json"]
        or any(r["status"] != "complete" for r in cfd.values())
    ):
        raise ValueError("Unexpected selection or CFD coverage")
    out = args.output.resolve()
    if args.worker:
        if not (out / "run_status.json").is_file() or (out / "worker.json").exists():
            raise ValueError("Worker requires fresh watchdog run directory")
        worker_status = load(out / "run_status.json")
        requested = worker_status["requested_case_ids"]
        ordered = [c for c in selected if c["sample_id"] in requested]
        if [c["sample_id"] for c in ordered] != requested:
            raise ValueError("Worker subset is not in frozen order")
        return worker(out, {**selection, "selected": ordered}, cfd)

    reused, partial = prior_cases(selected, cfd) if args.continue_original else ({}, {})
    pending = remaining_cases(selected, reused)
    out.mkdir(parents=True, exist_ok=False)
    (out / "cases").mkdir()
    for c in selected:
        c["high_c_flags"] = c_flags(cfd[c["sample_id"]]["metrics"])
    record: dict[str, Any] = {
        "status": "running",
        "started_utc": datetime.now(UTC).isoformat(),
        "command": sys.argv,
        "deadline_seconds": args.seconds,
        "allocator_fraction": CAP,
        "fixed_fidelity": 0.7,
        "precision": "CUDA bf16 autocast, checkpoint weights frozen",
        "source_sha256": PINNED,
        "source_manifest_hashes": selection["inputs_sha256"],
        "dataset_repo": selection["dataset_repo"],
        "dataset_revision": selection["dataset_revision"],
        "profile_exclusions_no_replacements": selection[
            "profile_exclusions_no_replacements"
        ],
        "shape_claim": (
            "Retained cases are disjoint from frozen partitions and pilots by sample ID, case ID "
            "and audited canonical symmetric-profile key; not a geometric distance guarantee. "
            "The existing split has internal symmetric-profile aliases (3 train/val, 1 train/test, "
            "manifest identities only as reported); it was not changed or evaluated."
        ),
        "high_c_07_vs_09_any_at_or_above": HIGH_C,
        "physical_units": "u/U_inf; kinematic p and WSS/(0.5 U_inf^2); no pressure re-gauging",
        "base_git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "requested_case_ids": [c["sample_id"] for c in pending],
    }
    if args.continue_original:
        record.update(
            prior_run=str(PRIOR),
            prior_run_hashes=PRIOR_HASHES,
            reused_cases=reused,
            preserved_partial_cases=partial,
            expected_models=load(PRIOR / "worker.json")["models"],
        )
    write(out / "run_status.json", record)
    start = monotonic()
    env = {
        **os.environ,
        **{
            k: "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--output",
        str(out),
        "--worker",
    ]
    record["worker_command"] = command
    try:
        with (out / "worker.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=args.seconds,
                creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )
        record["worker_exit_code"] = result.returncode
        record["stop_reason"] = "worker_exit"
    except subprocess.TimeoutExpired:
        record["stop_reason"] = "hard_wall_timeout_worker_killed"
    except OSError as exc:
        record["stop_reason"] = f"worker_launch_failed: {exc}"
    record["supervised_wall_seconds"] = monotonic() - start
    summary = summarize(selected, out, reused)
    if args.continue_original:
        summary["provenance"] = {
            "prior_run": str(PRIOR),
            "prior_run_hashes": PRIOR_HASHES,
            "continuation_status": str(out / "run_status.json"),
            "source_sha256": PINNED,
            "expected_models": record["expected_models"],
            "preserved_partial_cases": partial,
        }
    record["status_counts"] = summary["status_counts"]
    done = summary["status_counts"].get("complete", 0)
    clean_exit = record.get("worker_exit_code") == 0
    record["status"] = (
        "complete"
        if done == len(selected) and clean_exit
        else "partial"
        if done or (out / "worker.json").exists()
        else "failed"
    )
    record["ended_utc"] = datetime.now(UTC).isoformat()
    write(out / "summary.json", summary)
    write(out / "run_status.json", record)
    print(record["status"], record["status_counts"], out, flush=True)
    return 0 if record["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
