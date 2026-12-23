"""Measure the upstream-config CUDA budget for the Stage 1 airfoil pilot data."""

from __future__ import annotations

import csv
import gc
import itertools
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any, Literal

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import AirfoilMeshBatch, AirfoilMeshDataset, collate_airfoil_batch
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from models.transolver import AirfoilTransolver, TransolverConfig, count_parameters
from train.losses import AirfoilRelL2Loss

OUT = ROOT / "artifacts" / "stage2_budget"
REPORT = OUT / "stage2_benchmark_report.json"
CHECKPOINT = OUT / "pilot_check.pt"
MANIFEST = ROOT / "configs" / "stage1_pilot_manifest.json"
SIZE_INDEX = OUT / "metadata_file_sizes.json"
GIB = 1024**3
SEED = 2026
LR = 3e-4
VRAM_CAP_FRACTION = 0.80
UNCHECKPOINTED_SAFETY_LIMIT_GIB = 12.0
STEPS = (5_000, 10_000, 20_000, 50_000)
TRIPLETS = (("00", "05", "08"), ("00", "07", "09"), ("00", "08", "10"))
DTYPE = Literal["fp32", "bf16"]
PRECISIONS: tuple[DTYPE, ...] = ("fp32", "bf16")
Record = dict[str, Any]


def write_report(report: Record) -> None:
    pending = REPORT.with_suffix(".json.pending")
    pending.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(REPORT)


def rss_mib() -> float:
    return psutil.Process().memory_info().rss / 1024**2


def load_pilot(
    manifest: Record,
) -> tuple[dict[str, list[AirfoilSample]], dict[str, AirfoilNormalizer], Record]:
    levels = manifest["pilot_levels"]
    samples: dict[str, list[AirfoilSample]] = {level: [] for level in levels}
    files = {Path(entry["path"]).as_posix(): entry for entry in manifest["files"]}
    stats: Record = {"loading_by_level": {}, "normalizer_fit_by_level": {}}
    start_rss = rss_mib()
    for level in levels:
        initial_rss = rss_mib()
        rows: list[Record] = []
        load_ms_values: list[float] = []
        for case in manifest["pilot_cases"]:
            relative = f"datasets/multi-fidelity-airfoil/{case['sample_id']}/{level}.h5"
            path = ROOT / relative
            if path.stat().st_size != files[relative]["bytes"]:
                raise ValueError(f"Manifest size mismatch: {path}")
            start = perf_counter()
            sample = load_airfoil_hdf5(path)
            elapsed = (perf_counter() - start) * 1_000
            samples[level].append(sample)
            load_ms_values.append(elapsed)
            rows.append(
                {"path": relative, "nodes": len(sample.coords), "load_ms": elapsed}
            )
        stats["loading_by_level"][level] = {
            "files": rows,
            "mean_ms_per_file": mean(load_ms_values),
            "rss_delta_mib": rss_mib() - initial_rss,
        }
    stats["rss_delta_after_all_loads_mib"] = rss_mib() - start_rss
    norms = {}
    for level in ("05", "08"):
        initial_rss = rss_mib()
        start = perf_counter()
        norms[level] = AirfoilNormalizer.fit(samples[level])
        elapsed = (perf_counter() - start) * 1_000
        stats["normalizer_fit_by_level"][level] = {
            "fit_ms": elapsed,
            "nodes": sum(len(sample.coords) for sample in samples[level]),
            "rss_delta_mib": rss_mib() - initial_rss,
        }
    stats["rss_delta_after_load_and_fit_mib"] = rss_mib() - start_rss
    return samples, norms, stats


def make_batch(
    samples: Sequence[AirfoilSample],
    normalizer: AirfoilNormalizer,
    max_nodes: int | None = None,
    fixed_fidelity: float | None = None,
) -> AirfoilMeshBatch:
    np.random.seed(SEED)
    dataset = AirfoilMeshDataset(samples, normalizer, max_nodes, fixed_fidelity)
    return collate_airfoil_batch([dataset[index] for index in range(len(dataset))])


def synthetic_mesh(n: int, level: str, fidelity: float) -> AirfoilMeshBatch:
    generator = torch.Generator().manual_seed(SEED)
    return collate_airfoil_batch(
        [
            {
                "coords": 2 * torch.rand(n, 2, generator=generator) - 1,
                "features": torch.rand(n, 6, generator=generator),
                "targets": torch.zeros(n, 5),
                "on_surface": torch.zeros(n),
                "fidelity": torch.tensor([fidelity]),
                "sample_id": "synthetic",
                "fidelity_id": level,
                "n_nodes": n,
            }
        ]
    )


def cuda_batch(batch: AirfoilMeshBatch) -> AirfoilMeshBatch:
    return {
        **batch,
        "coords": batch["coords"].cuda(),
        "features": batch["features"].cuda(),
        "targets": batch["targets"].cuda(),
        "on_surface": batch["on_surface"].cuda(),
        "node_mask": batch["node_mask"].cuda(),
        "fidelity": batch["fidelity"].cuda(),
    }


def forward(
    model: AirfoilTransolver, batch: AirfoilMeshBatch, precision: DTYPE
) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        return model(
            batch["coords"], batch["features"], batch["node_mask"], batch["fidelity"]
        )


def batch_loss(
    model: AirfoilTransolver,
    loss_fn: AirfoilRelL2Loss,
    batch: AirfoilMeshBatch,
    normalizer: AirfoilNormalizer,
    precision: DTYPE,
) -> torch.Tensor:
    prediction = forward(model, batch, precision)
    loss, _ = loss_fn(
        prediction,
        batch["targets"],
        batch["on_surface"],
        batch["node_mask"],
        normalizer,
    )
    return loss


def new_model(*, gradient_checkpointing: bool = False) -> AirfoilTransolver:
    torch.manual_seed(SEED)
    return AirfoilTransolver(
        TransolverConfig(gradient_checkpointing=gradient_checkpointing)
    )


def measured_cuda(label: str, run: Callable[[], Record]) -> Record:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    free_gib = torch.cuda.mem_get_info()[0] / GIB
    torch.cuda.reset_peak_memory_stats()
    try:
        result = {"oom": False, **run()}
    except torch.cuda.OutOfMemoryError as exc:
        result = {"oom": True, "oom_message": str(exc)}
    peak = torch.cuda.max_memory_allocated() / GIB
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"{label}: {'OOM' if result['oom'] else result.get('median_latency_ms', 'done')}, peak={peak:.3f} GiB",
        flush=True,
    )
    return {**result, "peak_allocated_gib": peak, "free_cuda_before_gib": free_gib}


def timed_runs(step: Callable[[], object], warmups: int, runs: int) -> Record:
    for _ in range(warmups):
        step()
        torch.cuda.synchronize()
    samples_ms = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = perf_counter()
        step()
        torch.cuda.synchronize()
        samples_ms.append((perf_counter() - start) * 1_000)
    return {"median_latency_ms": median(samples_ms), "latencies_ms": samples_ms}


def describe_batch(batch: AirfoilMeshBatch) -> Record:
    return {
        "batch_size": len(batch["n_nodes"]),
        "nodes_per_sample": batch["n_nodes"],
        "padded_nodes_per_sample": batch["coords"].shape[1],
        "sample_ids": batch["sample_id"],
        "conditioning_fidelity": batch["fidelity"].flatten().tolist(),
    }


def inference(level: str, cpu_batch: AirfoilMeshBatch, precision: DTYPE) -> Record:
    warmups, runs = (1, 3) if level == "10" else (2, 5)

    def run() -> Record:
        model = new_model().cuda().eval()
        batch = cuda_batch(cpu_batch)
        with torch.no_grad():
            return timed_runs(lambda: forward(model, batch, precision), warmups, runs)

    return {
        "level": level,
        "mesh": "synthetic" if level == "09" else "largest_pilot_mesh",
        "precision": precision,
        **describe_batch(cpu_batch),
        "warmup_runs": warmups,
        "timed_runs": runs,
        **measured_cuda(f"inference {level} {precision}", run),
    }


def training(
    level: str,
    cpu_batch: AirfoilMeshBatch,
    normalizer: AirfoilNormalizer,
    precision: DTYPE,
    max_nodes: int | None = None,
    proxy: bool = False,
    gradient_checkpointing: bool = False,
) -> Record:
    def run() -> Record:
        model = new_model(gradient_checkpointing=gradient_checkpointing).cuda().train()
        batch = cuda_batch(cpu_batch)
        loss_fn = AirfoilRelL2Loss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, loss_fn, batch, normalizer, precision)
            loss.backward()
            optimizer.step()

        result = timed_runs(step, 2, 5)
        return {
            **result,
            "samples_per_second": 1_000
            * len(batch["n_nodes"])
            / result["median_latency_ms"],
        }

    size = len(cpu_batch["n_nodes"])
    return {
        "level": level,
        "precision": precision,
        "max_nodes": max_nodes,
        "is_proxy": proxy,
        "gradient_checkpointing": gradient_checkpointing,
        "skipped_vram_safety": False,
        **describe_batch(cpu_batch),
        "warmup_runs": 2,
        "timed_runs": 5,
        **measured_cuda(
            f"training {level} bs={size} cap={max_nodes} {precision} ckpt={gradient_checkpointing}",
            run,
        ),
    }


def skipped_vram_safety_row(
    level: str,
    cpu_batch: AirfoilMeshBatch,
    precision: DTYPE,
    ref_peak_gib: float,
    ref_nodes: int,
) -> Record:
    size = len(cpu_batch["n_nodes"])
    padded_nodes = int(cpu_batch["coords"].shape[1])
    gib_per_1k_nodes = ref_peak_gib / (ref_nodes / 1_000.0)
    estimated_gib = gib_per_1k_nodes * (padded_nodes * size / 1_000.0)
    free_gib = torch.cuda.mem_get_info()[0] / GIB
    print(
        f"training {level} bs={size} cap=None {precision} ckpt=False: "
        f"SKIPPED (VRAM safety, est={estimated_gib:.2f} GiB)",
        flush=True,
    )
    return {
        "level": level,
        "precision": precision,
        "max_nodes": None,
        "is_proxy": False,
        "gradient_checkpointing": False,
        "skipped_vram_safety": True,
        "oom": False,
        **describe_batch(cpu_batch),
        "warmup_runs": 0,
        "timed_runs": 0,
        "peak_allocated_gib": None,
        "estimated_peak_allocated_gib": estimated_gib,
        "extrapolation_gib_per_1k_nodes": gib_per_1k_nodes,
        "extrapolation_source": (
            f"Linear scaling from measured un-checkpointed level 05 {precision} bs=1 "
            f"({ref_peak_gib:.3f} GiB at {ref_nodes} nodes)."
        ),
        "skip_reason": (
            f"Un-checkpointed level {level} {precision} bs={size} estimated at "
            f"{estimated_gib:.2f} GiB (> {UNCHECKPOINTED_SAFETY_LIMIT_GIB:.1f} GiB WDDM safety limit)."
        ),
        "free_cuda_before_gib": free_gib,
    }


def pilot(
    level: str,
    samples: dict[str, list[AirfoilSample]],
    normalizer: AirfoilNormalizer,
    precision: DTYPE,
    *,
    gradient_checkpointing: bool = True,
) -> Record:
    train_batches = [make_batch(samples[level][i : i + 2], normalizer) for i in (0, 2)]
    val_level = "05" if level == "08" else "08"

    def validate(
        model: AirfoilTransolver, norm: AirfoilNormalizer
    ) -> tuple[float, float]:
        model.eval()
        torch.cuda.synchronize()
        start = perf_counter()
        with torch.no_grad():
            losses = [
                batch_loss(
                    model,
                    AirfoilRelL2Loss(),
                    cuda_batch(make_batch([sample], norm)),
                    norm,
                    precision,
                ).item()
                for sample in samples[val_level]
            ]
        torch.cuda.synchronize()
        return mean(losses), (perf_counter() - start) * 1_000

    def run() -> Record:
        model = new_model(gradient_checkpointing=gradient_checkpointing).cuda().train()
        batches = [cuda_batch(batch) for batch in train_batches]
        loss_fn = AirfoilRelL2Loss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
        losses, norms, step_ms = [], [], []
        # The first and last losses use the same batch, without skipping any optimizer steps.
        for step in range(20):
            torch.cuda.synchronize()
            start = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(
                model,
                loss_fn,
                batches[step % 2 if step < 19 else 0],
                normalizer,
                precision,
            )
            loss.backward()
            norm = torch.nn.utils.get_total_norm(
                [p.grad for p in model.parameters() if p.grad is not None],
                error_if_nonfinite=True,
            )
            optimizer.step()
            torch.cuda.synchronize()
            step_ms.append((perf_counter() - start) * 1_000)
            losses.append(loss.item())
            norms.append(norm.item())
            print(
                f"pilot {level} step {step + 1:02}: loss={losses[-1]:.6g}", flush=True
            )
        val_before, val_before_ms = validate(model, normalizer)
        start = perf_counter()
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "normalizer": normalizer.to_dict(),
                "config": asdict(model.config),
                "optimizer_steps": 20,
                "precision": precision,
                "gradient_checkpointing": gradient_checkpointing,
                "seed": SEED,
            },
            CHECKPOINT,
        )
        save_ms = (perf_counter() - start) * 1_000
        del model, optimizer, batches
        torch.cuda.empty_cache()
        start = perf_counter()
        saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        fresh_model = AirfoilTransolver(TransolverConfig(**saved["config"]))
        fresh_model.load_state_dict(saved["model"], strict=True)
        fresh_model.cuda()
        restored_normalizer = AirfoilNormalizer.from_dict(saved["normalizer"])
        torch.cuda.synchronize()
        reload_ms = (perf_counter() - start) * 1_000
        val_after, val_after_ms = validate(fresh_model, restored_normalizer)
        delta = abs(val_before - val_after)
        reduction = 1 - losses[-1] / losses[0]
        return {
            "optimizer_steps": len(losses),
            "losses": losses,
            "step_1_loss": losses[0],
            "step_20_loss": losses[-1],
            "relative_reduction": reduction,
            "monotone_nonincreasing": all(
                a >= b for a, b in itertools.pairwise(losses)
            ),
            "meaningful_reduction_threshold": 0.05,
            "validation_delta_threshold": 1e-5,
            "gradient_l2_norms": norms,
            "all_gradients_finite": True,
            "step_latencies_ms": step_ms,
            "val_before": val_before,
            "val_after": val_after,
            "validation_abs_delta": delta,
            "val_before_ms": val_before_ms,
            "val_after_ms": val_after_ms,
            "checkpoint_save_ms": save_ms,
            "checkpoint_reload_ms": reload_ms,
            "checkpoint": CHECKPOINT.relative_to(ROOT).as_posix(),
            "checkpoint_bytes": CHECKPOINT.stat().st_size,
            "passed": reduction >= 0.05 and delta < 1e-5,
        }

    return {
        "train_level": level,
        "precision": precision,
        "gradient_checkpointing": gradient_checkpointing,
        "batch_size": 2,
        "learning_rate": LR,
        "train_batches": [describe_batch(batch) for batch in train_batches],
        "validation_level": val_level,
        "validation_sample_ids": [s.sample_id for s in samples[val_level]],
        "validation_scope": "Cross-level smoke check on the same physical pilot cases; not held out.",
        **measured_cuda(
            f"20-step pilot {level} {precision} ckpt={gradient_checkpointing}", run
        ),
    }


def metadata_stats(path: Path) -> Record:
    nodes: dict[str, list[int]] = defaultdict(list)
    fidelities: dict[str, set[float]] = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            nodes[row["fidelity_id"]].append(int(row["n_nodes"]))
            fidelities[row["fidelity_id"]].add(float(row["fidelity_raw"]))
    return {
        level: {
            "rows": len(values),
            "mean_nodes": mean(values),
            "max_nodes": max(values),
            "fidelity_raw": next(iter(fidelities[level])),
        }
        for level, values in sorted(nodes.items())
    }


def tight(row: Record, cap_gib: float) -> bool:
    if row["oom"] or row.get("skipped_vram_safety", False):
        return True
    peak = row["peak_allocated_gib"]
    if peak is None:
        return True
    effective_limit = min(float(row["free_cuda_before_gib"]), cap_gib)
    return float(peak) >= 0.85 * effective_limit


def extrapolate(
    sizes: Record, stats: Record, training_rows: list[Record], cap_gib: float
) -> Record:
    def runtime(row: Record) -> Record:
        return {
            "benchmark": {
                key: row[key]
                for key in (
                    "level",
                    "precision",
                    "gradient_checkpointing",
                    "batch_size",
                    "max_nodes",
                    "is_proxy",
                    "median_latency_ms",
                    "peak_allocated_gib",
                    "free_cuda_before_gib",
                )
            },
            "minutes": {
                str(steps): steps * row["median_latency_ms"] * 1.25 / 60_000
                for steps in STEPS
            },
        }

    budgets = []
    for triplet in TRIPLETS:
        train_level = triplet[1]
        means = {
            level: Fraction(
                sizes["levels"][level]["total_bytes"],
                sizes["levels"][level]["file_count"],
            )
            for level in triplet
        }
        if any(
            sizes["levels"][level]["file_count"] != stats[level]["rows"]
            for level in triplet
        ):
            raise ValueError("Byte-size index does not cover the pinned metadata rows")
        rows = [
            row
            for row in training_rows
            if row["level"] == train_level
            and not row["oom"]
            and not row.get("skipped_vram_safety", False)
        ]

        def rank(row: Record) -> tuple[bool, bool, int, float]:
            return (
                tight(row, cap_gib),
                row["max_nodes"] is not None and not row["is_proxy"],
                -int(row["batch_size"]),
                float(row["median_latency_ms"]),
            )

        runs = [runtime(row) for row in sorted(rows, key=rank)]
        split_bytes = 96 * means[train_level] + 56 * sum(means.values())
        all_bytes = 152 * sum(means.values())
        budgets.append(
            {
                "levels": triplet,
                "train_level": train_level,
                "mean_nodes_by_level": {
                    level: stats[level]["mean_nodes"] for level in triplet
                },
                "mean_file_bytes_by_level": {
                    level: float(value) for level, value in means.items()
                },
                "train_level_only_plus_all_val_test": {
                    "hdf5_files": 264,
                    "gb_decimal": float(split_bytes / 10**9),
                },
                "all_levels_all_cases": {
                    "hdf5_files": 456,
                    "gb_decimal": float(all_bytes / 10**9),
                },
                "primary_runtime": runs[0] if runs else None,
                "all_successful_runtime_options": runs,
            }
        )
    return {
        "kind": "extrapolation_not_completed_runs",
        "headroom_multiplier": 1.25,
        "split": {"train": 96, "validation": 16, "test": 40},
        "storage_basis": "Exact HDF5 byte means from the pinned repository tree matched to all metadata.csv rows; excludes checkpoints and local caches.",
        "size_index": sizes,
        "runtime_selection": (
            "Prefer non-tight full meshes (or the required level-07 proxy), then larger "
            "batches, then lower median step time. Tight means >=85% of min(free CUDA, 80% VRAM cap)."
        ),
        "triplets": budgets,
    }


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The Stage 2 benchmark requires CUDA with BF16 support")
    torch.cuda.set_per_process_memory_fraction(VRAM_CAP_FRACTION)
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / GIB
    vram_cap_gib = VRAM_CAP_FRACTION * total_vram_gib
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    metadata_path = ROOT / manifest["metadata_file"]["path"]
    stats = metadata_stats(metadata_path)
    samples, norms, loading = load_pilot(manifest)
    inference_rows: list[Record] = []
    training_rows: list[Record] = []
    attempts: list[Record] = []
    report: Record = {
        "status": "running",
        "started_at_utc": datetime.now(UTC).isoformat(),
        "dataset_revision": manifest["dataset_revision"],
        "metadata_csv": manifest["metadata_file"],
        "metadata_levels": stats,
        "seed": SEED,
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "total_vram_gib": total_vram_gib,
            "process_vram_fraction_cap": VRAM_CAP_FRACTION,
            "process_vram_cap_gib": vram_cap_gib,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "hardware_probe": "artifacts/stage2_budget/hardware_env.json",
        },
        "model": asdict(TransolverConfig()),
        "trainable_parameters": count_parameters(new_model()),
        "method": {
            "gpu_memory": (
                "torch.cuda.max_memory_allocated / 1024**3, including model, GPU inputs, "
                "and optimizer state where applicable; not reserved memory. Process VRAM "
                f"is hard-capped via torch.cuda.set_per_process_memory_fraction({VRAM_CAP_FRACTION:.2f}) "
                f"(~{vram_cap_gib:.2f} GiB) so PyTorch raises catchable OutOfMemoryError "
                "instead of exhausting Windows WDDM VRAM."
            ),
            "timing": "Synchronized CPU wall time with CUDA-resident inputs; includes AdamW for training, excludes loading, collation, transfers and gradient checks.",
            "precision": "FP32 with highest matmul precision; BF16 CUDA autocast with FP32 parameters and physical-unit loss.",
            "training": (
                "Reuse the padded largest one or two pilot meshes per level. Benchmarks "
                "both un-checkpointed level 05 (plus safe level 08 bf16 bs=1; unsafe "
                "un-checkpointed level 08 configs > 12 GiB recorded as skipped_vram_safety "
                "via linear scaling from level 05) and gradient-checkpointed training "
                "(use_reentrant=False) for levels 05, 07 proxy, and 08."
            ),
            "io": "Manifest HDF5 loads once in level order using the OS cache as found; RSS is process snapshots, not process peak RSS.",
        },
        "data_loading": loading,
        "inference": inference_rows,
        "training": training_rows,
        "pilot_attempts": attempts,
    }
    write_report(report)
    largest = {
        level: sorted(items, key=lambda s: len(s.coords), reverse=True)
        for level, items in samples.items()
    }
    for level in ("00", "05", "08", "09", "10"):
        batch = (
            synthetic_mesh(
                stats[level]["max_nodes"], level, stats[level]["fidelity_raw"]
            )
            if level == "09"
            else make_batch(largest[level][:1], norms["08"])
        )
        for precision in PRECISIONS:
            inference_rows.append(inference(level, batch, precision))
            write_report(report)

    # 1. Safe un-checkpointed training on level 05.
    level05_bs1_peaks: dict[DTYPE, tuple[float, int]] = {}
    for size in (1, 2):
        batch = make_batch(largest["05"][:size], norms["05"])
        for precision in PRECISIONS:
            row = training(
                "05", batch, norms["05"], precision, gradient_checkpointing=False
            )
            training_rows.append(row)
            if size == 1 and not row["oom"]:
                level05_bs1_peaks[precision] = (
                    float(row["peak_allocated_gib"]),
                    int(row["padded_nodes_per_sample"]),
                )
            write_report(report)

    # 2. Un-checkpointed level 08: skip unsafe fp32 / bs=2 (> 12 GiB) via linear extrapolation;
    # run bf16 bs=1 safely under the 80% VRAM cap if estimated <= 12 GiB.
    for size in (1, 2):
        batch = make_batch(largest["08"][:size], norms["08"])
        padded_nodes = int(batch["coords"].shape[1])
        for precision in PRECISIONS:
            ref_peak, ref_nodes = level05_bs1_peaks[precision]
            est_gib = (ref_peak / (ref_nodes / 1_000.0)) * (
                padded_nodes * size / 1_000.0
            )
            if (
                precision == "fp32"
                or size == 2
                or est_gib > UNCHECKPOINTED_SAFETY_LIMIT_GIB
            ):
                training_rows.append(
                    skipped_vram_safety_row("08", batch, precision, ref_peak, ref_nodes)
                )
            else:
                training_rows.append(
                    training(
                        "08",
                        batch,
                        norms["08"],
                        precision,
                        gradient_checkpointing=False,
                    )
                )
            write_report(report)

    # 3. Gradient-checkpointed training on levels 05, 07 proxy, and 08.
    for size in (1, 2):
        batch = make_batch(largest["05"][:size], norms["05"])
        for precision in PRECISIONS:
            training_rows.append(
                training(
                    "05", batch, norms["05"], precision, gradient_checkpointing=True
                )
            )
            write_report(report)

    proxy_n = round(stats["07"]["mean_nodes"])
    for size in (1, 2):
        batch = make_batch(
            largest["08"][:size], norms["08"], proxy_n, stats["07"]["fidelity_raw"]
        )
        training_rows.append(
            training(
                "07",
                batch,
                norms["08"],
                "bf16",
                max_nodes=proxy_n,
                proxy=True,
                gradient_checkpointing=True,
            )
        )
        write_report(report)

    for size in (1, 2):
        batch = make_batch(largest["08"][:size], norms["08"])
        for precision in PRECISIONS:
            training_rows.append(
                training(
                    "08", batch, norms["08"], precision, gradient_checkpointing=True
                )
            )
            write_report(report)

    # Fallback max_nodes=16000 for checkpointed level 08 bs=2 if any precision OOMed.
    for precision in PRECISIONS:
        bs2_oom = any(
            row["oom"]
            for row in training_rows
            if row["level"] == "08"
            and row["gradient_checkpointing"]
            and row["batch_size"] == 2
            and row["precision"] == precision
        )
        if bs2_oom:
            training_rows.append(
                training(
                    "08",
                    make_batch(largest["08"][:2], norms["08"], 16_000),
                    norms["08"],
                    precision,
                    max_nodes=16_000,
                    gradient_checkpointing=True,
                )
            )
            write_report(report)

    # 4. 20-step pilot training + validation + checkpoint save/reload check (bf16 + ckpt, bs=2).
    for level in ("08", "05"):
        attempts.append(
            pilot(level, samples, norms[level], "bf16", gradient_checkpointing=True)
        )
        write_report(report)
        if not attempts[-1]["oom"]:
            break

    sizes = json.loads(SIZE_INDEX.read_text(encoding="utf-8"))
    if sizes["dataset_revision"] != manifest["dataset_revision"]:
        raise ValueError("Byte-size index must match the pilot dataset revision")
    report.update(
        extrapolations=extrapolate(sizes, stats, training_rows, vram_cap_gib),
        status="completed" if attempts[-1].get("passed") else "pilot_check_failed",
        finished_at_utc=datetime.now(UTC).isoformat(),
    )
    write_report(report)
    print(f"Report: {REPORT}", flush=True)
    if not attempts[-1].get("passed"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
