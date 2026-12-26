"""Full-mesh Stage 4 baseline training, validation, and checkpointing."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, TextIO

import numpy as np
import torch
from data.dataset import (
    AirfoilMeshBatch,
    AirfoilMeshDataset,
    AirfoilMeshItem,
    collate_airfoil_batch,
)
from data.hdf5_io import AirfoilSample
from data.normalization import AirfoilNormalizer
from models.transolver import AirfoilTransolver, TransolverConfig, count_parameters
from physics.dimensionless import (
    S2DimensionlessNormalizer,
    reynolds_physics_provenance,
    rotate_dimensionless_targets_to_lab,
)
from physics.se2_features import SE2_FEATURE_DIM, SE2FeatureNormalizer
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from .losses import AirfoilRelL2Loss

Record = dict[str, Any]
_LOSS_KEYS = ("total_loss", "volume_loss", "surface_loss")
_GIB = 1024**3
_RELOAD_TOLERANCE = 1e-4


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class TrainConfig:
    """The level-07 baseline budget and optimizer settings."""

    run_id: str = "baseline_lvl07_seed43"
    seed: int = 43
    total_steps: int = 10_000
    eval_every: int = 500
    log_every: int = 100
    batch_size: int = 2
    max_lr: float = 3e-4
    weight_decay: float = 1e-8
    pct_start: float = 0.05
    div_factor: float = 25.0
    final_div_factor: float = 1000.0
    grad_clip_norm: float = 1.0
    use_bf16: bool = True
    gradient_checkpointing: bool = True
    vram_memory_fraction: float = 0.80
    train_level: str = "07"
    fixed_fidelity: float = 0.7
    device: str = "cuda"
    use_area_quadrature: bool = False
    quadrature_eps: float = 1e-15
    coord_scale: float = 1000.0
    quadrature_sdf_beta: float = 0.0
    quadrature_sdf_delta: float = 1e-4
    use_se2_features: bool = False
    use_dimensionless_physics: bool = False

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.quadrature_sdf_beta)
            or self.quadrature_sdf_beta < 0.0
        ):
            raise ValueError("quadrature_sdf_beta must be finite and nonnegative")
        if (
            not math.isfinite(self.quadrature_sdf_delta)
            or self.quadrature_sdf_delta <= 0.0
        ):
            raise ValueError("quadrature_sdf_delta must be finite and positive")
        if self.quadrature_sdf_beta > 0.0 and not self.use_area_quadrature:
            raise ValueError(
                "Positive quadrature_sdf_beta requires use_area_quadrature"
            )
        if self.use_dimensionless_physics and not self.use_se2_features:
            raise ValueError("S2 dimensionless physics requires SE(2) features")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch's CPU and CUDA generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def git_provenance(cwd: Path | None = None) -> dict[str, str | bool | None]:
    """Return the commit and dirty flag, or nulls if Git cannot report them."""
    directory = cwd if cwd is not None else Path(__file__).resolve().parents[2]
    result: dict[str, str | bool | None] = {"commit": None, "dirty": None}
    for key, args in (
        ("commit", ["rev-parse", "HEAD"]),
        ("dirty", ["status", "--porcelain", "--untracked-files=normal"]),
    ):
        try:
            output = subprocess.run(
                ["git", "--no-pager", *args],
                cwd=directory,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            continue
        result[key] = output if key == "commit" else bool(output)
    return result


def python_source_sha256_map(project_root: Path | None = None) -> Record:
    """Hash every project-local Python source under ``src`` and ``scripts``."""
    root = (
        project_root.resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    source_files = sorted(
        (
            path
            for folder in ("src", "scripts")
            for path in (root / folder).rglob("*.py")
            if path.is_file()
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }


def _validate_s2_device(config: TrainConfig) -> None:
    device = torch.device(config.device)
    if not config.use_dimensionless_physics or device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("S2 requested CUDA but CUDA is unavailable")
    if not config.use_bf16:
        raise RuntimeError("S2 CUDA training requires native bf16 autocast")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("S2 requires native CUDA bf16 support")


class _NonFiniteError(FloatingPointError):
    """A loss or gradient was nonfinite; the current update must not run."""


def _batch_loss(
    model: AirfoilTransolver,
    batch: AirfoilMeshBatch,
    loss_fn: AirfoilRelL2Loss,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    use_bf16: bool,
    se2_normalizer: SE2FeatureNormalizer | None = None,
    s2_normalizer: S2DimensionlessNormalizer | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    coords, features, mask, fidelity = (
        batch["coords"].to(device),
        batch["features"].to(device),
        batch["node_mask"].to(device),
        batch["fidelity"].to(device),
    )
    model_kwargs = {}
    if getattr(model.config, "use_area_quadrature", False):
        model_kwargs["node_weights"] = batch["node_weights"].to(device)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"
    ):
        prediction: torch.Tensor = model(
            coords, features, mask, fidelity, **model_kwargs
        )
    on_surface = batch["on_surface"].to(device)
    # Denormalize in FP32 outside autocast (as in the Stage 2 benchmark).
    if s2_normalizer is not None:
        if "targets_dimensionless" not in batch or "rot_lab_to_wind" not in batch:
            raise ValueError("S2 loss requires wind targets and lab-frame rotations")
        prediction_dimensionless = s2_normalizer.denormalize_targets(prediction.float())
        rotation = batch["rot_lab_to_wind"].to(device)
        prediction_lab = rotate_dimensionless_targets_to_lab(
            prediction_dimensionless, rotation
        )
        target_lab = rotate_dimensionless_targets_to_lab(
            batch["targets_dimensionless"].to(device), rotation
        )
        loss, physical_parts = loss_fn.forward_physical(
            prediction_lab,
            target_lab,
            on_surface,
            mask,
        )
        values = [physical_parts[key] for key in _LOSS_KEYS]
    elif se2_normalizer is not None:
        if "rot_lab_to_wind" not in batch or "targets_phys" not in batch:
            raise ValueError("SE(2) loss requires rotations and physical targets")
        pred_phys = se2_normalizer.denormalize_and_rotate_targets_to_lab(
            prediction.float(), batch["rot_lab_to_wind"].to(device)
        )
        loss, physical_parts = loss_fn.forward_physical(
            pred_phys, batch["targets_phys"].to(device), on_surface, mask
        )
        values = [physical_parts[key] for key in _LOSS_KEYS]
    else:
        loss, parts = loss_fn.forward(
            prediction, batch["targets"].to(device), on_surface, mask, normalizer
        )
        values = torch.stack(
            (loss.detach(), parts["volume_loss"], parts["surface_loss"])
        ).tolist()
    for name, value in zip(_LOSS_KEYS, values, strict=True):
        if not math.isfinite(value):
            raise _NonFiniteError(f"{name} is nonfinite for {batch['sample_id']}")
    return loss, dict(zip(_LOSS_KEYS, values, strict=True))


@torch.no_grad()
def evaluate_val_loss(
    model: AirfoilTransolver,
    val_loader: DataLoader[AirfoilMeshItem],
    loss_fn: AirfoilRelL2Loss,
    normalizer: AirfoilNormalizer,
    device: torch.device | str,
    use_bf16: bool,
    se2_normalizer: SE2FeatureNormalizer | None = None,
    s2_normalizer: S2DimensionlessNormalizer | None = None,
) -> dict[str, float]:
    """Evaluate full meshes one case at a time and average the case losses."""
    if val_loader.batch_size != 1:
        raise ValueError("Full-mesh validation requires batch_size=1")
    device = torch.device(device)
    started = perf_counter()
    sums = dict.fromkeys(_LOSS_KEYS, 0.0)
    count = 0
    was_training = model.training
    model.eval()
    try:
        for batch in val_loader:
            _, metrics = _batch_loss(
                model,
                batch,
                loss_fn,
                normalizer,
                device,
                use_bf16,
                se2_normalizer,
                s2_normalizer,
            )
            for key, value in metrics.items():
                sums[key] += value
            count += 1
    finally:
        model.train(was_training)
    if not count:
        raise ValueError("Validation requires at least one case")
    return {
        **{f"val_{key}": value / count for key, value in sums.items()},
        "eval_seconds": perf_counter() - started,
    }


def _train_batches(
    dataset: AirfoilMeshDataset, config: TrainConfig, completed_steps: int
) -> Iterator[AirfoilMeshBatch]:
    # An epoch-local generator makes the batch order independent of training RNG
    # and lets a resumed run start directly at the next batch within the epoch.
    batches_per_epoch = math.ceil(len(dataset) / config.batch_size)
    epoch, offset = divmod(completed_steps, batches_per_epoch)
    while True:
        order = torch.randperm(
            len(dataset), generator=torch.Generator().manual_seed(config.seed + epoch)
        ).tolist()
        for start in range(offset * config.batch_size, len(order), config.batch_size):
            yield collate_airfoil_batch(
                [dataset[index] for index in order[start : start + config.batch_size]]
            )
        epoch, offset = epoch + 1, 0


def _train_step(
    model: AirfoilTransolver,
    batch: AirfoilMeshBatch,
    loss_fn: AirfoilRelL2Loss,
    normalizer: AirfoilNormalizer,
    device: torch.device,
    config: TrainConfig,
    optimizer: AdamW,
    se2_normalizer: SE2FeatureNormalizer | None = None,
    s2_normalizer: S2DimensionlessNormalizer | None = None,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = _batch_loss(
        model,
        batch,
        loss_fn,
        normalizer,
        device,
        config.use_bf16,
        se2_normalizer,
        s2_normalizer,
    )
    loss.backward()
    norm = float(
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm).item()
    )
    if not math.isfinite(norm):
        raise _NonFiniteError(f"Gradient norm is nonfinite for {batch['sample_id']}")
    optimizer.step()
    return {**metrics, "grad_norm": norm}


def _rng_state(device: torch.device) -> Record:
    kind, keys, pos, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        # Store NumPy's array as a list so checkpoint loads can use weights_only=True.
        "numpy": (kind, keys.tolist(), pos, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def _restore_rng(state: Record, device: torch.device) -> None:
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state(
        (kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gauss)
    )
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _scheduler(
    optimizer: AdamW, config: TrainConfig, last_epoch: int = -1
) -> OneCycleLR:
    pct_start = config.pct_start
    if pct_start * config.total_steps == 1:
        # A one-step warmup makes PyTorch's first interpolation interval zero.
        pct_start = 0.0
    return OneCycleLR(
        optimizer,
        max_lr=config.max_lr,
        total_steps=config.total_steps,
        pct_start=pct_start,
        div_factor=config.div_factor,
        final_div_factor=config.final_div_factor,
        last_epoch=last_epoch,
    )


def _save_checkpoint(state: Record, path: Path) -> None:
    pending = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, pending)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _write_record(record: Record, path: Path) -> None:
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def _log(
    history: TextIO, event: str, step: int, total_steps: int, metrics: Record
) -> None:
    history.write(
        json.dumps({"event": event, "step": step, **metrics}, allow_nan=False) + "\n"
    )
    history.flush()
    loss = metrics["total_loss" if event == "train" else "val_total_loss"]
    print(f"[{event}] step {step}/{total_steps} loss={loss:.6g}", flush=True)


def run_training(
    config: TrainConfig,
    train_samples: Sequence[AirfoilSample],
    val_samples: Sequence[AirfoilSample],
    out_dir: Path,
    model_config: TransolverConfig | None = None,
    manifest_meta: Record | None = None,
    resume: bool = False,
) -> Record:
    """Train or resume a baseline; return the persisted run record.

    Resuming with the same budget restores the exact schedule. Increasing the
    budget keeps prior updates and repositions OneCycleLR on the longer cycle.
    """
    attempt_start = perf_counter()
    started_at = datetime.now(UTC).isoformat()
    if (
        min(config.total_steps, config.eval_every, config.log_every, config.batch_size)
        <= 0
    ):
        raise ValueError("Step counts, intervals, and batch_size must be positive")
    if not math.isfinite(config.coord_scale) or config.coord_scale <= 0.0:
        raise ValueError("coord_scale must be finite and positive")
    if not train_samples or not val_samples:
        raise ValueError("Training and validation both require at least one case")
    _validate_s2_device(config)
    sample_ids = {
        "train": [sample.sample_id for sample in train_samples],
        "val": [sample.sample_id for sample in val_samples],
    }
    if set(sample_ids["train"]) & set(sample_ids["val"]):
        raise ValueError("Training and validation sample IDs overlap")
    if any(
        sample.fidelity_id != config.train_level
        for samples in (train_samples, val_samples)
        for sample in samples
    ):
        raise ValueError(f"Expected only level {config.train_level} meshes")
    if config.use_dimensionless_physics:
        manifest_meta = {
            **(manifest_meta or {}),
            "reynolds_physics": reynolds_physics_provenance(),
            "python_source_sha256": python_source_sha256_map(),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir.resolve()
    paths = {
        name: out_dir / filename
        for name, filename in (
            ("normalizer", "normalizer.json"),
            ("history", "history.jsonl"),
            ("best_checkpoint", "best_checkpoint.pt"),
            ("latest_checkpoint", "latest_checkpoint.pt"),
            ("run_record", "run_record.json"),
        )
    }
    if config.use_se2_features and not config.use_dimensionless_physics:
        paths["se2_normalizer"] = out_dir / "se2_normalizer.json"
    if config.use_dimensionless_physics:
        paths["s2_normalizer"] = out_dir / "s2_normalizer.json"
    step = best_step = 0
    best_val_loss = math.inf
    previous_elapsed = previous_peak = 0.0
    saved = None
    saved_model_config = None
    if resume:
        required = ["normalizer", "latest_checkpoint"]
        if config.use_dimensionless_physics:
            required.append("s2_normalizer")
        elif config.use_se2_features:
            required.append("se2_normalizer")
        for key in required:
            if not paths[key].is_file():
                raise FileNotFoundError(f"Cannot resume without {paths[key]}")
        saved = torch.load(
            paths["latest_checkpoint"], map_location="cpu", weights_only=True
        )
        mutable = {"total_steps", "eval_every", "log_every"}
        saved_config = {
            "use_area_quadrature": TrainConfig.use_area_quadrature,
            "use_se2_features": TrainConfig.use_se2_features,
            "use_dimensionless_physics": TrainConfig.use_dimensionless_physics,
            "quadrature_eps": TrainConfig.quadrature_eps,
            "coord_scale": TrainConfig.coord_scale,
            "quadrature_sdf_beta": TrainConfig.quadrature_sdf_beta,
            "quadrature_sdf_delta": TrainConfig.quadrature_sdf_delta,
            **saved["config"],
        }
        if any(
            saved_config[k] != v for k, v in asdict(config).items() if k not in mutable
        ):
            raise ValueError("Resume config differs from the saved training config")
        if saved["sample_ids"] != sample_ids or (
            manifest_meta is not None and saved["manifest_meta"] != manifest_meta
        ):
            raise ValueError(
                "Resume sample order or manifest provenance differs from the checkpoint"
            )
        manifest_meta = saved["manifest_meta"]
        step, best_step, best_val_loss = (
            saved["step"],
            saved["best_step"],
            saved["best_val_loss"],
        )
        if config.total_steps < saved["scheduler"]["total_steps"]:
            raise ValueError("The saved training budget cannot be reduced on resume")
        started_at = saved["started_at"]
        previous_elapsed, previous_peak = (
            saved["elapsed_seconds"],
            saved["peak_vram_gib"],
        )
        saved_model_config = TransolverConfig(**saved["model_config"])
        if model_config is None:
            model_config = saved_model_config
    else:
        if any(path.exists() for path in paths.values()):
            raise FileExistsError(
                f"Run artifacts already exist in {out_dir}; use --resume or a new output directory"
            )

    if model_config is None:
        model_config = (
            TransolverConfig(
                coord_scale=config.coord_scale,
                use_area_quadrature=True,
                quadrature_eps=config.quadrature_eps,
            )
            if config.use_area_quadrature
            else TransolverConfig(coord_scale=config.coord_scale)
        )
        if config.use_se2_features:
            model_config = replace(
                model_config, use_se2_features=True, feature_dim=SE2_FEATURE_DIM
            )
    model_config = replace(
        model_config, gradient_checkpointing=config.gradient_checkpointing
    )
    if config.use_se2_features != model_config.use_se2_features:
        raise ValueError("Training and model configs must agree on use_se2_features")
    if config.quadrature_sdf_beta > 0.0 and not model_config.use_area_quadrature:
        raise ValueError("Positive quadrature_sdf_beta requires model area quadrature")
    if saved_model_config is not None and saved_model_config != model_config:
        raise ValueError("Resume model config differs from the checkpoint")
    se2_normalizer = None
    s2_normalizer = None
    s2_normalizer_sha256 = None
    if resume:
        if saved is None:
            raise RuntimeError("Resume requested without a loaded checkpoint")
        normalizer = AirfoilNormalizer.load_json(paths["normalizer"])
        if config.use_dimensionless_physics:
            s2_normalizer, s2_normalizer_sha256 = (
                S2DimensionlessNormalizer.load_verified_json(
                    paths["s2_normalizer"],
                    [saved.get("s2_normalizer_sha256")],
                )
            )
        elif config.use_se2_features:
            se2_normalizer = SE2FeatureNormalizer.load_json(paths["se2_normalizer"])
    else:
        normalizer = AirfoilNormalizer.fit(train_samples)
        normalizer.save_json(paths["normalizer"])
        if config.use_dimensionless_physics:
            s2_normalizer = S2DimensionlessNormalizer.fit(train_samples)
            s2_normalizer.save_json(paths["s2_normalizer"])
            s2_normalizer_sha256 = _sha256_file(paths["s2_normalizer"])
        elif config.use_se2_features:
            se2_normalizer = SE2FeatureNormalizer.fit(train_samples)
            se2_normalizer.save_json(paths["se2_normalizer"])

    provenance = git_provenance()
    device = torch.device(config.device)
    if (
        device.type == "cuda"
        and not config.use_dimensionless_physics
        and not torch.cuda.is_available()
    ):
        print("CUDA unavailable; using CPU in FP32", flush=True)
        device = torch.device("cpu")
    on_cuda = device.type == "cuda"
    if on_cuda:
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_per_process_memory_fraction(config.vram_memory_fraction, device)
        torch.cuda.reset_peak_memory_stats(device)

    def elapsed() -> float:
        return previous_elapsed + perf_counter() - attempt_start

    def peak_vram() -> float:
        peak = torch.cuda.max_memory_allocated(device) / _GIB if on_cuda else 0.0
        return max(previous_peak, peak)

    seed_everything(config.seed)

    def make_dataset(
        samples: Sequence[AirfoilSample],
        se2: SE2FeatureNormalizer | None,
        s2: S2DimensionlessNormalizer | None,
    ) -> AirfoilMeshDataset:
        return AirfoilMeshDataset(
            samples,
            normalizer,
            max_nodes=None,
            fixed_fidelity=config.fixed_fidelity,
            quadrature_sdf_beta=config.quadrature_sdf_beta,
            quadrature_sdf_delta=config.quadrature_sdf_delta,
            se2_normalizer=se2,
            s2_normalizer=s2,
        )

    def make_val_loader(
        se2: SE2FeatureNormalizer | None,
        s2: S2DimensionlessNormalizer | None,
    ) -> DataLoader[AirfoilMeshItem]:
        return DataLoader(
            make_dataset(val_samples, se2, s2),
            batch_size=1,
            shuffle=False,
            collate_fn=collate_airfoil_batch,
            generator=torch.Generator().manual_seed(config.seed),
        )

    train_set = make_dataset(train_samples, se2_normalizer, s2_normalizer)
    val_loader = make_val_loader(se2_normalizer, s2_normalizer)
    model = AirfoilTransolver(model_config).to(device)
    loss_fn = AirfoilRelL2Loss()
    optimizer = AdamW(
        model.parameters(), lr=config.max_lr, weight_decay=config.weight_decay
    )
    scheduler = _scheduler(optimizer, config)
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if config.total_steps == saved["scheduler"]["total_steps"]:
            scheduler.load_state_dict(saved["scheduler"])
        else:
            scheduler = _scheduler(optimizer, config, last_epoch=step - 1)
        if best_step == step:
            # Repair an interruption between writing latest and promoting it to best.
            _save_checkpoint(saved, paths["best_checkpoint"])
        elif not paths["best_checkpoint"].is_file():
            raise FileNotFoundError(
                f"Cannot verify the previous best: {paths['best_checkpoint']}"
            )
        _restore_rng(saved["rng_states"], device)
        del saved

    record: Record = {
        "status": "running",
        "run_id": config.run_id,
        "started_at": started_at,
        "ended_at": None,
        "config": asdict(config),
        "model_config": asdict(model_config),
        "trainable_parameters": count_parameters(model),
        "git": provenance,
        "manifest_meta": manifest_meta,
        **(
            {"s2_normalizer_sha256": s2_normalizer_sha256}
            if s2_normalizer_sha256 is not None
            else {}
        ),
        "hardware": {
            "device": str(device),
            "precision": "bf16" if config.use_bf16 and on_cuda else "fp32",
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(device) if on_cuda else None,
            "gpu_total_vram_gib": torch.cuda.get_device_properties(device).total_memory
            / _GIB
            if on_cuda
            else None,
        },
        "step": step,
        "best_step": best_step,
        "best_val_loss": best_val_loss if best_step else None,
        "reloaded_val_total_loss": None,
        "reload_abs_diff": None,
        "peak_vram_gib": peak_vram(),
        "wall_clock_seconds": elapsed(),
        "artifact_paths": {key: str(path) for key, path in paths.items()},
    }
    _write_record(record, paths["run_record"])

    phase = "train"
    current_step = step
    try:
        model.train()
        batches = _train_batches(train_set, config, step)
        with paths["history"].open("a", encoding="utf-8") as history:
            for current_step in range(step + 1, config.total_steps + 1):
                phase = "train"
                lr = float(scheduler.get_last_lr()[0])
                metrics = _train_step(
                    model,
                    next(batches),
                    loss_fn,
                    normalizer,
                    device,
                    config,
                    optimizer,
                    se2_normalizer,
                    s2_normalizer,
                )
                scheduler.step()
                step = current_step
                if step % config.log_every == 0:
                    _log(
                        history,
                        "train",
                        step,
                        config.total_steps,
                        {**metrics, "lr": lr},
                    )
                if step % config.eval_every != 0 and step != config.total_steps:
                    continue

                phase = "validation"
                val = evaluate_val_loss(
                    model,
                    val_loader,
                    loss_fn,
                    normalizer,
                    device,
                    config.use_bf16,
                    se2_normalizer,
                    s2_normalizer,
                )
                is_best = val["val_total_loss"] < best_val_loss
                if is_best:
                    best_step, best_val_loss = step, val["val_total_loss"]
                _log(
                    history,
                    "val",
                    step,
                    config.total_steps,
                    {**val, "is_best": is_best},
                )
                state = {
                    "config": record["config"],
                    "model_config": record["model_config"],
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                    "best_step": best_step,
                    "best_val_loss": best_val_loss,
                    "elapsed_seconds": elapsed(),
                    "started_at": started_at,
                    "peak_vram_gib": peak_vram(),
                    "rng_states": _rng_state(device),
                    "sample_ids": sample_ids,
                    "manifest_meta": manifest_meta,
                    **(
                        {"s2_normalizer_sha256": s2_normalizer_sha256}
                        if s2_normalizer_sha256 is not None
                        else {}
                    ),
                }
                _save_checkpoint(state, paths["latest_checkpoint"])
                if is_best:
                    _save_checkpoint(state, paths["best_checkpoint"])
                del state

        phase = "best checkpoint verification"
        del scheduler, optimizer, model
        best = torch.load(
            paths["best_checkpoint"], map_location="cpu", weights_only=True
        )
        if (
            s2_normalizer_sha256 is not None
            and best.get("s2_normalizer_sha256") != s2_normalizer_sha256
        ):
            raise ValueError("Best checkpoint S2 normalizer digest mismatch")
        if s2_normalizer_sha256 is not None:
            s2_normalizer, _ = S2DimensionlessNormalizer.load_verified_json(
                paths["s2_normalizer"],
                [s2_normalizer_sha256, best.get("s2_normalizer_sha256")],
            )
        reloaded = AirfoilTransolver(TransolverConfig(**best["model_config"]))
        reloaded.load_state_dict(best["model"])
        del best
        reloaded.to(device)
        if s2_normalizer is not None:
            del val_loader
            val_loader = make_val_loader(None, s2_normalizer)
        elif se2_normalizer is not None:
            se2_normalizer = SE2FeatureNormalizer.load_json(paths["se2_normalizer"])
            # Rebuild cached validation features using the serialized statistics.
            del val_loader
            val_loader = make_val_loader(se2_normalizer, None)
        val = evaluate_val_loss(
            reloaded,
            val_loader,
            loss_fn,
            normalizer,
            device,
            config.use_bf16,
            se2_normalizer,
            s2_normalizer,
        )
        diff = abs(val["val_total_loss"] - best_val_loss)
        record.update(
            status="completed"
            if diff < _RELOAD_TOLERANCE
            else "failed_reload_verification",
            reloaded_val_total_loss=val["val_total_loss"],
            reload_abs_diff=diff,
        )
    except _NonFiniteError as exc:
        record.update(
            status="failed_nonfinite",
            failed_step=current_step,
            failure_reason=f"{phase}: {exc}",
        )

    record.update(
        ended_at=datetime.now(UTC).isoformat(),
        step=step,
        best_step=best_step,
        best_val_loss=best_val_loss if best_step else None,
        peak_vram_gib=peak_vram(),
        wall_clock_seconds=elapsed(),
    )
    _write_record(record, paths["run_record"])
    print(
        f"[{record['status']}] {config.run_id}: step={step}, best_step={best_step}",
        flush=True,
    )
    return record
