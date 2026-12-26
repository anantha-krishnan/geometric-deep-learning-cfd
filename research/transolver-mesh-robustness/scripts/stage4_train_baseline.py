"""Train the level-07 Stage 4 baseline from the frozen Stage 3 split."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.download import HF_DATASET_REPO, HF_DATASET_REVISION, file_sha256_and_size
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5

from train import TrainConfig, run_training


def _read_config(filename: str) -> tuple[dict, str]:
    raw = (ROOT / "configs" / filename).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _load_samples(
    manifest: dict, sample_ids: list[str], level: str
) -> list[AirfoilSample]:
    files = {entry["relative_path"]: entry for entry in manifest["files"]}
    samples = []
    for sample_id in sample_ids:
        relative = f"datasets/multi-fidelity-airfoil/{sample_id}/{level}.h5"
        path = ROOT / relative
        expected = files[relative]
        if file_sha256_and_size(path) != (expected["sha256"], expected["bytes"]):
            raise ValueError(f"Mesh does not match the Stage 3 manifest: {path}")
        sample = load_airfoil_hdf5(path)
        if (sample.sample_id, sample.fidelity_id, len(sample.coords)) != (
            sample_id,
            level,
            expected["n_nodes"],
        ):
            raise ValueError(f"Unexpected sample ID, level, or node count: {path}")
        samples.append(sample)
    return samples


def main() -> int:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=defaults.run_id)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--total-steps", type=int, default=defaults.total_steps)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--log-every", type=int, default=defaults.log_every)
    parser.add_argument(
        "--resume", action="store_true", help="Continue from latest_checkpoint.pt"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="Override artifacts/stage4_baseline/<run_id>"
    )
    parser.add_argument(
        "--use-area-quadrature",
        action="store_true",
        default=defaults.use_area_quadrature,
        help="Use normalized nodal areas in slice attention.",
    )
    parser.add_argument(
        "--use-se2-features",
        action="store_true",
        default=defaults.use_se2_features,
        help="Use SE(2)-invariant inputs and predict in the wind frame.",
    )
    parser.add_argument("--quadrature-eps", type=float, default=defaults.quadrature_eps)
    parser.add_argument(
        "--quadrature-sdf-beta",
        type=float,
        default=defaults.quadrature_sdf_beta,
        help="SDF compensation exponent; positive values require --use-area-quadrature.",
    )
    parser.add_argument(
        "--quadrature-sdf-delta",
        type=float,
        default=defaults.quadrature_sdf_delta,
        help="Positive offset for raw SDF in quadrature compensation.",
    )
    parser.add_argument(
        "--coord-scale",
        type=float,
        default=defaults.coord_scale,
        help="Scale coordinates before positional encoding (default: %(default)s).",
    )
    args = parser.parse_args()

    manifest, manifest_hash = _read_config("stage3_split_manifest.json")
    protocol, protocol_hash = _read_config("stage3_eval_protocol.json")
    budget = protocol["training_budget"]
    provenance = protocol["provenance"]
    pinned = (HF_DATASET_REPO, HF_DATASET_REVISION)
    if any(
        (obj["dataset_repo"], obj["dataset_revision"]) != pinned
        for obj in (manifest, provenance)
    ):
        raise ValueError("Stage 3 files do not refer to the pinned airfoil dataset")
    if (
        manifest["levels"]["train"] != defaults.train_level
        or protocol["mesh_levels"]["medium_train"] != defaults.train_level
        or protocol["normalization"]["fit_partition"] != "train"
        or protocol["normalization"]["fit_level"] != defaults.train_level
        or protocol["conditioning"]["strategy"] != "fixed_at_training_level"
        or protocol["conditioning"]["fixed_fidelity_raw"] != defaults.fixed_fidelity
        or budget
        != {
            "train_level": defaults.train_level,
            "optimizer": "AdamW",
            "weight_decay": defaults.weight_decay,
            "scheduler": "OneCycleLR",
            "max_lr": defaults.max_lr,
            "optimizer_steps": defaults.total_steps,
            "batch_size": defaults.batch_size,
            "precision": "bf16" if defaults.use_bf16 else "fp32",
            "gradient_checkpointing": defaults.gradient_checkpointing,
            "node_subsampling": False,
            "eval_every_steps": defaults.eval_every,
            "checkpoint_selection": {
                "metric": "val_total_loss",
                "level": defaults.train_level,
                "mode": "min",
                "loss_module": "AirfoilRelL2Loss",
            },
            "cuda_per_process_memory_fraction": defaults.vram_memory_fraction,
        }
    ):
        raise ValueError("Stage 4 defaults differ from the frozen Stage 3 protocol")

    ids: dict[str, list[str]] = {}
    for partition, count in (("train", 96), ("val", 16)):
        case_ids = [case["sample_id"] for case in manifest["partitions"][partition]]
        if (
            len(case_ids) != count
            or len(set(case_ids)) != count
            or protocol["splits"][f"{partition}_cases"] != count
        ):
            raise ValueError(f"Expected {count} unique {partition} sample IDs")
        ids[partition] = case_ids
    overlap = set(ids["train"]) & set(ids["val"])
    if overlap:
        raise ValueError(f"Training and validation overlap: {sorted(overlap)}")

    config = TrainConfig(
        run_id=args.run_id,
        seed=args.seed,
        total_steps=args.total_steps,
        eval_every=args.eval_every,
        log_every=args.log_every,
        use_area_quadrature=args.use_area_quadrature,
        use_se2_features=args.use_se2_features,
        quadrature_eps=args.quadrature_eps,
        quadrature_sdf_beta=args.quadrature_sdf_beta,
        quadrature_sdf_delta=args.quadrature_sdf_delta,
        coord_scale=args.coord_scale,
    )
    out_dir = args.out_dir or ROOT / "artifacts" / "stage4_baseline" / config.run_id
    print(
        f"Verifying and loading 96 train / 16 validation level-{config.train_level} meshes",
        flush=True,
    )
    train_samples = _load_samples(manifest, ids["train"], config.train_level)
    val_samples = _load_samples(manifest, ids["val"], config.train_level)
    record = run_training(
        config,
        train_samples,
        val_samples,
        out_dir,
        manifest_meta={
            "split_manifest_sha256": manifest_hash,
            "eval_protocol_sha256": protocol_hash,
            "protocol_version": protocol["protocol_version"],
            "dataset_repo": manifest["dataset_repo"],
            "dataset_revision": manifest["dataset_revision"],
            "split_seed": manifest["split_seed"],
            "train_cases": len(train_samples),
            "val_cases": len(val_samples),
            "train_level": config.train_level,
        },
        resume=args.resume,
    )
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
