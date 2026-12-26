"""Prepare and train the locked Stage 8B S2 seed-43 candidate."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.download import HF_DATASET_REPO, HF_DATASET_REVISION
from physics.dimensionless import (
    RE_METADATA_ABS_TOL,
    RE_PHYSICAL_REL_TOL,
    U_INF_METADATA_ABS_TOL,
    reynolds_physical_diagnostics,
    reynolds_physics_provenance,
    validate_sample_reynolds,
)
from stage4_train_baseline import _load_samples
from stage8a_evaluate_s1_ood import load_frozen

from train import TrainConfig, run_training

RUN_ID = "s2_dimless_s1_h3_lvl07_seed43"
RUN_DIR = ROOT / "artifacts" / "stage8b_s2" / RUN_ID
PREFLIGHT_PATH = RUN_DIR / "re_physical_reynolds_preflight_v3.json"
FROZEN_MANIFEST_SHA256 = (
    "413a77aa88acc7434650ada52188b4db433c89bfc75b3360e55f654b9872c995"
)
FROZEN_PROTOCOL_SHA256 = (
    "f34080eeab260e4225a0f766842d6664266173068b33f481b116b9f1fa23866f"
)


def _require_cuda_bf16() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 8B S2 requires CUDA; no CPU fallback is permitted")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Stage 8B S2 requires native CUDA bf16 support")


def _read_config(filename: str) -> tuple[dict, str]:
    raw = (ROOT / "configs" / filename).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _validate_protocol(manifest: dict, protocol: dict) -> None:
    if (
        manifest["dataset_repo"],
        manifest["dataset_revision"],
        protocol["provenance"]["dataset_repo"],
        protocol["provenance"]["dataset_revision"],
    ) != (
        HF_DATASET_REPO,
        HF_DATASET_REVISION,
        HF_DATASET_REPO,
        HF_DATASET_REVISION,
    ):
        raise ValueError("Stage 3 files do not refer to the pinned airfoil dataset")
    if (
        tuple(protocol["mesh_levels"]["triplet"]) != ("00", "07", "09")
        or manifest["levels"]["train"] != "07"
        or protocol["mesh_levels"]["medium_train"] != "07"
        or protocol["normalization"]["fit_partition"] != "train"
        or protocol["normalization"]["fit_level"] != "07"
        or protocol["conditioning"]["fixed_fidelity_raw"] != 0.7
    ):
        raise ValueError("Stage 8B requires the frozen level-07 Stage 3 protocol")
    budget = protocol["training_budget"]
    if (
        budget["optimizer_steps"] != 10_000
        or budget["batch_size"] != 2
        or budget["max_lr"] != 3e-4
        or budget["eval_every_steps"] != 500
        or budget["checkpoint_selection"]["metric"] != "val_total_loss"
        or budget["checkpoint_selection"]["level"] != "07"
    ):
        raise ValueError("Stage 8B training budget differs from D030")


def main() -> int:
    _require_cuda_bf16()
    manifest, manifest_hash = _read_config("stage3_split_manifest.json")
    protocol, protocol_hash = _read_config("stage3_eval_protocol.json")
    if (
        manifest_hash != FROZEN_MANIFEST_SHA256
        or protocol_hash != FROZEN_PROTOCOL_SHA256
    ):
        raise ValueError("Stage 3 manifest/protocol SHA differs from the D030 freeze")
    _validate_protocol(manifest, protocol)
    if not PREFLIGHT_PATH.is_file():
        raise FileNotFoundError(
            f"Run the versioned physical-Re preflight before S2 training: "
            f"{PREFLIGHT_PATH}"
        )
    preflight = json.loads(PREFLIGHT_PATH.read_text(encoding="utf-8"))
    max_physical_difference = preflight.get("max_relative_differences", {}).get(
        "metadata_re_vs_physical"
    )
    _, ood_selection, _, _ = load_frozen()

    partition_cases = {
        partition: list(manifest["partitions"][partition])
        for partition in ("train", "val")
    }
    if (
        len(partition_cases["train"]) != 96
        or len(partition_cases["val"]) != 16
        or {c["sample_id"] for c in partition_cases["train"]}
        & {c["sample_id"] for c in partition_cases["val"]}
    ):
        raise ValueError("Stage 8B requires the frozen 96/16 train/val partitions")
    if (
        preflight.get("preflight_schema_version") != 3
        or preflight.get("status") != "complete"
        or preflight.get("test_split_accessed") is not False
        or preflight.get("manifest_sha256") != manifest_hash
        or preflight.get("physical_model") != reynolds_physics_provenance()
        or preflight.get("feature_reynolds_source")
        != reynolds_physics_provenance()["feature_source"]
        or preflight.get("scope", {}).get("train_level_07_ids")
        != [str(case["sample_id"]) for case in partition_cases["train"]]
        or preflight.get("scope", {}).get("val_level_07_ids")
        != [str(case["sample_id"]) for case in partition_cases["val"]]
        or preflight.get("scope", {}).get("ood_ids")
        != [str(case["sample_id"]) for case in ood_selection["selected"]]
        or preflight.get("scope", {}).get("validated_sample_meshes") != 211
        or len(preflight.get("sample_checks", [])) != 211
        or not isinstance(max_physical_difference, (int, float))
        or not math.isfinite(max_physical_difference)
        or max_physical_difference > RE_PHYSICAL_REL_TOL
    ):
        raise ValueError("Physical-Re preflight does not match the frozen S2 gate")
    expected_checks = {
        *(("train", str(case["sample_id"]), "07") for case in partition_cases["train"]),
        *(("val", str(case["sample_id"]), "07") for case in partition_cases["val"]),
        *(
            ("ood", str(case["sample_id"]), level)
            for case in ood_selection["selected"]
            for level in ("00", "07", "09")
        ),
    }
    checked_keys = [
        (row["partition"], str(row["sample_id"]), str(row["level"]))
        for row in preflight["sample_checks"]
    ]
    if len(set(checked_keys)) != 211 or set(checked_keys) != expected_checks:
        raise ValueError("Physical-Re preflight contains unexpected or duplicate IDs")
    preflight_sha256 = hashlib.sha256(PREFLIGHT_PATH.read_bytes()).hexdigest()

    train_samples = _load_samples(
        manifest, [str(case["sample_id"]) for case in partition_cases["train"]], "07"
    )
    val_samples = _load_samples(
        manifest, [str(case["sample_id"]) for case in partition_cases["val"]], "07"
    )
    condition_checks = []
    for partition, cases, samples in (
        ("train", partition_cases["train"], train_samples),
        ("val", partition_cases["val"], val_samples),
    ):
        for case, sample in zip(cases, samples, strict=True):
            metadata_re, speed = validate_sample_reynolds(
                sample,
                expected_reynolds=float(case["reynolds"]),
                expected_u_inf=float(case["u_inf"]),
            )
            physical = reynolds_physical_diagnostics(metadata_re, speed)
            condition_checks.append(
                {
                    "partition": partition,
                    "sample_id": sample.sample_id,
                    "level": sample.fidelity_id,
                    "manifest_reynolds": float(case["reynolds"]),
                    "metadata_reynolds": metadata_re,
                    **physical,
                    "feature_reynolds": physical["derived_reynolds"],
                    "feature_log_reynolds": math.log(physical["derived_reynolds"]),
                    "u_inf_from_u_in": speed,
                    "manifest_u_inf": float(case["u_inf"]),
                }
            )

    config = TrainConfig(
        run_id=RUN_ID,
        seed=43,
        total_steps=10_000,
        eval_every=500,
        log_every=100,
        batch_size=2,
        train_level="07",
        fixed_fidelity=0.7,
        use_area_quadrature=True,
        quadrature_eps=1e-15,
        coord_scale=1000.0,
        quadrature_sdf_beta=1.0,
        quadrature_sdf_delta=1e-4,
        use_se2_features=True,
        use_dimensionless_physics=True,
    )
    record = run_training(
        config,
        train_samples,
        val_samples,
        RUN_DIR,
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
            "re_metadata_validation": {
                "sample_levels": condition_checks,
                "re_absolute_tolerance": RE_METADATA_ABS_TOL,
                "u_inf_absolute_tolerance": U_INF_METADATA_ABS_TOL,
                "re_physical_relative_tolerance": RE_PHYSICAL_REL_TOL,
                "physical_model": reynolds_physics_provenance(),
                "physical_preflight_path": str(PREFLIGHT_PATH),
                "physical_preflight_sha256": preflight_sha256,
                "max_relative_difference_train_val": max(
                    row["re_physical_relative_difference"] for row in condition_checks
                ),
            },
        },
    )
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
