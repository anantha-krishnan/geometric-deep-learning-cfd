"""Verify S2 gate checks without loading training or held-out samples."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from data.hdf5_io import AirfoilSample

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

import stage5_evaluate_baseline as stage5
import stage8b_train_s2 as stage8b_train
from physics.dimensionless import (
    S2_FEATURE_NAMES,
    S2_SCHEMA_VERSION,
    S2DimensionlessNormalizer,
    reynolds_physics_provenance,
)
from physics.se2_features import SE2_FEATURE_DIM
from train.trainer import python_source_sha256_map

from train import TrainConfig, run_training


def _s2_record_and_checkpoint(run_id: str) -> tuple[dict, dict]:
    config = {
        "run_id": run_id,
        "use_se2_features": True,
        "use_dimensionless_physics": True,
    }
    model_config = {"feature_dim": 17}
    meta = {
        "split_manifest_sha256": stage5._S2_FROZEN_MANIFEST_SHA256,
        "eval_protocol_sha256": stage5._S2_FROZEN_PROTOCOL_SHA256,
        "val_cases": 16,
        "reynolds_physics": reynolds_physics_provenance(),
        "python_source_sha256": python_source_sha256_map(ROOT),
    }
    checkpoint = {
        "config": config,
        "model_config": model_config,
        "step": 25,
        "manifest_meta": meta,
        "s2_normalizer_sha256": "normalizer-digest",
        "sample_ids": {"val": [f"val-{i:02d}" for i in range(16)]},
    }
    record = {
        "run_id": run_id,
        "status": "completed",
        "best_step": 25,
        "config": config,
        "model_config": model_config,
        "manifest_meta": meta,
        "s2_normalizer_sha256": "normalizer-digest",
    }
    return record, checkpoint


def test_s2_test_partition_rejected_before_manifest_access() -> None:
    run_dir = Path("s2-fixture")
    record, checkpoint = _s2_record_and_checkpoint(run_dir.name)
    with (
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "read_text", return_value=json.dumps(record)),
        patch.object(torch, "load", return_value=checkpoint),
        patch.object(
            stage5,
            "_read_json_with_sha256",
            side_effect=AssertionError("manifest must not be accessed"),
        ) as read_manifest,
        pytest.raises(ValueError, match="test evaluation is prohibited"),
    ):
        stage5.run_stage5_evaluation(run_dir, partition="test")
    read_manifest.assert_not_called()


def test_s2_record_and_checkpoint_must_match() -> None:
    run_dir = Path("s2-fixture")
    record, checkpoint = _s2_record_and_checkpoint(run_dir.name)
    checkpoint["config"] = {**checkpoint["config"], "seed": 44}
    with pytest.raises(ValueError, match="record and checkpoint provenance"):
        stage5._validate_s2_record_checkpoint(run_dir, record, checkpoint)

    record, checkpoint = _s2_record_and_checkpoint(run_dir.name)
    record["manifest_meta"]["python_source_sha256"]["src/train/trainer.py"] = "0" * 64
    with pytest.raises(ValueError, match="record and checkpoint provenance"):
        stage5._validate_s2_record_checkpoint(run_dir, record, checkpoint)


def test_s2_normalizer_digest_is_bound_to_both_artifacts(tmp_path) -> None:
    record, checkpoint = _s2_record_and_checkpoint("s2-fixture")
    normalizer = S2DimensionlessNormalizer(
        mode="s2_buckingham_pi",
        schema_version=S2_SCHEMA_VERSION,
        feature_mean=np.zeros(SE2_FEATURE_DIM),
        feature_std=np.ones(SE2_FEATURE_DIM),
        target_mean=np.zeros(5),
        target_std=np.ones(5),
    )
    raw = json.dumps(normalizer.to_dict()).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    record["s2_normalizer_sha256"] = digest
    checkpoint["s2_normalizer_sha256"] = digest
    with patch.object(Path, "read_bytes", return_value=raw):
        loaded, actual_digest = stage5._load_s2_normalizer_verified(
            tmp_path / "s2_normalizer.json", record, checkpoint
        )
    assert actual_digest == digest
    assert loaded.to_dict() == normalizer.to_dict()

    checkpoint["s2_normalizer_sha256"] = "different"
    with (
        patch.object(Path, "read_bytes", return_value=raw),
        pytest.raises(ValueError, match="normalizer digest"),
    ):
        stage5._load_s2_normalizer_verified(
            tmp_path / "s2_normalizer.json", record, checkpoint
        )


def test_s2_val_scope_requires_frozen_hashes_and_exact_sixteen_ids() -> None:
    record, checkpoint = _s2_record_and_checkpoint("s2-fixture")
    val_ids = checkpoint["sample_ids"]["val"]
    manifest = {"partitions": {"val": [{"sample_id": sid} for sid in val_ids]}}
    protocol = {"splits": {"val_cases": 16}}
    assert (
        stage5._validate_s2_val_scope(
            manifest,
            protocol,
            stage5._S2_FROZEN_MANIFEST_SHA256,
            stage5._S2_FROZEN_PROTOCOL_SHA256,
            record["manifest_meta"],
            checkpoint,
        )
        == manifest["partitions"]["val"]
    )

    with pytest.raises(ValueError, match="frozen"):
        stage5._validate_s2_val_scope(
            manifest,
            protocol,
            "wrong-manifest-hash",
            stage5._S2_FROZEN_PROTOCOL_SHA256,
            record["manifest_meta"],
            checkpoint,
        )
    duplicate_manifest = {
        "partitions": {
            "val": [{"sample_id": sid} for sid in [*val_ids[:-1], val_ids[0]]]
        }
    }
    with pytest.raises(ValueError, match="exact recorded val 16"):
        stage5._validate_s2_val_scope(
            duplicate_manifest,
            protocol,
            stage5._S2_FROZEN_MANIFEST_SHA256,
            stage5._S2_FROZEN_PROTOCOL_SHA256,
            record["manifest_meta"],
            checkpoint,
        )


def test_s2_no_verify_checksums_is_rejected_before_manifest_access() -> None:
    run_dir = Path("s2-fixture")
    record, checkpoint = _s2_record_and_checkpoint(run_dir.name)
    with (
        patch.object(Path, "is_file", return_value=True),
        patch.object(Path, "read_text", return_value=json.dumps(record)),
        patch.object(torch, "load", return_value=checkpoint),
        patch.object(
            stage5,
            "_read_json_with_sha256",
            side_effect=AssertionError("manifest must not be accessed"),
        ) as read_manifest,
        pytest.raises(ValueError, match="requires checksum verification"),
    ):
        stage5.run_stage5_evaluation(run_dir, partition="val", verify_checksums=False)
    read_manifest.assert_not_called()


def test_s2_validation_requires_checksum_receipt_for_every_mesh() -> None:
    case = {"sample_id": "00001"}
    relative_paths = [
        f"datasets/multi-fidelity-airfoil/00001/{level}.h5"
        for level in ("00", "07", "09")
    ]
    valid = {
        "files": [
            {"relative_path": path, "sha256": "a" * 64, "bytes": 12}
            for path in relative_paths
        ]
    }
    stage5._validate_s2_file_receipts(valid, [case], ("00", "07", "09"))
    with pytest.raises(ValueError, match="requires a valid receipt"):
        stage5._validate_s2_file_receipts(
            {"files": valid["files"][:-1]}, [case], ("00", "07", "09")
        )


@pytest.mark.parametrize(
    ("cuda_available", "bf16_supported", "message"),
    [
        (False, True, "requires CUDA"),
        (True, False, "native CUDA bf16"),
    ],
)
def test_s2_wrapper_fails_fast_before_reading_configs(
    monkeypatch, cuda_available, bf16_supported, message
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=False: bf16_supported,
    )
    monkeypatch.setattr(
        stage8b_train,
        "_read_config",
        lambda _name: pytest.fail("configuration access must follow CUDA admission"),
    )
    monkeypatch.setattr(
        stage8b_train,
        "run_training",
        lambda *_args, **_kwargs: pytest.fail("training must not start"),
    )

    with pytest.raises(RuntimeError, match=message):
        stage8b_train.main()


@pytest.mark.parametrize(
    ("cuda_available", "native_bf16"),
    [(False, True), (True, False)],
)
def test_s2_trainer_cuda_admission_fails_before_artifacts(
    tmp_path, monkeypatch, cuda_available, native_bf16
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda including_emulation=False: native_bf16,
    )
    config = TrainConfig(
        run_id="s2-device-gate",
        total_steps=1,
        eval_every=1,
        log_every=1,
        batch_size=1,
        device="cuda",
        use_se2_features=True,
        use_dimensionless_physics=True,
    )
    train_sample = cast(
        AirfoilSample, SimpleNamespace(sample_id="train", fidelity_id="07")
    )
    val_sample = cast(AirfoilSample, SimpleNamespace(sample_id="val", fidelity_id="07"))
    output = tmp_path / "must-not-exist"
    expected = "CUDA is unavailable" if not cuda_available else "native CUDA bf16"
    with pytest.raises(RuntimeError, match=expected):
        run_training(config, [train_sample], [val_sample], output)
    assert not output.exists()


def test_verified_normalizer_deserializes_the_exact_hashed_bytes(tmp_path) -> None:
    normalizer = S2DimensionlessNormalizer(
        mode="s2_buckingham_pi",
        schema_version=S2_SCHEMA_VERSION,
        feature_mean=np.zeros(SE2_FEATURE_DIM),
        feature_std=np.ones(SE2_FEATURE_DIM),
        target_mean=np.zeros(5),
        target_std=np.ones(5),
    )
    raw = json.dumps(normalizer.to_dict()).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    changed = json.dumps(
        {**normalizer.to_dict(), "feature_names": ["attacker"] * len(S2_FEATURE_NAMES)}
    ).encode("utf-8")
    path = tmp_path / "s2_normalizer.json"
    with patch.object(Path, "read_bytes", side_effect=[raw, changed]) as read_bytes:
        loaded, actual_digest = S2DimensionlessNormalizer.load_verified_json(
            path, [digest]
        )
    read_bytes.assert_called_once_with()
    assert actual_digest == digest
    assert loaded.to_dict() == normalizer.to_dict()


def test_python_source_map_is_sorted_and_includes_untracked_sources(tmp_path) -> None:
    source_files = {
        "src\\core.py": b"CORE = 1\n",
        "scripts\\stage8b_train_s2.py": b"TRAIN = 2\n",
        "scripts\\stage8b_eval_untracked.py": b"EVAL = 3\n",
    }
    for relative, content in source_files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    result = python_source_sha256_map(tmp_path)
    expected = {
        relative.replace("\\", "/"): hashlib.sha256(content).hexdigest()
        for relative, content in source_files.items()
    }
    assert list(result) == sorted(expected)
    assert result == {key: expected[key] for key in sorted(expected)}
