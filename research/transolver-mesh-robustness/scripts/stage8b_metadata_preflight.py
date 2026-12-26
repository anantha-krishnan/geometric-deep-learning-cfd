"""Versioned audit of derived physical Re against permitted sample metadata."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data.download import file_sha256_and_size
from data.hdf5_io import load_airfoil_hdf5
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

MANIFEST_PATH = ROOT / "configs" / "stage3_split_manifest.json"
OUTPUT_PATH = (
    ROOT
    / "artifacts"
    / "stage8b_s2"
    / "s2_dimless_s1_h3_lvl07_seed43"
    / "re_physical_reynolds_preflight_v3.json"
)
OOD_MESH_ROOT = ROOT / "artifacts" / "exploratory_cfd_v1" / "hdf5"


def _read_manifest() -> tuple[dict[str, Any], str]:
    raw = MANIFEST_PATH.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _record_condition(
    sample: Any, case: dict[str, Any], partition: str
) -> dict[str, Any]:
    metadata_re, speed = validate_sample_reynolds(
        sample,
        expected_reynolds=float(case["reynolds"]),
        expected_u_inf=float(case["u_inf"]),
    )
    physical = reynolds_physical_diagnostics(metadata_re, speed)
    return {
        "partition": partition,
        "sample_id": sample.sample_id,
        "level": sample.fidelity_id,
        "manifest_reynolds": float(case["reynolds"]),
        "metadata_reynolds": metadata_re,
        **physical,
        "feature_reynolds": physical["derived_reynolds"],
        "feature_log_reynolds": math.log(physical["derived_reynolds"]),
        "re_absolute_difference": abs(metadata_re - float(case["reynolds"])),
        "u_inf_from_u_in": speed,
        "manifest_u_inf": float(case["u_inf"]),
        "u_inf_absolute_difference": abs(speed - float(case["u_inf"])),
    }


def run_preflight() -> dict[str, Any]:
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite metadata preflight: {OUTPUT_PATH}"
        )
    manifest, manifest_sha = _read_manifest()
    train_cases = list(manifest["partitions"]["train"])
    val_cases = list(manifest["partitions"]["val"])
    if len(train_cases) != 96 or len(val_cases) != 16:
        raise ValueError("Unexpected frozen train/val partition sizes")
    if {case["sample_id"] for case in train_cases} & {
        case["sample_id"] for case in val_cases
    }:
        raise ValueError("Train/val sample IDs overlap")

    checks: list[dict[str, Any]] = []
    for partition, cases in (("train", train_cases), ("val", val_cases)):
        samples = _load_samples(
            manifest, [str(case["sample_id"]) for case in cases], "07"
        )
        checks.extend(
            _record_condition(sample, case, partition)
            for sample, case in zip(samples, cases, strict=True)
        )

    _, selection, receipts, _ = load_frozen()
    ood_cases = selection["selected"]
    if len(ood_cases) != 33:
        raise ValueError(f"Expected 33 pinned OOD cases, got {len(ood_cases)}")
    for case in ood_cases:
        sample_id = str(case["sample_id"])
        for level in ("00", "07", "09"):
            path = OOD_MESH_ROOT / sample_id / f"{level}.h5"
            receipt = receipts[sample_id]["files"][level]
            if file_sha256_and_size(path) != (receipt["sha256"], receipt["bytes"]):
                raise ValueError(f"OOD mesh receipt mismatch for {sample_id}/{level}")
            sample = load_airfoil_hdf5(path)
            if (sample.sample_id, sample.fidelity_id) != (sample_id, level):
                raise ValueError(f"OOD mesh identity mismatch for {sample_id}/{level}")
            checks.append(_record_condition(sample, case, "ood"))

    if len(checks) != 211 or any(row["partition"] == "test" for row in checks):
        raise ValueError("Unexpected metadata validation scope")
    result = {
        "preflight_schema_version": 3,
        "status": "complete",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "test_split_accessed": False,
        "manifest_path": str(MANIFEST_PATH),
        "manifest_sha256": manifest_sha,
        "scope": {
            "train_level_07_ids": [str(case["sample_id"]) for case in train_cases],
            "val_level_07_ids": [str(case["sample_id"]) for case in val_cases],
            "ood_ids": [str(case["sample_id"]) for case in ood_cases],
            "ood_levels": ["00", "07", "09"],
            "validated_sample_meshes": len(checks),
        },
        "tolerances": {
            "re_absolute": RE_METADATA_ABS_TOL,
            "u_inf_absolute": U_INF_METADATA_ABS_TOL,
            "re_physical_relative": RE_PHYSICAL_REL_TOL,
        },
        "physical_model": reynolds_physics_provenance(),
        "feature_reynolds_source": reynolds_physics_provenance()["feature_source"],
        "max_absolute_differences": {
            "re": max(row["re_absolute_difference"] for row in checks),
            "u_inf": max(row["u_inf_absolute_difference"] for row in checks),
        },
        "max_relative_differences": {
            "metadata_re_vs_physical": max(
                row["re_physical_relative_difference"] for row in checks
            )
        },
        "sample_checks": checks,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_preflight()
    print(
        f"Re metadata preflight passed: {report['scope']['validated_sample_meshes']} "
        f"train/val/OOD meshes; max relative metadata/physical Re diff="
        f"{report['max_relative_differences']['metadata_re_vs_physical']}; "
        "test files read=0; "
        f"saved {OUTPUT_PATH}"
    )
