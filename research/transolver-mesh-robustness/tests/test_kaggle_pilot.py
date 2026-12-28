"""Verify precision-specific Kaggle pilot parity and its provenance guards."""

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

import kaggle_full_dataset as driver


def test_fp32_pilot_uses_its_own_reference_and_validates_provenance(tmp_path: Path):
    ref = json.loads(
        (ROOT / "configs" / "kaggle_pilot_fp32_reference.json").read_text(
            encoding="utf-8"
        )
    )
    (tmp_path / "bundle.json").write_text(
        json.dumps(
            {
                "source_commit": ref["source_commit"],
                "sha256": {
                    f"{model}/best_checkpoint.pt": ref["checkpoint_sha256"][model]
                    for model in driver.MODELS
                },
            }
        ),
        encoding="utf-8",
    )
    receipt: dict[str, Any] = {
        "case": {"sample_id": "01547"},
        "runtime": {"precision": "fp32"},
        "meshes": ref["meshes"],
        "accuracy": [
            {"model": model, "level": level, **ref["models"][model][level]}
            for model in driver.MODELS
            for level in driver.LEVELS
        ],
    }
    found: dict[str, tuple[Path, dict[str, Any]]] = {
        "01547": (tmp_path, {"receipt": receipt})
    }
    driver.check_pilot(found, tmp_path)

    bad_metric = copy.deepcopy(found)
    bad_metric["01547"][1]["receipt"]["accuracy"][0]["cd_pred"] += 0.003
    with pytest.raises(ValueError, match="FP32 reference"):
        driver.check_pilot(bad_metric, tmp_path)

    bad_mesh = copy.deepcopy(found)
    bad_mesh["01547"][1]["receipt"]["meshes"]["00"]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="provenance"):
        driver.check_pilot(bad_mesh, tmp_path)


def test_bf16_pilot_still_uses_paper_reference(tmp_path: Path):
    metrics = {
        "volume_weighted_rel_l2": 0.25,
        "surface_weighted_rel_l2": 0.05,
        "cd_pred": 0.017,
        "cl_pred": 1.15,
    }
    expected = {
        model: {level: metrics for level in driver.LEVELS} for model in driver.MODELS
    }
    (tmp_path / "pilot_reference.json").write_text(
        json.dumps(expected), encoding="utf-8"
    )
    receipt: dict[str, Any] = {
        "runtime": {"precision": "bf16"},
        "accuracy": [
            {"model": model, "level": level, **metrics}
            for model in driver.MODELS
            for level in driver.LEVELS
        ],
    }
    found: dict[str, tuple[Path, dict[str, Any]]] = {
        "01547": (tmp_path, {"receipt": receipt})
    }
    driver.check_pilot(found, tmp_path)
    found["01547"][1]["receipt"]["accuracy"][0]["cd_pred"] = 0.012
    with pytest.raises(ValueError, match="BF16 paper"):
        driver.check_pilot(found, tmp_path)
