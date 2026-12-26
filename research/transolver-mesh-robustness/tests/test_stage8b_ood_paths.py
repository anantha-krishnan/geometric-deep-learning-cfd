"""Verify S2 OOD evaluation accepts the frozen S1 comparison schema."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

import stage8a_evaluate_s1_ood as s1_ood


def test_s2_comparison_accepts_frozen_s1_two_pair_summary() -> None:
    selected = [{"sample_id": f"{i:05d}"} for i in range(33)]
    pair_keys = {f"{a}_vs_{b}" for a, b in s1_ood.PAIRS}
    report = {
        "status": "complete",
        "coverage": {"n_cases": 33, "n_meshes": 99, "levels": list(s1_ood.LEVELS)},
        "provenance": {"s1_h3": {"run_id": s1_ood.RUN.name}},
        "cases": [
            {
                "case": case,
                "A": {level: {"s1_h3": {}} for level in s1_ood.LEVELS},
                "B": {pair: {"s1_h3": {}} for pair in pair_keys},
            }
            for case in selected
        ],
    }
    raw = json.dumps(report).encode()

    with (
        patch.object(Path, "read_bytes", return_value=raw),
        patch.object(
            s1_ood,
            "S1_OOD_SUMMARY_SHA256",
            hashlib.sha256(raw).hexdigest(),
        ),
    ):
        by_id, digest = s1_ood.load_s1_comparison({"selected": selected})

    assert len(by_id) == 33
    assert set(by_id) == {case["sample_id"] for case in selected}
    assert digest == hashlib.sha256(raw).hexdigest()


def test_s1_ood_comparator_hash_is_pinned() -> None:
    with (
        patch.object(Path, "read_bytes", return_value=b"untrusted"),
        pytest.raises(ValueError, match="unexpected SHA-256"),
    ):
        s1_ood.load_s1_comparison({"selected": []})


def test_s2_comparator_rejects_duplicate_case_ids() -> None:
    selected = [{"sample_id": f"{i:05d}"} for i in range(33)]
    report = {
        "status": "complete",
        "coverage": {"n_cases": 33, "n_meshes": 99, "levels": list(s1_ood.LEVELS)},
        "provenance": {"s1_h3": {"run_id": s1_ood.RUN.name}},
        "cases": [
            {
                "case": case,
                "A": {level: {"s1_h3": {}} for level in s1_ood.LEVELS},
                "B": {f"{a}_vs_{b}": {"s1_h3": {}} for a, b in s1_ood.PAIRS},
            }
            for case in [*selected[:-1], selected[0]]
        ],
    }
    raw = json.dumps(report).encode()
    with (
        patch.object(Path, "read_bytes", return_value=raw),
        patch.object(
            s1_ood,
            "S1_OOD_SUMMARY_SHA256",
            hashlib.sha256(raw).hexdigest(),
        ),
        pytest.raises(ValueError, match="provenance/coverage"),
    ):
        s1_ood.load_s1_comparison({"selected": selected})


def test_s2_outputs_refuse_existing_reports() -> None:
    assert s1_ood.RUN_S2 != s1_ood.RUN
    with (
        patch.object(Path, "exists", return_value=True),
        pytest.raises(FileExistsError, match="Refusing to overwrite"),
    ):
        s1_ood._assert_s2_outputs_available((Path("prior.json"), Path("prior.md")))


@pytest.mark.parametrize(
    ("candidate", "run_attribute", "report_stem"),
    [
        ("s1", "RUN", "s1_ood"),
        ("s2", "RUN_S2", "s2_ood"),
    ],
)
def test_default_output_conflict_fails_before_load_or_cuda(
    monkeypatch, tmp_path, candidate, run_attribute, report_stem
) -> None:
    run_dir = tmp_path / f"{candidate}-run"
    out_dir = run_dir / "eval_ood"
    out_dir.mkdir(parents=True)
    (out_dir / f"{report_stem}_summary.json").write_text("prior", encoding="utf-8")
    monkeypatch.setattr(s1_ood, run_attribute, run_dir)
    monkeypatch.setattr(
        s1_ood, "load_frozen", lambda: pytest.fail("inputs must not load")
    )
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: pytest.fail("CUDA must not initialize")
    )
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        s1_ood.main(["--candidate", candidate])


def test_alternate_ood_output_is_permitted_but_write_once(tmp_path) -> None:
    alternate = tmp_path / "alternate"
    out_dir, outputs = s1_ood._output_paths("s1", alternate)
    assert out_dir == alternate
    s1_ood._assert_outputs_available(outputs, "s1")
    outputs[1].parent.mkdir(parents=True)
    outputs[1].write_text("prior", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        s1_ood._assert_outputs_available(outputs, "s1")
