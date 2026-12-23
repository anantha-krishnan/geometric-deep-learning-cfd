"""Exercise Stage 3 split reproducibility, leakage checks and artifact coverage."""

import json
import re
import sys
from copy import deepcopy
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import ALL_LEVELS, screen_metadata
from src.data.splits import (
    EXCLUDED_PILOT_IDS,
    EXCLUDED_PILOT_NACA_CODES,
    SPLIT_COUNTS,
    TRIPLET,
    build_split,
    parse_naca,
    verify_split_integrity,
)


def _rows(code: str, offset: int) -> dict[str, dict[str, str]]:
    return {
        level: {
            "case_id": f"mf_dataset{offset}_naca{code}_re4e6_aoa1p0",
            "n_nodes": str(1000 + int(level)),
            "cd_openfoam": "0.01",
            "reynolds": str(2e6 + (offset % 37) * 1e5),
            "aoa_deg": str((offset % 20) - 5),
            "u_inf": "61.82",
        }
        for level in ALL_LEVELS
    }


@pytest.fixture
def clean() -> dict[str, dict[str, dict[str, str]]]:
    rows = {
        f"{i:05d}": _rows(f"{1000 + i:04d}" if i % 2 == 0 else f"2{i:04d}", i)
        for i in range(152)
    }
    rows["00201"] = _rows("1000", 201)  # second eligible case for the same shape
    rows["00202"] = _rows("3319", 202)  # pilot shape with a different sample ID
    rows["00829"] = _rows("9876", 203)  # pilot ID even with a different code
    rows["00204"] = _rows("9877", 204)
    rows["00204"]["09"]["n_nodes"] = rows["00204"]["07"]["n_nodes"]
    rows["00205"] = _rows("9878", 205)
    rows["00205"]["10"]["cd_openfoam"] = "0"  # invalid outside the triplet
    return rows


def test_parse_naca_preserves_digits() -> None:
    assert parse_naca("mf_dataset_2_874_naca0012_re4e6_aoa1p0") == ("0012", "4-digit")
    assert parse_naca("mf_dataset409_naca17014_re5e6_aoa1p0") == ("17014", "5-digit")
    for invalid in ("mf_naca123_aoa0", "mf_naca123456_aoa0", "mf_naca0012_naca17014"):
        with pytest.raises(ValueError, match="one NACA code"):
            parse_naca(invalid)


def test_build_split_is_reproducible_and_shape_disjoint(clean) -> None:
    split = build_split(clean, split_seed=202603)
    reordered = {
        sample_id: dict(reversed(list(levels.items())))
        for sample_id, levels in reversed(list(clean.items()))
    }
    assert split == build_split(clean, split_seed=202603) == build_split(reordered)
    assert split["partitions"] != build_split(clean, split_seed=202604)["partitions"]
    verify_split_integrity(split)
    cases = [case for part in split["partitions"].values() for case in part]
    ids = {case["sample_id"] for case in cases}
    codes = {case["naca_code"] for case in cases}
    assert len(ids) == len(codes) == len(cases) == 152
    assert ids.isdisjoint(EXCLUDED_PILOT_IDS | {"00202", "00204", "00205"})
    assert codes.isdisjoint(EXCLUDED_PILOT_NACA_CODES | {"9877", "9878"})
    assert len(ids & {"00000", "00201"}) == 1
    assert split["selection_rule"]["eligible_case_count"] == 153
    for part in split["partitions"].values():
        assert any(case["aoa_deg"] > 10 for case in part)
        assert {case["naca_family"] for case in part} == {"4-digit", "5-digit"}


def test_split_fails_when_not_enough_eligible_shapes(clean) -> None:
    del clean["00001"]
    with pytest.raises(ValueError, match="found 151"):
        build_split(clean)


@pytest.mark.parametrize(
    ("field", "replacement", "error"),
    [
        ("sample_id", "from train", "Duplicate sample_id"),
        ("naca_code", "from train", "Duplicate NACA code"),
        ("sample_id", "00560", "Pilot case or NACA code"),
        ("naca_code", "23114", "Pilot case or NACA code"),
        ("case_id", "other_naca9001_case", "Mismatched NACA metadata"),
    ],
)
def test_verify_rejects_leakage_or_mismatched_metadata(
    clean, field, replacement, error
) -> None:
    manifest = build_split(clean)
    train, val = manifest["partitions"]["train"], manifest["partitions"]["val"]
    val[0][field] = train[0][field] if replacement == "from train" else replacement
    with pytest.raises(ValueError, match=error):
        verify_split_integrity(manifest)


def test_verify_rejects_wrong_count_and_modified_exclusions(clean) -> None:
    manifest = build_split(clean)
    wrong_count = deepcopy(manifest)
    wrong_count["partitions"]["val"].pop()
    with pytest.raises(ValueError, match="Expected 16 cases in val"):
        verify_split_integrity(wrong_count)
    manifest["excluded_pilot_naca_codes"].remove("1211")
    with pytest.raises(ValueError, match="Incorrect pilot exclusions"):
        verify_split_integrity(manifest)


def test_generated_manifest_if_present() -> None:
    path = PROJECT_ROOT / "configs" / "stage3_split_manifest.json"
    if not path.is_file():
        pytest.skip("Stage 3 manifest not generated")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    verify_split_integrity(manifest)
    prefix = "datasets/multi-fidelity-airfoil"
    expected = {
        f"{prefix}/{case['sample_id']}/{level}.h5"
        for name, count in SPLIT_COUNTS.items()
        for case in manifest["partitions"][name][:count]
        for level in (("07",) if name == "train" else TRIPLET)
    }
    files = manifest["files"]
    assert len(files) == len(expected) == 264
    assert {file["relative_path"] for file in files} == expected
    for file in files:
        assert re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
        assert file["bytes"] > 0
        assert 0 < file["n_surface_nodes"] <= file["n_nodes"]
        assert file["cd_openfoam"] > 0

    metadata = PROJECT_ROOT / prefix / "metadata.csv"
    if metadata.is_file():
        screened, _ = screen_metadata(metadata)
        for key, value in build_split(screened).items():
            assert manifest[key] == value
