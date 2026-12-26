"""Check cohort construction and upstream NACA identity encoding."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from screen_exploratory_cfd import hdf5_naca, prepare, profile_key


def test_frozen_source_cohort_is_disjoint_and_retains_tail_overlap() -> None:
    plan = prepare()
    assert plan == prepare()
    assert plan["eligible"] == {"cases": 1371, "shapes": 847}
    assert plan["selected_counts"] == {
        "high_aoa": 10,
        "high_re": 5,
        "low_re": 4,
        "thick": 8,
        "approximate_control": 6,
    }
    split = json.loads((ROOT / "configs" / "stage3_split_manifest.json").read_bytes())
    pilot = json.loads((ROOT / "configs" / "stage1_pilot_manifest.json").read_bytes())
    forbidden = pilot["pilot_cases"] + [
        c for part in split["partitions"].values() for c in part
    ]
    for key in ("sample_id", "case_id", "naca_code"):
        selected = {c[key] for c in plan["selected"]}
        assert len(selected) == len(plan["selected"])
        assert selected.isdisjoint(c[key] for c in forbidden)
    profiles = {profile_key(c["naca_code"]) for c in plan["selected"]}
    assert len(profiles) == len(plan["selected"])
    assert profiles.isdisjoint(profile_key(c["naca_code"]) for c in forbidden)
    assert {c["sample_id"] for c in plan["profile_exclusions_no_replacements"]} == {
        "01972",
        "00140",
        "00471",
    }
    assert (
        sum("high_aoa" in c["strictly_beyond_training"] for c in plan["selected"]) == 4
    )
    assert all(
        c["four_digit_nominal_camber_pct"] is None
        for c in plan["selected"]
        if c["naca_family"] == "5-digit"
    )
    assert any(len(c["tail_membership"]) > 1 for c in plan["selected"])


def test_upstream_thickness_is_serialized_as_one_integer() -> None:
    assert hdf5_naca([1, 2, 11]) == "1211"
    assert hdf5_naca([1, 7, 0, 4]) == "17004"
