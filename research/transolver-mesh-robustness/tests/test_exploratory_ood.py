"""Focused CPU-only tests of paired OOD reporting."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from evaluate_exploratory_ood import (
    c_flags,
    group_metrics,
    nondimensional_rmse,
    paired_block,
    remaining_cases,
    summarize,
)


class TestExploratoryOod(unittest.TestCase):
    def test_absolute_metrics_use_distinct_velocity_and_pressure_scales(self) -> None:
        raw = {
            "volume_weighted_rmse_ux": 4.0,
            "volume_weighted_rmse_uy": 2.0,
            "volume_weighted_rmse_p": 32.0,
            "surface_weighted_rmse_p": 16.0,
            "surface_weighted_rmse_wss_x": 8.0,
            "surface_weighted_rmse_wss_y": 4.0,
        }
        actual = nondimensional_rmse(raw, 4.0, native=True)
        self.assertEqual(actual["nd_rmse_volume_ux"], 1.0)
        self.assertEqual(actual["nd_rmse_volume_p"], 4.0)
        self.assertEqual(actual["nd_rmse_surface_wss_y"], 0.5)
        self.assertEqual(
            actual,
            nondimensional_rmse(
                {k.replace("weighted_", ""): v for k, v in raw.items()},
                4.0,
                native=False,
            ),
        )
        with self.assertRaises(ValueError):
            nondimensional_rmse(raw, 0.0, native=True)

    def test_high_c_is_preserved_and_deltas_are_case_paired(self) -> None:
        c = {
            "volume_rel_l2": 0.05,
            "surface_rel_l2": 0.0,
            "abs_diff_cd": 0.0,
            "abs_diff_cl": 0.0,
        }
        key = "07_vs_09"
        flags = c_flags({key: c, "00_vs_07": {"volume_rel_l2": 1.0}})
        self.assertEqual(flags, ["volume_rel_l2"])
        rows = [
            {
                "A": {},
                "B": {key: paired_block({"volume_rel_l2": b}, {"volume_rel_l2": h}, c)},
                "high_c_flags": flags,
            }
            for b, h in ((0.08, 0.06), (0.03, 0.04), (0.09, 0.01))
        ]
        block = group_metrics(rows)["B"][key]
        self.assertEqual(block["h3_minus_baseline"]["volume_rel_l2"]["n_negative"], 2)
        self.assertAlmostEqual(
            block["h3_minus_baseline"]["volume_rel_l2"]["median"], -0.02
        )
        self.assertEqual(block["cfd"]["volume_rel_l2"]["n"], 3)

    def test_incomplete_case_is_visible_but_not_pooled(self) -> None:
        selected = [
            {"sample_id": "00001", "group": "tail"},
            {"sample_id": "00002", "group": "tail", "high_c_flags": ["abs_diff_cd"]},
        ]
        checkpoint = {"status": "in_progress", "A": {"00": {}}, "B": {}}
        with (
            patch.object(
                Path, "exists", autospec=True, side_effect=lambda p: p.stem == "00001"
            ),
            patch("evaluate_exploratory_ood.load", return_value=checkpoint),
            patch("evaluate_exploratory_ood.sha256", return_value="test-hash"),
        ):
            summary = summarize(selected, Path("unused"))
        self.assertEqual(summary["status_counts"], {"in_progress": 1, "not_started": 1})
        self.assertEqual(summary["progress"][0]["levels_completed"], ["00"])
        self.assertEqual(summary["progress"][1]["high_c_flags"], ["abs_diff_cd"])
        self.assertEqual(summary["complete_case_paired_metrics"], {"A": {}, "B": {}})

    def test_continuation_reuses_only_complete_cases_in_original_order(self) -> None:
        selected = [
            {"sample_id": sid, "group": "tail"} for sid in ("00003", "00001", "00002")
        ]
        reused = {
            "00003": {
                "path": str(Path("prior") / "cases" / "00003.json"),
                "sha256": "original",
            }
        }
        self.assertEqual(
            [c["sample_id"] for c in remaining_cases(selected, reused)],
            ["00001", "00002"],
        )
        completed = {
            "status": "complete",
            "case": selected[0],
            "A": {},
            "B": {},
            "high_c_flags": [],
        }
        with (
            patch.object(
                Path,
                "exists",
                autospec=True,
                side_effect=lambda p: str(p) == reused["00003"]["path"],
            ),
            patch("evaluate_exploratory_ood.load", return_value=completed),
            patch("evaluate_exploratory_ood.sha256", return_value="original"),
        ):
            summary = summarize(selected, Path("continuation"), reused)
        self.assertEqual(summary["status_counts"], {"complete": 1, "not_started": 2})
        self.assertEqual(summary["progress"][0]["result_sha256"], "original")
        self.assertNotIn("result_path", summary["progress"][1])
        with (
            patch.object(Path, "exists", return_value=True),
            self.assertRaisesRegex(ValueError, "repeated completed case"),
        ):
            summarize(selected, Path("continuation"), reused)
