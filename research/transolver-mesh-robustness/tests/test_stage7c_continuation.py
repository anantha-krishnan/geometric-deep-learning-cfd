"""Synthetic tests of continuation provenance and coverage."""

import sys
from argparse import Namespace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from stage7c_continuation import check_prefix, load_prefix


class TestContinuation(TestCase):
    def test_reject_gap_overlap_and_false_advertisement(self) -> None:
        for actual, advertised in (("ac", "ac"), ("aa", "aa"), ("ab", "ac")):
            with (
                self.subTest(actual=actual, advertised=advertised),
                self.assertRaisesRegex(ValueError, "exact manifest prefix"),
            ):
                check_prefix(
                    [{"sample_id": sid} for sid in actual],
                    list("abc"),
                    list(advertised),
                )

    def test_accept_verified_prefix_and_reject_changed_configuration(self) -> None:
        args = Namespace(resume=Path("prior.json"), resume_sha256="deadbeef")
        prior = {
            "status": "budget_stopped",
            "planned_sample_ids": ["a", "b"],
            "sample_ids": ["a"],
            "per_case": [{"sample_id": "a", "metric": 42}],
            "provenance": {"checkpoint_sha256": "original"},
            "runtime": {"cuda_fraction": 0.16},
            "command_args": ["runner.py", "--max-seconds", "210"],
            "top_k": 10,
        }
        settings = {
            "config": {"top_k": 10},
            "provenance": {"checkpoint_sha256": "original"},
            "runtime": {"cuda_fraction": 0.16},
        }
        with patch(
            "stage7c_continuation._read_json_with_sha256",
            return_value=(prior, "deadbeef"),
        ):
            rows, info = load_prefix(args, ["a", "b"], **settings, budget=210)
            self.assertIsNot(rows, prior["per_case"])
            self.assertEqual(rows, prior["per_case"])
            assert info is not None
            self.assertEqual(info["inherited_sample_ids"], ["a"])
            self.assertEqual(
                list(enumerate(["a", "b"][len(rows) :], start=len(rows))), [(1, "b")]
            )
            with self.assertRaisesRegex(ValueError, "budget differs"):
                load_prefix(args, ["a", "b"], **settings, budget=100)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_prefix(
                    Namespace(resume=args.resume, resume_sha256="other"),
                    ["a", "b"],
                    **settings,
                    budget=210,
                )
            prior["top_k"] = 3
            with self.assertRaisesRegex(ValueError, "top_k"):
                load_prefix(args, ["a", "b"], **settings, budget=210)
