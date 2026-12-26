"""Synthetic tests of pooling maps and same-index token ranking."""

import sys
from pathlib import Path
from unittest import TestCase

import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from stage7c_slice_map import pooling_map, rank_layer


class TestSliceMap(TestCase):
    def test_top_ten_preserves_top_three_and_denominator(self) -> None:
        a = torch.ones(1, 2, 6, 1)
        b = a + torch.arange(12).reshape_as(a)
        maps = torch.zeros(2, 6, 8)
        default = rank_layer(a, b, maps, maps)
        top_ten = rank_layer(a, b, maps, maps, top_k=10)
        self.assertEqual(top_ten["ranked"][:3], default["ranked"])
        self.assertEqual(
            top_ten["layer_relative_drift"], default["layer_relative_drift"]
        )
        self.assertEqual(len(top_ten["ranked"]), 10)
        self.assertEqual(
            [r["token_l2_delta"] for r in top_ten["ranked"]], list(range(11, 1, -1))
        )
        with self.assertRaisesRegex(ValueError, "top_k"):
            rank_layer(a, b, maps, maps, top_k=13)

    def test_uses_assignment_times_measure_with_overlapping_masks(self) -> None:
        assignment = torch.tensor([[[0.5, 0.5, 0], [1, 0, 0]]])
        weights = torch.tensor([0.8, 0.2])
        features = torch.tensor([[0.0, 1, 1, 0, 0, 1], [3.0, 4, 0, 1, 0, 0]])
        mapped = pooling_map(assignment, weights, features)
        torch.testing.assert_close(
            mapped[0, 0], torch.tensor([0.6, 1, 2, 2 / 3, 1 / 3, 0, 2 / 3, 1.8])
        )
        torch.testing.assert_close(
            mapped[0, 1], torch.tensor([0.4, 0, 1, 1, 0, 0, 1, 1])
        )
        self.assertEqual(mapped[0, 2].count_nonzero().item(), 0)

    def test_rank_absolute_drift_with_tie_and_zero_ref(self) -> None:
        a = torch.tensor([[[[8.0], [0.0]], [[1.0], [0.0]]]])
        b = torch.tensor([[[[11.0], [2.0]], [[4.0], [0.0]]]])
        maps = torch.zeros(2, 2, 8)
        rows = rank_layer(a, b, maps, maps)["ranked"]
        self.assertEqual(
            [(r["head"], r["slice"]) for r in rows], [(0, 0), (1, 0), (0, 1)]
        )
        self.assertAlmostEqual(rows[0]["fraction_layer_squared_drift"], 9 / 22)
        self.assertIsNone(rows[2]["token_relative_delta"])
        self.assertIsNone(rows[2]["meshes"]["07"]["centroid_xy_chord"])
