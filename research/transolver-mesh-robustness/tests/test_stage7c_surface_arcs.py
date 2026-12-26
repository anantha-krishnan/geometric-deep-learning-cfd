"""Synthetic topology, arc weight, and score checks; no data or CUDA."""

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from stage7c_surface_arcs import score, wall_weights


def cycle(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(len(xy))
    edges = np.stack((i, np.roll(i, -1)), axis=1)
    return edges, np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)


class TestWallArcs(TestCase):
    def test_cambered_two_branches_and_clipped_support(self) -> None:
        xy = np.array([[0, 2], [1, 2], [1, 3], [0, 3]])
        edges, lengths = cycle(xy)
        w, status = wall_weights(xy, edges[::-1, ::-1], lengths[::-1])
        self.assertEqual(status, "validated")
        np.testing.assert_allclose(w["mid_upper"][0], [0, 0, 0.315, 0.385])
        np.testing.assert_allclose(w["mid_lower"][0], [0.385, 0.315, 0, 0])
        np.testing.assert_allclose(w["total"][0], [1, 1, 1, 1])
        self.assertAlmostEqual(w["LE"][0].sum(), 1.2)
        self.assertAlmostEqual(w["TE"][0].sum(), 1.4)

    def test_reject_crossing_branches_and_report_absent(self) -> None:
        crossing = np.array([[0, 0], [1, 1], [1, 0], [0, 1]])
        weights, status = wall_weights(crossing, *cycle(crossing))
        self.assertEqual(status, "ambiguous_touching_or_crossing_mid")
        self.assertNotIn("mid_upper", weights)
        small = 0.04 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        weights, status = wall_weights(small, *cycle(small))
        self.assertEqual(status, "absent_mid")
        self.assertEqual(weights["mid"][1], 0)

    def test_error_decomposition_and_zero_reference(self) -> None:
        pred = np.array([[1.0, 0, 0], [3.0, 1e-6, 0]])
        output = score(pred, np.zeros_like(pred), np.ones(2), 20.0)
        p = output["pressure"]
        self.assertEqual((p["sse"], p["dc_sse"], p["centered_sse"]), (10, 8, 2))
        self.assertEqual(p["share_of_total_pressure_sse"], 0.5)
        wss = output["channels"]["wss_x"]
        self.assertTrue(wss["floor_used"])
        self.assertAlmostEqual(wss["relative_l2"], np.sqrt(0.5))
