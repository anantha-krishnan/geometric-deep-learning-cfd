"""Fast synthetic CPU checks for stage-7d geometry and observational tracing."""

import math
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from models.transolver import AirfoilTransolver, TransolverConfig
from stage7d_ood_flowzone_and_slice_xray import (
    LAYERS,
    SLICE_REGIONS,
    flow_zones,
    pooling_stats,
    trace_report,
    trace_slices,
)


class TestStage7dXray(TestCase):
    def test_wind_mask_zero_and_positive_aoa(self) -> None:
        theta = math.radians(15)
        c, s = math.cos(theta), math.sin(theta)
        xy = np.array(
            [
                [1, 0],
                [1 + 3 * c, 3 * s],
                [1 + 3 * c, -3 * s],
                [4, 0],
                [1 - 0.2 * c, -0.2 * s],
                [4, 0],
                [1.4, 0.5],
            ]
        )
        sdf = np.array([0.051, 0.051, 0.2, 0.2, 0.2, 0.05, 0.2])
        level = flow_zones(xy, sdf, 0.0)
        np.testing.assert_array_equal(level["wake_horiz"], level["wake_wind"])
        np.testing.assert_array_equal(level["wake_horiz"], [1, 0, 0, 1, 0, 0, 1])
        tilted = flow_zones(xy, sdf, theta)
        np.testing.assert_array_equal(tilted["wake_wind"], [1, 1, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(tilted["near_wall"], [0, 0, 0, 0, 0, 1, 0])
        np.testing.assert_array_equal(tilted["far_field"], [0, 0, 1, 0, 1, 0, 0])

    def test_pooling_mass_and_kish_use_native_weights(self) -> None:
        assignments = torch.tensor([[[[1.0], [1.0], [1.0]]]])
        mask = torch.tensor([[True, True, False]])
        weights = torch.tensor([[1.0, 3.0, 20.0]])
        regions = torch.tensor([[1.0, 0.0, 1.0]])
        baseline = pooling_stats(
            assignments, regions, mask, None, quadrature=False, eps=1e-15
        )
        h3 = pooling_stats(
            assignments, regions, mask, weights, quadrature=True, eps=1e-15
        )
        torch.testing.assert_close(baseline, torch.tensor([1 / (2 + 1e-5), 2.0]))
        torch.testing.assert_close(h3, torch.tensor([0.25, 1.6]))

    def test_tracing_leaves_both_models_exactly_unchanged(self) -> None:
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(43)
            coords, features = torch.randn(1, 9, 2), torch.randn(1, 9, 6)
            mask = torch.ones((1, 9), dtype=torch.bool)
            fidelity = torch.tensor([[0.7]])
            weights = torch.softmax(torch.arange(9).float()[None], dim=-1)
            regions = torch.zeros((len(SLICE_REGIONS), 9))
            regions[0, :2] = 1
            regions[1:3, 2:5] = 1
            regions[3, 5:] = 1
            regions[4, 0] = 1
            for quadrature in (False, True):
                with self.subTest(quadrature=quadrature):
                    model = AirfoilTransolver(
                        TransolverConfig(
                            num_layers=LAYERS,
                            hidden_dim=16,
                            num_heads=2,
                            slice_num=8,
                            mlp_ratio=2,
                            pos_embed_dim=16,
                            cond_dim=8,
                            use_area_quadrature=quadrature,
                        )
                    ).eval()
                    kwargs = {"node_weights": weights} if quadrature else {}
                    args = (coords, features, mask, fidelity)
                    plain = model(*args, **kwargs)
                    with trace_slices(model, regions) as first:
                        traced = model(*args, **kwargs)
                    with trace_slices(model, regions) as second:
                        repeated = model(*args, **kwargs)
                    assert torch.equal(plain, traced) and torch.equal(plain, repeated)
                    assert list(first) == list(range(12))
                    assert first[0].attended.shape == (1, 2, 8, 8)
                    assert first[0].stats.shape == (len(SLICE_REGIONS) + 1,)
                    row = trace_report({"07": first, "09": second})
                    assert set(row["drift"]) == {
                        *(str(i) for i in range(12)),
                        "layer_mean",
                    }
                    assert all(x == 0.0 for x in row["drift"].values())
                    assert torch.equal(model(*args, **kwargs), plain)
