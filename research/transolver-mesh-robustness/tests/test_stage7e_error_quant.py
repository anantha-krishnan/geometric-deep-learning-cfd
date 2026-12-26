"""Fast CPU regression tests for the Stage 7E causal audit."""

import math
import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from models.transolver import AirfoilTransolver, DiTransolverBlock, TransolverConfig
from stage7e_error_quantification import (
    BUDGET_REGIONS,
    FLOW,
    disjoint_regions,
    error_components,
    log_power_law,
    regional_budget,
    trace_attention,
)


class TestStage7e(TestCase):
    def test_disjoint_budget(self) -> None:
        xy = np.array([[0.25, -0.1], [0.75, 0], [0.75, -0.1], [3, 1], [3, 0]])
        sdf = np.array([0.05, 0.01, 0.04, 1, 1])
        regions, tilted = disjoint_regions(xy, sdf, math.radians(30))
        np.testing.assert_array_equal(np.stack(list(regions.values())).sum(axis=0), 1)
        np.testing.assert_array_equal(
            np.argmax(np.stack(list(regions.values())), axis=0), [0, 0, 1, 2, 3]
        )
        np.testing.assert_array_equal(tilted, [False, False, False, True, False])
        area = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        error = np.array(
            [
                [1.0, 1.0, 4.0],
                [1.0, 2.0, 3.0],
                [1.0, 3.0, 2.0],
                [1.0, 4.0, 1.0],
                [2.0, 0.0, 0.0],
            ]
        )
        budget = regional_budget(error, area, regions, np.array([2.0, 2.0, 3.0]))
        for channel in FLOW:
            self.assertAlmostEqual(
                sum(budget[r]["mse_share_pct"][channel] for r in BUDGET_REGIONS), 100.0
            )
        self.assertAlmostEqual(
            budget["far_field"]["mse_share_pct"]["u_x"], 100 * 20 / 30
        )
        self.assertAlmostEqual(budget["wake_wind"]["rmse_nd"]["u_y"], 2.0)

    def test_power_law_constant_additive_noise(self) -> None:
        speed = np.linspace(30.0, 95.0, 15)
        dimensional = np.full_like(
            speed, np.sqrt(np.mean(np.square([-2.0, 2.0, 2.0, -2.0])))
        )
        dim = log_power_law(speed, dimensional)
        nd = log_power_law(speed, dimensional / speed)
        self.assertEqual(dim["slope"], 0.0)
        self.assertIsNone(dim["r_squared"])
        self.assertAlmostEqual(nd["slope"], -1.0, places=14)
        self.assertAlmostEqual(nd["r_squared"], 1.0, places=14)

    def test_frozen_slice_self_injection_and_intervention(self) -> None:
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(43)
            model = AirfoilTransolver(
                TransolverConfig(
                    num_layers=12,
                    hidden_dim=16,
                    num_heads=2,
                    slice_num=8,
                    mlp_ratio=2,
                    pos_embed_dim=16,
                    cond_dim=8,
                    use_area_quadrature=True,
                )
            ).eval()
            args = (
                torch.randn(1, 9, 2),
                torch.randn(1, 9, 6),
                torch.ones((1, 9), dtype=torch.bool),
                torch.tensor([[0.7]]),
            )
            # Fresh DiT gates are nearly closed; open an attention gate for the negative control.
            block = model.blocks[0]
            assert isinstance(block, DiTransolverBlock)
            bias = block.dit.modulation.bias
            assert bias is not None
            bias.chunk(6)[2].fill_(1.0)
            weights = torch.softmax(torch.arange(9).float()[None], dim=-1)
            native = model(*args, node_weights=weights)
            with trace_attention(model) as donor:
                traced = model(*args, node_weights=weights)
            self.assertEqual(list(donor), list(range(12)))
            self.assertTrue(torch.equal(native, traced))
            with trace_attention(model, donor=donor):
                result = model(*args, node_weights=weights)
            self.assertLess(float((native - result).abs().max()), 1e-5)
            with trace_attention(model, donor={i: v + 5 for i, v in donor.items()}):
                changed = model(*args, node_weights=weights)
            self.assertGreater(float((native - changed).abs().max()), 1e-5)
            self.assertTrue(torch.equal(native, model(*args, node_weights=weights)))

    def test_decomposition_keeps_nonorthogonal_cross_term(self) -> None:
        row = error_components(
            np.array([3.0]), np.array([2.0]), np.array([4.0]), np.array([5.0])
        )
        self.assertEqual(
            (row["E_total"], row["E_slice_drift"], row["E_coord_alias"]),
            (0.75, 0.25, 0.5),
        )
        self.assertAlmostEqual(
            row["slice_squared_share"] + row["coord_squared_share"], 1.0
        )
        self.assertEqual(
            row["E_total"] ** 2,
            row["E_slice_drift"] ** 2 + row["E_coord_alias"] ** 2 + row["cross_term"],
        )
        self.assertEqual(row["metric_b_native_finer_ref"], 0.6)
