"""Synthetic tests for the validation whitelist and SDPA intervention."""

import sys
from dataclasses import replace
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from data.normalization import AirfoilNormalizer
from eval.metrics import compare_pair_on_common_domain, sample_physical_targets
from eval.remapping import make_common_volume_grid
from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from stage7c_xray_h3 import (
    PAIRS,
    FrozenSDPA,
    pressure_pair_details,
    run_case,
    validation_index,
)
from test_eval import _make_synthetic_airfoil_sample


def _check_whitelist(case: TestCase) -> None:
    ids = [f"{i:05}" for i in range(16)]
    paths = [
        {"relative_path": f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"}
        for sid in [*ids, "99999"]
        for level in ("00", "07", "09")
    ]
    manifest = {
        "partitions": {"val": [{"sample_id": sid} for sid in ids]},
        "files": paths,
    }
    prior = {"partition": "val", "sample_ids": ids}
    _, index = validation_index(manifest, prior)
    assert len(index) == 48
    assert not any("99999" in path for path in index)
    with case.assertRaisesRegex(ValueError, "pinned"):
        validation_index(manifest, {**prior, "sample_ids": list(reversed(ids))})
    with case.assertRaisesRegex(ValueError, "complete"):
        validation_index({**manifest, "files": paths[1:]}, prior)


def _check_replacement(case: TestCase) -> None:
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(43)
        module = TransolverAttention(
            dim=16, num_heads=2, slice_base=8, use_area_quadrature=True
        ).eval()
        x = torch.randn(1, 9, 16)
        weights = torch.softmax(torch.arange(9).float()[None], dim=-1)
        native = module(x, node_weights=weights)
        donor = torch.zeros(1, 2, 8, 8)
        replay = FrozenSDPA([donor])
        with replay:
            replaced = module(x, node_weights=weights)
        assert replay.calls == 1
        assert not torch.equal(native, replaced)
        torch.testing.assert_close(replaced, module.readout(torch.zeros_like(x)))
        torch.testing.assert_close(module(x, node_weights=weights), native)
        with (
            case.assertRaisesRegex(ValueError, "Incompatible"),
            FrozenSDPA([donor.double()]),
        ):
            module(x, node_weights=weights)


class TestXray(TestCase):
    def test_whitelist(self) -> None:
        _check_whitelist(self)

    def test_replacement(self) -> None:
        _check_replacement(self)

    def test_pressure_partition_matches_metric_b_on_mask_and_arc(self) -> None:
        fixture = _make_synthetic_airfoil_sample()
        samples = {lvl: replace(fixture, fidelity_id=lvl) for lvl in ("00", "07", "09")}
        gt = sample_physical_targets(fixture)
        native = {lvl: gt.copy() for lvl in samples}
        replay = {lvl: gt.copy() for lvl in samples}
        native["00"][:, 2] += 3.0
        replay["00"][:, 2] += 1.0 + fixture.coords[:, 0]
        grid, _ = make_common_volume_grid((-1, 2.5), (-1, 1), nx=40, ny=30)
        pairs = {
            f"{a}_vs_{b}": {
                label: compare_pair_on_common_domain(
                    samples[a], f[a], samples[b], f[b], grid
                )
                for label, f in (("native", native), ("frozen_07_sdpa", replay))
            }
            for a, b in PAIRS
        }
        results = pressure_pair_details(samples, native, replay, grid, pairs)
        row = results["00_vs_07"]
        mask = np.unpackbits(
            np.frombuffer(
                bytes.fromhex(row["volume_mask_packbits_hex"]), dtype=np.uint8
            ),
            bitorder="little",
        )[: len(grid)].astype(bool)
        self.assertLess(int(mask.sum()), len(grid))
        self.assertEqual(int(mask.sum()), row["volume_shared_points"])
        self.assertEqual(row["surface_points"], 512)
        for domain in ("volume", "surface"):
            self.assertAlmostEqual(row["native"][domain]["delta_p_bar"], 3)
            self.assertAlmostEqual(row["native"][domain]["centered_rmse"], 0)
            self.assertGreater(row["frozen_07_sdpa"][domain]["centered_rmse"], 0)
        pairs["00_vs_07"]["native"]["volume_rel_l2_p"] = -1.0
        with self.assertRaisesRegex(RuntimeError, "differs from Metric B"):
            pressure_pair_details(samples, native, replay, grid, pairs)

    def test_replay_detail_end_to_end_on_cpu(self) -> None:
        fixture = _make_synthetic_airfoil_sample()
        samples = {lvl: replace(fixture, fidelity_id=lvl) for lvl in ("00", "07", "09")}
        norm = AirfoilNormalizer.fit([fixture])
        grid, _ = make_common_volume_grid((-1, 2.5), (-1, 1), nx=40, ny=30)
        with torch.random.fork_rng(devices=[]):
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
            row = run_case(
                model,
                norm,
                samples,
                torch.device("cpu"),
                grid,
                1,
                1.0,
                1e-4,
                replay_detail=True,
            )
        self.assertEqual(set(row["metric_a_replay"]), {"00", "09"})
        self.assertEqual(max(row["sanity"].values()), 0.0)
        self.assertNotIn("coordinate_jitter_07", row)
        for lvl in ("00", "09"):
            metrics = row["metric_a_replay"][lvl]["paired_replay_minus_native"]
            self.assertAlmostEqual(metrics["abs_err_cd_vs_of"], 0.0)
            self.assertAlmostEqual(metrics["abs_err_cl_vs_gt_reint"], 0.0)
        self.assertAlmostEqual(
            row["consistency"]["00_vs_09"]["frozen_07_sdpa"]["surface_rel_l2_wss_y"],
            0.0,
        )
