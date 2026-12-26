"""Fast CPU checks for Stage 8A drag attribution and post-SDPA replay."""

import sys
from pathlib import Path
from unittest import TestCase

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from data.hdf5_io import AirfoilSample
from models.transolver import AirfoilTransolver, DiTransolverBlock, TransolverConfig
from physics.forces import integrate_airfoil_forces
from physics.se2_features import SE2FeatureNormalizer
from stage8a_dcd_xray import (
    ORIGIN_ANCHORS,
    Polyline,
    S1Input,
    arc_ids,
    load_vector,
    remap_wall,
    trace_attention,
)


def fixture() -> tuple[AirfoilSample, np.ndarray]:
    # Scramble the edge list and directions. The actual normals stay in edge order.
    xy = np.array(
        [
            [1.0, 0],
            [0.96, 0.015],
            [0.45, 0.14],
            [0.03, 0.06],
            [0.01, 0.0],
            [0.04, -0.07],
            [0.5, -0.12],
            [0.96, -0.018],
            [0.45, 0],
        ]
    )
    loop = np.arange(8)
    edges = np.column_stack((loop, np.roll(loop, -1)))
    direction = xy[edges[:, 1]] - xy[edges[:, 0]]
    length = np.linalg.norm(direction, axis=1)
    normals = np.column_stack((direction[:, 1], -direction[:, 0])) / length[:, None]
    shuffled = np.array([4, 1, 2, 7, 5, 0, 6, 3])
    aero = edges[shuffled].copy()
    aero[::2] = aero[::2, ::-1]
    wall = np.column_stack(
        (
            np.linspace(-2, 1, 8) ** 3,
            np.linspace(0.1, 0.4, 8),
            np.linspace(-0.1, 0.6, 8),
        )
    )
    return (
        AirfoilSample(
            sample_id="synthetic",
            fidelity_id="07",
            coords=xy,
            u_in=np.tile([3.0, 0.3], (9, 1)),
            sdf=np.r_[np.zeros(8), 0.1][:, None],
            normals=np.zeros((9, 2)),
            on_surface=np.r_[np.ones(8), 0][:, None],
            u=np.zeros((9, 2)),
            p=np.r_[wall[:, 0], 0][:, None],
            wss=np.vstack((wall[:, 1:], [0, 0])),
            fidelity_raw=0.7,
            connectivity=np.column_stack((edges, np.full(8, 8))),
            aero_line_connectivity=aero,
            aero_line_length=length[shuffled],
            aero_line_normals=normals[shuffled],
            aero_to_internal=loop,
            cd_openfoam=0.0,
            cl_openfoam=0.0,
            metadata_json={},
            coeff_ref_json=None,
            raw_keys=[],
            raw_dtypes={},
        ),
        wall,
    )


class TestStage8aDragXray(TestCase):
    def test_four_arcs_match_canonical_drag(self) -> None:
        sample, wall = fixture()
        poly = Polyline.from_sample(sample)
        got = poly.arc_drag(wall, 3.0, 5.0)
        self.assertEqual(set(arc_ids(poly.xy[poly.edges].mean(axis=1))), {0, 1, 2, 3})
        self.assertTrue(np.all(np.abs(got) > 0))
        expected = integrate_airfoil_forces(
            sample.p,
            sample.wss,
            sample.aero_to_internal,
            sample.aero_line_connectivity,
            sample.aero_line_length,
            sample.aero_line_normals,
            3.0,
            5.0,
        )
        self.assertLess(abs(got[:, 0].sum() - expected.cd_pressure), 1e-12)
        self.assertLess(abs(got[:, 1].sum() - expected.cd_viscous), 1e-12)
        np.testing.assert_array_equal(
            arc_ids(np.array([[0.05, 0], [0.90, -1], [0.049, 1], [0.901, -1]])),
            [1, 2, 0, 3],
        )

    def test_self_remap_reproduces_native_forces(self) -> None:
        sample, wall = fixture()
        poly = Polyline.from_sample(sample)
        mapped = remap_wall(poly, poly, wall)
        np.testing.assert_array_equal(mapped, wall)
        before, after = (
            load_vector(poly.integrate(v, 3.0, 5.0)) for v in (wall, mapped)
        )
        self.assertLess(float(np.max(np.abs(before - after))), 1e-12)
        perm = np.array([4, 2, 3, 0, 5, 6, 7, 1])
        reordered = Polyline(
            poly.xy[perm], np.argsort(perm)[poly.edges], poly.length, poly.normals
        )
        np.testing.assert_array_equal(remap_wall(poly, reordered, wall), wall[perm])

    def test_s1_frozen_slice_self_injection(self) -> None:
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        sample, _ = fixture()
        norm = SE2FeatureNormalizer(np.zeros(17), np.ones(17), np.zeros(5), np.ones(5))
        inp = S1Input.from_sample(sample, torch.device("cpu"))
        features = inp.features(sample, norm)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(43)
            model = AirfoilTransolver(
                TransolverConfig(
                    feature_dim=17,
                    use_se2_features=True,
                    use_area_quadrature=True,
                    num_layers=12,
                    hidden_dim=16,
                    num_heads=2,
                    slice_num=8,
                    mlp_ratio=2,
                    pos_embed_dim=16,
                    cond_dim=8,
                )
            ).eval()
            block = model.blocks[0]
            assert isinstance(block, DiTransolverBlock)
            bias = block.dit.modulation.bias
            assert bias is not None
            bias.chunk(6)[2].fill_(1.0)
            native = inp.predict(model, norm, features)
            with trace_attention(model) as donor:
                traced = inp.predict(model, norm, features)
            self.assertEqual(list(donor), list(range(12)))
            np.testing.assert_array_equal(native, traced)
            with trace_attention(model, donor=donor):
                replay = inp.predict(model, norm, features)
            self.assertLess(float(np.max(np.abs(native - replay))), 1e-5)
            with trace_attention(model, donor={i: t + 5 for i, t in donor.items()}):
                changed = inp.predict(model, norm, features)
            self.assertGreater(float(np.max(np.abs(native - changed))), 1e-5)
            np.testing.assert_array_equal(native, inp.predict(model, norm, features))

    def test_anchor_pin_changes_only_anchor_features(self) -> None:
        sample, _ = fixture()
        norm = SE2FeatureNormalizer(np.zeros(17), np.ones(17), np.zeros(5), np.ones(5))
        inp = S1Input.from_sample(sample, torch.device("cpu"))
        native, q = inp.features(sample, norm)
        pinned, q_pinned = inp.features(sample, norm, ORIGIN_ANCHORS)
        self.assertTrue(torch.equal(q, q_pinned))
        unchanged = [4, 9, 10, 11, 12, 15, 16]
        self.assertTrue(torch.equal(native[:, :, unchanged], pinned[:, :, unchanged]))
        self.assertFalse(torch.equal(native[:, :, 2], pinned[:, :, 2]))
        self.assertAlmostEqual(float(pinned[0, 4, 2]), float(np.log(2.0)), places=6)
