"""Fast CPU regression tests for the Stage 6 intervention and sampling."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from stage6_diagnostic_probes import density_matched_indices, trace_slices


def test_frozen_slice_self_injection_matches_native_output() -> None:
    config = TransolverConfig(
        num_layers=2,
        hidden_dim=16,
        num_heads=2,
        slice_num=8,
        mlp_ratio=2,
        pos_embed_dim=16,
        cond_dim=8,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(43)
        model = AirfoilTransolver(config).eval()
        coords = torch.randn(1, 13, 2)
        features = torch.randn(1, 13, 6)
        mask = torch.arange(13).unsqueeze(0) < 11
        fidelity = torch.tensor([[0.7]])
        args = coords, features, mask, fidelity
        baseline = model(*args)
        with trace_slices(model, entropy=True) as native:
            traced = model(*args)
        assert list(native) == [0, 1]
        assert native[0].pooled.shape == native[0].attended.shape == (1, 2, 8, 8)
        assert (traced - baseline).abs().max().item() < 1e-5
        with trace_slices(model, donor=native):
            replay = model(*args)
        assert (replay - baseline).abs().max().item() < 1e-5

        # Check that supplied tokens enter deslicing, before tiny random DiT gates.
        attention = [m for m in model.modules() if isinstance(m, TransolverAttention)][
            -1
        ]
        readouts: list[torch.Tensor] = []

        def capture(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            readouts.append(inputs[0].detach().clone())

        altered = dict(native)
        altered[1] = replace(native[1], attended=native[1].attended + 1)
        with attention.readout.register_forward_pre_hook(capture):
            model(*args)
            with trace_slices(model, donor=altered):
                model(*args)
        diff = readouts[1] - readouts[0]
        torch.testing.assert_close(diff, mask.unsqueeze(-1).expand_as(diff).float())
        assert torch.equal(model(*args), baseline)
        assert all(
            "forward" not in vars(m)
            for m in model.modules()
            if isinstance(m, TransolverAttention)
        )


def test_density_matching_exact_count_unique_and_preserves_feasible_quotas() -> None:
    ref = np.array([0, 0, 0, 1, 1, 2, 4], dtype=np.int64)
    fine = np.array([0, 1, 1, 1, 2, 2, 2, 4, 4, 144], dtype=np.int64)
    idx = density_matched_indices(ref, fine, np.random.default_rng(202606))
    assert len(idx) == len(np.unique(idx)) == len(ref)
    assert np.array_equal(
        idx, density_matched_indices(ref, fine, np.random.default_rng(202606))
    )
    # Bin 0 is short two nodes: fill from 1 and then 2, not from bin 4 or a different region.
    assert np.array_equal(np.sort(fine[idx]), [0, 1, 1, 1, 2, 2, 4])


def test_density_matching_keeps_exact_bin_histogram_when_feasible() -> None:
    ref = np.array([0, 1, 1, 4], dtype=np.int64)
    fine = np.array([0, 0, 1, 1, 1, 2, 4, 4], dtype=np.int64)
    idx = density_matched_indices(ref, fine, np.random.default_rng(43))
    assert len(idx) == len(np.unique(idx)) == len(ref)
    assert np.array_equal(np.sort(fine[idx]), ref)
