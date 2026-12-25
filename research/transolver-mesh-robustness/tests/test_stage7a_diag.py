"""CPU checks for Stage 7A quadrature diagnostics; no data or checkpoints loaded."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in ("scripts", "src"):
    sys.path.insert(0, str(ROOT / folder))

from models.transolver import AirfoilTransolver, TransolverAttention, TransolverConfig
from stage7a_diagnose_h1 import _slice_statistics, kish_effective_count, trace_slices


def test_kish_effective_count() -> None:
    assert kish_effective_count(np.full(8, 1.0 / 8)) == 8.0
    assert kish_effective_count(np.array([0.75, 0.25, 0.0])) == 1.6
    assert kish_effective_count(np.array([0.0, 1.0, 0.0])) == 1.0


def test_slice_statistics_use_area_and_exclude_masked_nodes() -> None:
    assignments = torch.tensor([[[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]]])
    regions = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
    )
    mask = torch.tensor([[True, True, False]])
    weights = torch.tensor([[0.75, 0.25, 100.0]])
    stats = _slice_statistics(
        assignments, regions, mask, weights, quadrature=True, eps=1e-15
    )
    torch.testing.assert_close(
        stats, torch.tensor([0.75, 0.0, 0.25, 0.75, 0.25, 1.0, 0.0, 1.6])
    )


def test_h1_trace_preserves_exact_model_output() -> None:
    config = TransolverConfig(
        num_layers=2,
        hidden_dim=16,
        num_heads=2,
        slice_num=8,
        mlp_ratio=2,
        pos_embed_dim=16,
        cond_dim=8,
        dropout=0.1,
        attn_dropout=0.1,
        use_area_quadrature=True,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(43)
        model = AirfoilTransolver(config).eval()
        coords = torch.randn(1, 13, 2)
        features = torch.randn(1, 13, 6)
        mask = torch.arange(13).unsqueeze(0) < 11
        weights = torch.logspace(-9, 0, 13).unsqueeze(0)
        weights /= weights.sum()
        regions = torch.stack(
            (mask[0], ~mask[0], torch.zeros_like(mask[0]), mask[0], ~mask[0])
        ).float()
        args = coords, features, mask, torch.tensor([[0.7]]), weights
        for autocast in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                native = model(*args)
                with trace_slices(model, regions) as traced:
                    result = model(*args)
                assert (result - native).abs().max().item() < 1e-5
                assert list(traced) == [0, 1]
                for layer in traced.values():
                    assert layer.attended.shape == (1, 2, 8, 8)
                    assert torch.isfinite(layer.attended).all()
                    torch.testing.assert_close(
                        layer.stats[:5], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0])
                    )
        assert all(
            "forward" not in vars(m)
            for m in model.modules()
            if isinstance(m, TransolverAttention)
        )
