"""Unit tests for AirfoilTransolver architecture and padding invariance."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from models import AirfoilTransolver, TransolverConfig, count_parameters


def _small_config(*, use_fidelity_cond: bool = True) -> TransolverConfig:
    return TransolverConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=4,
        slice_num=16,
        use_fidelity_cond=use_fidelity_cond,
    )


def test_forward_backward_finite_and_nonzero_gradients() -> None:
    torch.manual_seed(0)
    cfg = _small_config(use_fidelity_cond=True)
    model = AirfoilTransolver(cfg)
    model.train()

    batch_size, n_nodes = 2, 48
    coords = torch.randn(batch_size, n_nodes, cfg.coord_dim)
    features = torch.randn(batch_size, n_nodes, cfg.feature_dim)
    node_mask = torch.ones(batch_size, n_nodes, dtype=torch.bool)
    node_mask[0, 35:] = False
    fidelity = torch.tensor([[0.6], [0.8]], dtype=torch.float32)

    out = model(coords, features, node_mask, fidelity)
    assert out.shape == (batch_size, n_nodes, cfg.out_dim)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0, 35:], torch.zeros_like(out[0, 35:]))

    loss = out[node_mask].pow(2).mean()
    loss.backward()

    grad_norms = [
        p.grad.detach().abs().sum().item()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    assert len(grad_norms) == sum(1 for p in model.parameters() if p.requires_grad)
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert all(g > 0.0 for g in grad_norms)


def test_strict_padding_invariance() -> None:
    torch.manual_seed(42)
    cfg = _small_config(use_fidelity_cond=True)
    model = AirfoilTransolver(cfg)
    model.eval()

    n_valid = 50
    n_padded = 80
    coords_single = torch.randn(1, n_valid, cfg.coord_dim)
    features_single = torch.randn(1, n_valid, cfg.feature_dim)
    mask_single = torch.ones(1, n_valid, dtype=torch.bool)
    fidelity_single = torch.tensor([[0.4]], dtype=torch.float32)

    # Batch sample 0 (padded to 80 with zeros AND non-zero garbage in another check)
    # alongside a distinct sample 1 of full length 80.
    coords_batch = torch.zeros(2, n_padded, cfg.coord_dim)
    features_batch = torch.zeros(2, n_padded, cfg.feature_dim)
    coords_batch[0, :n_valid] = coords_single[0]
    features_batch[0, :n_valid] = features_single[0]
    coords_batch[1] = torch.randn(n_padded, cfg.coord_dim)
    features_batch[1] = torch.randn(n_padded, cfg.feature_dim)

    mask_batch = torch.zeros(2, n_padded, dtype=torch.bool)
    mask_batch[0, :n_valid] = True
    mask_batch[1, :] = True
    fidelity_batch = torch.tensor([[0.4], [0.9]], dtype=torch.float32)

    with torch.no_grad():
        out_single = model(coords_single, features_single, mask_single, fidelity_single)
        out_batch_zero_pad = model(
            coords_batch, features_batch, mask_batch, fidelity_batch
        )

        # Also fill padded slots with large finite non-zero values to verify strict masking.
        coords_dirty = coords_batch.clone()
        features_dirty = features_batch.clone()
        coords_dirty[0, n_valid:] = 123.456
        features_dirty[0, n_valid:] = -789.012
        out_batch_dirty_pad = model(
            coords_dirty, features_dirty, mask_batch, fidelity_batch
        )

    max_diff_zero = (out_single[0] - out_batch_zero_pad[0, :n_valid]).abs().max().item()
    max_diff_dirty = (
        (out_single[0] - out_batch_dirty_pad[0, :n_valid]).abs().max().item()
    )
    assert max_diff_zero < 1e-5, f"Zero-padding max diff {max_diff_zero} >= 1e-5"
    assert max_diff_dirty < 1e-5, f"Non-zero-padding max diff {max_diff_dirty} >= 1e-5"
    assert torch.equal(
        out_batch_zero_pad[0, n_valid:],
        torch.zeros(n_padded - n_valid, cfg.out_dim),
    )


def test_unconditioned_mode_works_cleanly() -> None:
    torch.manual_seed(7)
    cfg = _small_config(use_fidelity_cond=False)
    model = AirfoilTransolver(cfg)
    model.eval()

    coords = torch.randn(2, 40, cfg.coord_dim)
    features = torch.randn(2, 40, cfg.feature_dim)
    node_mask = torch.ones(2, 40, dtype=torch.bool)
    node_mask[1, 25:] = False

    with torch.no_grad():
        out_no_fid = model(coords, features, node_mask)
        out_with_fid = model(
            coords, features, node_mask, fidelity=torch.tensor([[0.2], [0.8]])
        )

    assert out_no_fid.shape == (2, 40, cfg.out_dim)
    assert torch.isfinite(out_no_fid).all()
    assert torch.equal(out_no_fid, out_with_fid)
    assert count_parameters(model) > 0


def test_state_dict_roundtrip_identical_outputs(tmp_path: Path) -> None:
    torch.manual_seed(123)
    cfg = _small_config(use_fidelity_cond=True)
    model_a = AirfoilTransolver(cfg)
    model_a.eval()

    ckpt_path = tmp_path / "airfoil_transolver.pt"
    torch.save(model_a.state_dict(), ckpt_path)

    model_b = AirfoilTransolver(cfg)
    model_b.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model_b.eval()

    coords = torch.randn(2, 32, cfg.coord_dim)
    features = torch.randn(2, 32, cfg.feature_dim)
    node_mask = torch.ones(2, 32, dtype=torch.bool)
    node_mask[0, 20:] = False
    fidelity = torch.tensor([[0.5], [0.7]], dtype=torch.float32)

    with torch.no_grad():
        out_a = model_a(coords, features, node_mask, fidelity)
        out_b = model_b(coords, features, node_mask, fidelity)

    assert torch.equal(out_a, out_b)


def test_gradient_checkpointing_matches_uncheckpointed_outputs_and_gradients() -> None:
    for use_fidelity_cond in (True, False):
        torch.manual_seed(99)
        cfg_plain = TransolverConfig(
            num_layers=2,
            hidden_dim=32,
            num_heads=4,
            slice_num=16,
            use_fidelity_cond=use_fidelity_cond,
            gradient_checkpointing=False,
        )
        cfg_ckpt = TransolverConfig(
            num_layers=2,
            hidden_dim=32,
            num_heads=4,
            slice_num=16,
            use_fidelity_cond=use_fidelity_cond,
            gradient_checkpointing=True,
        )
        model_plain = AirfoilTransolver(cfg_plain).train()
        model_ckpt = AirfoilTransolver(cfg_ckpt).train()
        model_ckpt.load_state_dict(model_plain.state_dict())

        batch_size, n_nodes = 2, 48
        coords = torch.randn(batch_size, n_nodes, cfg_plain.coord_dim)
        features = torch.randn(batch_size, n_nodes, cfg_plain.feature_dim)
        node_mask = torch.ones(batch_size, n_nodes, dtype=torch.bool)
        node_mask[0, 35:] = False
        fidelity = (
            torch.tensor([[0.5], [0.8]], dtype=torch.float32)
            if use_fidelity_cond
            else None
        )

        out_plain = model_plain(coords, features, node_mask, fidelity)
        out_ckpt = model_ckpt(coords, features, node_mask, fidelity)
        max_out_diff = (out_plain - out_ckpt).abs().max().item()
        assert max_out_diff < 1e-5, (
            f"use_fidelity_cond={use_fidelity_cond}: output diff {max_out_diff} >= 1e-5"
        )

        loss_plain = out_plain[node_mask].pow(2).mean()
        loss_ckpt = out_ckpt[node_mask].pow(2).mean()
        loss_plain.backward()
        loss_ckpt.backward()

        for (name, p_plain), (_, p_ckpt) in zip(
            model_plain.named_parameters(), model_ckpt.named_parameters(), strict=True
        ):
            assert p_plain.grad is not None and p_ckpt.grad is not None
            max_grad_diff = (p_plain.grad - p_ckpt.grad).abs().max().item()
            assert max_grad_diff < 1e-5, (
                f"use_fidelity_cond={use_fidelity_cond}, param={name}: "
                f"grad diff {max_grad_diff} >= 1e-5"
            )
