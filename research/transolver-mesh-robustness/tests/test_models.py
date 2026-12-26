"""Unit tests for AirfoilTransolver architecture and padding invariance."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from models import (
    AirfoilTransolver,
    TransolverAttention,
    TransolverConfig,
    count_parameters,
)


def _assert_raises_value_error(fn: object, match: str) -> None:
    if not callable(fn):
        raise TypeError("fn must be callable")
    try:
        fn()
    except ValueError as exc:
        assert match in str(exc), f"Expected {match!r} in {str(exc)!r}"
    else:
        raise AssertionError(f"Expected ValueError matching {match!r}, none raised.")


def _small_config(
    *,
    use_fidelity_cond: bool = True,
    use_area_quadrature: bool = False,
    gradient_checkpointing: bool = False,
) -> TransolverConfig:
    return TransolverConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=4,
        slice_num=16,
        use_fidelity_cond=use_fidelity_cond,
        use_area_quadrature=use_area_quadrature,
        gradient_checkpointing=gradient_checkpointing,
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


def test_area_quadrature_disabled_matches_baseline_exact() -> None:
    # Full default architecture must add zero trainable parameters.
    full_base = AirfoilTransolver(TransolverConfig(use_area_quadrature=False))
    full_quad = AirfoilTransolver(TransolverConfig(use_area_quadrature=True))
    assert count_parameters(full_base) == 9_298_869
    assert count_parameters(full_quad) == count_parameters(full_base)

    torch.manual_seed(11)
    cfg_base = _small_config(use_fidelity_cond=True, use_area_quadrature=False)
    cfg_quad = _small_config(use_fidelity_cond=True, use_area_quadrature=True)
    model_base = AirfoilTransolver(cfg_base).eval()
    model_quad = AirfoilTransolver(cfg_quad).eval()
    assert count_parameters(model_base) == count_parameters(model_quad)

    coords = torch.randn(2, 36, cfg_base.coord_dim)
    features = torch.randn(2, 36, cfg_base.feature_dim)
    node_mask = torch.ones(2, 36, dtype=torch.bool)
    node_mask[1, 24:] = False
    fidelity = torch.tensor([[0.4], [0.9]], dtype=torch.float32)
    node_weights = torch.rand(2, 36, dtype=torch.float32) + 1e-3

    with torch.no_grad():
        out_none = model_base(coords, features, node_mask, fidelity)
        out_with_weights = model_base(
            coords, features, node_mask, fidelity, node_weights=node_weights
        )

    assert torch.equal(out_none, out_with_weights)

    _assert_raises_value_error(
        lambda: TransolverConfig(quadrature_eps=0.0), "quadrature_eps"
    )
    _assert_raises_value_error(
        lambda: model_quad(coords, features, node_mask, fidelity, node_weights=None),
        "node_weights",
    )
    _assert_raises_value_error(
        lambda: model_quad(
            coords,
            features,
            node_mask,
            fidelity,
            node_weights=node_weights.unsqueeze(-1),
        ),
        "node_weights",
    )


def test_area_quadrature_fp32_matches_fp64_at_1e12_wall_scale() -> None:
    torch.manual_seed(23)
    dim, num_heads, slice_base = 16, 2, 4
    head_dim = dim // num_heads
    attn = TransolverAttention(
        dim=dim,
        num_heads=num_heads,
        slice_base=slice_base,
        use_area_quadrature=True,
        quadrature_eps=1e-15,
    ).eval()

    # Configure x_proj and slice_proj so slice 0 focuses exclusively on near-wall
    # nodes (weight 1e-12) while slices 1..3 focus on far-field nodes (weight 1e-2).
    # Zero out the slice-selector channels in fx_proj so fx_mid remains O(1).
    with torch.no_grad():
        attn.temperature.fill_(0.25)
        attn.x_proj.weight.copy_(torch.eye(dim))
        attn.x_proj.bias.zero_()
        attn.slice_proj.weight.zero_()
        attn.slice_proj.bias.zero_()
        for s in range(slice_base):
            attn.slice_proj.weight[s, s] = 1.0
        for h in range(num_heads):
            base = h * head_dim
            attn.fx_proj.weight[:, base : base + slice_base] = 0.0

    batch_size, n_wall, n_far = 2, 4, 8
    n_nodes = n_wall + n_far
    x = torch.randn(batch_size, n_nodes, dim, dtype=torch.float32)
    for h in range(num_heads):
        base = h * head_dim
        # Near-wall nodes: strongly assigned to slice 0 only (logit/T = +-40).
        x[:, :n_wall, base : base + slice_base] = -10.0
        x[:, :n_wall, base + 0] = 10.0
        # Far-field nodes: zero weight on slice 0, distributed across slices 1..3.
        x[:, n_wall:, base : base + slice_base] = -10.0
        for idx in range(n_far):
            target_slice = 1 + (idx % (slice_base - 1))
            x[:, n_wall + idx, base + target_slice] = 10.0

    node_weights = torch.empty(batch_size, n_nodes, dtype=torch.float32)
    node_weights[:, :n_wall] = 1e-12
    node_weights[:, n_wall:] = 1e-2
    mask = torch.ones(batch_size, n_nodes, dtype=torch.bool)

    # Exact fp64 reference for pooled slice tokens.
    with torch.no_grad():
        x_64 = x.double()
        x_mid_64 = rearrange(
            F.linear(x_64, attn.x_proj.weight.double(), attn.x_proj.bias.double()),
            "b n (h c) -> b h n c",
            c=head_dim,
        )
        fx_mid_64 = rearrange(
            F.linear(x_64, attn.fx_proj.weight.double(), attn.fx_proj.bias.double()),
            "b n (h c) -> b h n c",
            c=head_dim,
        )
        sw_64 = F.softmax(
            F.linear(
                x_mid_64,
                attn.slice_proj.weight.double(),
                attn.slice_proj.bias.double(),
            )
            / attn.temperature.double(),
            dim=-1,
        )
        w_64 = sw_64 * rearrange(node_weights.double(), "b n -> b 1 n 1")
        denom_64 = w_64.sum(dim=2).clamp_min(1e-15).unsqueeze(-1)
        slice_att_ref = (
            einsum(fx_mid_64, w_64, "b h n c, b h n g -> b h g c") / denom_64
        )

    # Ensure slice 0 has substantial non-zero content so damping would be obvious.
    assert slice_att_ref[:, :, 0, :].abs().max().item() > 0.1

    captured: list[Tensor] = []

    def _capture_qkv_input(_module: torch.nn.Module, args: tuple[Tensor, ...]) -> None:
        captured.append(args[0].detach().clone())

    hook = attn.qkv.register_forward_pre_hook(_capture_qkv_input)
    try:
        with torch.no_grad():
            out_fp32 = attn(x, mask=mask, node_weights=node_weights)
            slice_att_fp32 = captured.pop()

            attn_bf16 = TransolverAttention(
                dim=dim,
                num_heads=num_heads,
                slice_base=slice_base,
                use_area_quadrature=True,
                quadrature_eps=1e-15,
            ).eval()
            attn_bf16.load_state_dict(attn.state_dict())
            attn_bf16 = attn_bf16.to(dtype=torch.bfloat16)
            hook_bf16 = attn_bf16.qkv.register_forward_pre_hook(_capture_qkv_input)
            try:
                out_bf16 = attn_bf16(
                    x.to(dtype=torch.bfloat16),
                    mask=mask,
                    node_weights=node_weights,
                )
                slice_att_bf16 = captured.pop()
            finally:
                hook_bf16.remove()
    finally:
        hook.remove()

    assert torch.isfinite(out_fp32).all()
    assert torch.isfinite(out_bf16).all()

    fp32_err = (slice_att_fp32.double() - slice_att_ref).abs().max().item()
    fp32_wall_err = (
        (slice_att_fp32[:, :, 0, :].double() - slice_att_ref[:, :, 0, :])
        .abs()
        .max()
        .item()
    )
    assert fp32_err < 1e-5, f"fp32 slice_att max err {fp32_err} >= 1e-5"
    assert fp32_wall_err < 1e-5, f"fp32 wall slice max err {fp32_wall_err} >= 1e-5"

    bf16_wall_err = (
        (slice_att_bf16[:, :, 0, :].double() - slice_att_ref[:, :, 0, :])
        .abs()
        .max()
        .item()
    )
    bf16_all_err = (slice_att_bf16.double() - slice_att_ref).abs().max().item()
    assert bf16_wall_err < 2e-2, f"bf16 wall slice max err {bf16_wall_err} >= 2e-2"
    assert bf16_all_err < 2e-2, f"bf16 slice_att max err {bf16_all_err} >= 2e-2"


def test_area_quadrature_invariant_to_element_splitting() -> None:
    torch.manual_seed(31)
    cfg_quad = _small_config(use_fidelity_cond=True, use_area_quadrature=True)
    cfg_base = _small_config(use_fidelity_cond=True, use_area_quadrature=False)
    model_quad = AirfoilTransolver(cfg_quad).eval()
    # Give linear layers O(1) trained-like gain and open DiT gates so attention
    # pooling drift in the baseline is cleanly observable in the final output.
    with torch.no_grad():
        for module in model_quad.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.fill_(0.1)
    model_base = AirfoilTransolver(cfg_base).eval()
    model_base.load_state_dict(model_quad.state_dict())

    n_orig = 20
    split_idx = 5
    k_copies = 4

    coords = torch.randn(1, n_orig, cfg_quad.coord_dim)
    features = torch.randn(1, n_orig, cfg_quad.feature_dim)
    areas = torch.exp(torch.linspace(-6.0, -1.0, n_orig)).unsqueeze(0)
    mask_orig = torch.ones(1, n_orig, dtype=torch.bool)
    fidelity = torch.tensor([[0.7]], dtype=torch.float32)

    # Split node `split_idx` into k=4 identical copies each carrying a_i / 4.
    extra = k_copies - 1
    coords_split = torch.cat(
        [coords, coords[:, split_idx : split_idx + 1, :].repeat(1, extra, 1)], dim=1
    )
    features_split = torch.cat(
        [features, features[:, split_idx : split_idx + 1, :].repeat(1, extra, 1)],
        dim=1,
    )
    areas_split = torch.cat(
        [areas.clone(), areas[:, split_idx : split_idx + 1].repeat(1, extra)], dim=1
    )
    areas_split[:, split_idx] = areas[:, split_idx] / k_copies
    areas_split[:, n_orig:] = areas[:, split_idx : split_idx + 1] / k_copies
    mask_split = torch.ones(1, n_orig + extra, dtype=torch.bool)

    with torch.no_grad():
        out_quad_orig = model_quad(
            coords, features, mask_orig, fidelity, node_weights=areas
        )
        out_quad_split = model_quad(
            coords_split,
            features_split,
            mask_split,
            fidelity,
            node_weights=areas_split,
        )

        out_base_orig = model_base(coords, features, mask_orig, fidelity)
        out_base_split = model_base(coords_split, features_split, mask_split, fidelity)

    quad_diff = (out_quad_orig - out_quad_split[:, :n_orig]).abs().max().item()
    copies_diff = (
        (out_quad_split[:, n_orig:] - out_quad_orig[:, split_idx : split_idx + 1])
        .abs()
        .max()
        .item()
    )
    base_diff = (out_base_orig - out_base_split[:, :n_orig]).abs().max().item()

    assert quad_diff < 1e-5, f"Area quadrature drifted by {quad_diff} >= 1e-5"
    assert copies_diff < 1e-5, f"Split copies drifted by {copies_diff} >= 1e-5"
    assert base_diff > 1e-4, f"Expected baseline drift on split mesh, got {base_diff}"


def test_area_quadrature_padding_invariance_and_checkpointed_gradients() -> None:
    # Part 1: strict padding invariance with garbage 1e9 node_weights on masked slots.
    torch.manual_seed(55)
    cfg = _small_config(use_fidelity_cond=True, use_area_quadrature=True)
    model = AirfoilTransolver(cfg).eval()

    n_valid, n_padded = 40, 64
    coords_single = torch.randn(1, n_valid, cfg.coord_dim)
    features_single = torch.randn(1, n_valid, cfg.feature_dim)
    weights_single = torch.exp(torch.linspace(-10.0, -1.0, n_valid)).unsqueeze(0)
    mask_single = torch.ones(1, n_valid, dtype=torch.bool)
    fidelity_single = torch.tensor([[0.6]], dtype=torch.float32)

    coords_batch = torch.randn(2, n_padded, cfg.coord_dim)
    features_batch = torch.randn(2, n_padded, cfg.feature_dim)
    weights_batch = torch.exp(torch.linspace(-8.0, -1.0, n_padded)).repeat(2, 1)
    coords_batch[0, :n_valid] = coords_single[0]
    features_batch[0, :n_valid] = features_single[0]
    weights_batch[0, :n_valid] = weights_single[0]
    coords_batch[0, n_valid:] = 123.456
    features_batch[0, n_valid:] = -789.012
    weights_batch[0, n_valid:] = 1e9

    mask_batch = torch.zeros(2, n_padded, dtype=torch.bool)
    mask_batch[0, :n_valid] = True
    mask_batch[1, :] = True
    fidelity_batch = torch.tensor([[0.6], [0.2]], dtype=torch.float32)

    with torch.no_grad():
        out_single = model(
            coords_single,
            features_single,
            mask_single,
            fidelity_single,
            node_weights=weights_single,
        )
        out_batch = model(
            coords_batch,
            features_batch,
            mask_batch,
            fidelity_batch,
            node_weights=weights_batch,
        )

    max_pad_diff = (out_single[0] - out_batch[0, :n_valid]).abs().max().item()
    assert max_pad_diff < 1e-5, f"Garbage-weight padding diff {max_pad_diff} >= 1e-5"
    assert torch.equal(
        out_batch[0, n_valid:], torch.zeros(n_padded - n_valid, cfg.out_dim)
    )

    # Part 2: gradient checkpointing parity & finite gradients for both conditioning modes.
    for use_fidelity_cond in (True, False):
        torch.manual_seed(77)
        cfg_plain = _small_config(
            use_fidelity_cond=use_fidelity_cond,
            use_area_quadrature=True,
            gradient_checkpointing=False,
        )
        cfg_ckpt = _small_config(
            use_fidelity_cond=use_fidelity_cond,
            use_area_quadrature=True,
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
        node_weights = torch.exp(torch.linspace(-10.0, -1.0, n_nodes)).repeat(
            batch_size, 1
        )
        node_weights[0, 35:] = 1e9
        fidelity = (
            torch.tensor([[0.5], [0.8]], dtype=torch.float32)
            if use_fidelity_cond
            else None
        )

        out_plain = model_plain(
            coords, features, node_mask, fidelity, node_weights=node_weights
        )
        out_ckpt = model_ckpt(
            coords, features, node_mask, fidelity, node_weights=node_weights
        )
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
            assert torch.isfinite(p_plain.grad).all()
            assert torch.isfinite(p_ckpt.grad).all()
            max_grad_diff = (p_plain.grad - p_ckpt.grad).abs().max().item()
            assert max_grad_diff < 1e-5, (
                f"use_fidelity_cond={use_fidelity_cond}, param={name}: "
                f"grad diff {max_grad_diff} >= 1e-5"
            )


def test_se2_mode_ignores_lab_coords_and_preserves_quadrature_and_padding() -> None:
    torch.manual_seed(103)
    cfg = replace(
        _small_config(use_area_quadrature=True),
        use_se2_features=True,
        feature_dim=17,
    )
    model = AirfoilTransolver(cfg).eval()
    assert not hasattr(model, "coord_embed")
    assert not hasattr(model, "coord_encoder")
    assert not hasattr(model, "pos_embed")

    # Open the DiT gates so changes to slice pooling measurably affect predictions.
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    module.bias.fill_(0.1)

    n_nodes, n_extra, split_idx = 16, 3, 5
    coords = torch.randn(1, n_nodes, cfg.coord_dim)
    features = torch.randn(1, n_nodes, cfg.feature_dim)
    weights = torch.exp(torch.linspace(-6.0, -1.0, n_nodes)).unsqueeze(0)
    mask = torch.ones(1, n_nodes, dtype=torch.bool)
    fidelity = torch.tensor([[0.7]])
    rotation = torch.tensor([[0.6, -0.8], [0.8, 0.6]])
    garbage_coords = (
        torch.randn_like(coords) @ rotation + torch.randn(2) * 1000
    ).double()

    expanded_coords = torch.randn(1, n_nodes + n_extra, cfg.coord_dim)
    padded_features = torch.cat(
        [features, torch.full((1, n_extra, cfg.feature_dim), -789.0)], dim=1
    )
    padded_weights = torch.cat([weights, torch.full((1, n_extra), 1e9)], dim=1)
    padded_mask = torch.arange(n_nodes + n_extra).unsqueeze(0) < n_nodes

    split_feature = features[:, split_idx : split_idx + 1]
    split_weight = weights[:, split_idx : split_idx + 1]
    split_features = torch.cat([features, split_feature.repeat(1, n_extra, 1)], dim=1)
    unsplit_weights = torch.cat([weights, split_weight.repeat(1, n_extra)], dim=1)
    split_weights = unsplit_weights.clone()
    split_weights[:, split_idx] /= n_extra + 1
    split_weights[:, n_nodes:] /= n_extra + 1
    split_mask = torch.ones_like(padded_mask)

    def predict(
        coords_in: Tensor, features_in: Tensor, mask_in: Tensor, weights_in: Tensor
    ) -> Tensor:
        return model(coords_in, features_in, mask_in, fidelity, node_weights=weights_in)

    with torch.no_grad():
        out = predict(coords, features, mask, weights)
        assert torch.isfinite(out).all()
        assert torch.equal(out, predict(garbage_coords, features, mask, weights))
        _assert_raises_value_error(
            lambda: predict(coords, features[..., :-1], mask, weights),
            "Expected features shape (B, N, 17)",
        )
        out_padded = predict(
            expanded_coords, padded_features, padded_mask, padded_weights
        )
        out_split = predict(expanded_coords, split_features, split_mask, split_weights)
        out_wrong_weights = predict(
            expanded_coords, split_features, split_mask, unsplit_weights
        )

    torch.testing.assert_close(out_padded[:, :n_nodes], out, atol=1e-5, rtol=0)
    assert torch.count_nonzero(out_padded[:, n_nodes:]).item() == 0
    torch.testing.assert_close(out_split[:, :n_nodes], out, atol=1e-5, rtol=0)
    torch.testing.assert_close(
        out_split[:, n_nodes:],
        out[:, split_idx : split_idx + 1].expand(-1, n_extra, -1),
        atol=1e-5,
        rtol=0,
    )
    assert (out_wrong_weights[:, :n_nodes] - out).abs().max().item() > 1e-4

    model.train()
    checkpointed = AirfoilTransolver(replace(cfg, gradient_checkpointing=True)).train()
    checkpointed.load_state_dict(model.state_dict())
    features_plain = padded_features.clone().requires_grad_()
    features_ckpt = padded_features.clone().requires_grad_()
    out_plain = predict(expanded_coords, features_plain, padded_mask, padded_weights)
    out_ckpt = checkpointed(
        expanded_coords,
        features_ckpt,
        padded_mask,
        fidelity,
        node_weights=padded_weights,
    )
    assert (out_plain - out_ckpt).abs().max().item() < 1e-5
    out_plain[padded_mask].square().mean().backward()
    out_ckpt[padded_mask].square().mean().backward()

    tensors = [("input features", features_plain, features_ckpt)]
    tensors.extend(
        (name, plain, ckpt)
        for (name, plain), (_, ckpt) in zip(
            model.named_parameters(), checkpointed.named_parameters(), strict=True
        )
    )
    for name, plain, ckpt in tensors:
        assert plain.grad is not None and ckpt.grad is not None, name
        assert torch.isfinite(plain.grad).all() and torch.isfinite(ckpt.grad).all(), (
            name
        )
        assert (plain.grad - ckpt.grad).abs().max().item() < 1e-5, name


def test_se2_mode_parameter_count_against_h3() -> None:
    h3_config = TransolverConfig(use_area_quadrature=True, gradient_checkpointing=True)
    s1_config = replace(h3_config, use_se2_features=True, feature_dim=17)
    h3_count = count_parameters(AirfoilTransolver(h3_config))
    s1_count = count_parameters(AirfoilTransolver(s1_config))
    print(f"Trainable parameters: S1={s1_count:,}; H3={h3_count:,}")
    assert (s1_count, h3_count) == (9_286_069, 9_298_869)
