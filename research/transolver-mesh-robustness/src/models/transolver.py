"""Transolver architecture for 2D airfoil mesh surrogate modeling.

Provenance & License:
    Adapted from `psetinek/multi-fidelity-neural-surrogates` at pinned commit
    `f5a5f77111aabb11cf93dbebbf87bf0d4d98742c` (MIT License), which itself is
    adapted from `thuml/Transolver` (https://arxiv.org/abs/2402.02366, MIT License).

This implementation preserves the upstream airfoil Transolver architecture
(`configs/model/transolver_airfoil.yaml`) while operating directly on padded
batched tensors `(B, N_max, C)` with strict node-mask invariance so padded
positions never influence valid-node predictions.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor, nn
from torch.utils import checkpoint


@dataclass
class TransolverConfig:
    """Configuration for :class:`AirfoilTransolver`.

    Defaults match upstream `configs/model/transolver_airfoil.yaml` at
    `psetinek/multi-fidelity-neural-surrogates@f5a5f77111aabb11cf93dbebbf87bf0d4d98742c`.
    Set `use_se2_features=True` with `feature_dim=17` to encode setup-relative
    features without a lab-coordinate embedding.
    """

    coord_dim: int = 2
    feature_dim: int = 6
    out_dim: int = 5
    num_layers: int = 12
    hidden_dim: int = 256
    num_heads: int = 8
    slice_num: int = 256
    mlp_ratio: int = 4
    cond_dim: int = 16
    pos_embed_dim: int = 128
    coord_scale: float = 1000.0
    fidelity_scale: float = 1000.0
    dropout: float = 0.0
    use_fidelity_cond: bool = True
    attn_dropout: float = 0.0
    gradient_checkpointing: bool = False
    use_area_quadrature: bool = False
    quadrature_eps: float = 1e-15
    use_se2_features: bool = False

    def __post_init__(self) -> None:
        if self.use_se2_features and self.feature_dim != 17:
            raise ValueError(
                f"feature_dim must be 17 when use_se2_features=True, got {self.feature_dim}."
            )
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if self.hidden_dim % 2 != 0:
            raise ValueError(f"hidden_dim ({self.hidden_dim}) must be even.")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}.")
        if self.slice_num <= 0:
            raise ValueError(f"slice_num must be positive, got {self.slice_num}.")
        if self.mlp_ratio <= 0:
            raise ValueError(f"mlp_ratio must be positive, got {self.mlp_ratio}.")
        if not self.use_se2_features and self.pos_embed_dim < 2 * self.coord_dim:
            raise ValueError(
                f"pos_embed_dim ({self.pos_embed_dim}) must be at least 2 * coord_dim ({2 * self.coord_dim})."
            )
        if not math.isfinite(self.quadrature_eps) or self.quadrature_eps <= 0.0:
            raise ValueError(
                f"quadrature_eps must be finite and positive, got {self.quadrature_eps}."
            )


def deterministic_trunc_normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> Tensor:
    """Deterministic truncated normal initialization matching upstream."""

    def norm_cdf(x: float) -> float:
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

    with torch.no_grad():
        low = norm_cdf((a - mean) / std)
        high = norm_cdf((b - mean) / std)
        u = torch.rand(tensor.shape, dtype=torch.float64, device="cpu")
        u = low + (high - low) * u
        x = mean + std * math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        tensor.copy_(x.clamp_(a, b).to(dtype=tensor.dtype, device=tensor.device))
        return tensor


class MLP(nn.Module):
    """Multi-layer perceptron matching upstream `mf_surrogates.models.utils.utils.MLP`."""

    def __init__(
        self,
        latents: Sequence[int],
        act_fn: Callable[[], nn.Module] = nn.GELU,
        last_act_fn: Callable[[], nn.Module] | None = None,
        bias: bool | Sequence[bool] = True,
        dropout_prob: float = 0.0,
    ) -> None:
        super().__init__()
        biases: Sequence[bool] = (
            [bias] * (len(latents) - 1) if isinstance(bias, bool) else bias
        )
        dropout = nn.Dropout(dropout_prob)
        layers: list[nn.Module] = []
        for i, (lat_i, lat_i2) in enumerate(itertools.pairwise(latents)):
            layers.append(nn.Linear(lat_i, lat_i2, bias=biases[i]))
            if i != len(latents) - 2:
                layers.append(act_fn())
                layers.append(dropout)
        if last_act_fn is not None:
            layers.append(last_act_fn())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


class ContinuousSincosEmbed(nn.Module):
    """Continuous sin-cos positional embedding for continuous coordinates or scalars."""

    omega: Tensor

    def __init__(
        self,
        dim: int,
        ndim: int,
        max_wavelength: int = 10000,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.ndim = ndim
        self.ndim_padding = dim % ndim
        dim_per_ndim = (dim - self.ndim_padding) // ndim
        self.sincos_padding = dim_per_ndim % 2
        self.max_wavelength = max_wavelength
        self.padding = self.ndim_padding + self.sincos_padding * ndim
        effective_dim_per_wave = (self.dim - self.padding) // ndim
        if effective_dim_per_wave <= 0:
            raise ValueError(
                f"Embedding dim ({dim}) too small for ndim ({ndim}); effective_dim_per_wave={effective_dim_per_wave}."
            )
        self.register_buffer(
            "omega",
            1.0
            / max_wavelength
            ** (
                torch.arange(0, effective_dim_per_wave, 2, dtype=dtype)
                / effective_dim_per_wave
            ),
        )

    def forward(self, coords: Tensor) -> Tensor:
        out_dtype = coords.dtype
        ndim = coords.shape[-1]
        if ndim != self.ndim:
            raise ValueError(f"Expected last dim {self.ndim}, got {ndim}.")
        out = coords.unsqueeze(-1).to(self.omega.dtype) @ self.omega.unsqueeze(0)
        emb = torch.concat([torch.sin(out), torch.cos(out)], dim=-1)
        emb = rearrange(emb, "... ndim dim -> ... (ndim dim)")
        emb = emb.to(out_dtype)
        if self.padding > 0:
            padding = torch.zeros(
                *emb.shape[:-1], self.padding, device=emb.device, dtype=emb.dtype
            )
            emb = torch.concat([emb, padding], dim=-1)
        return emb


class DiT(nn.Module):
    """Adaptive LayerNorm / DiT gated modulation producing (scale, shift, gate) pairs."""

    def __init__(self, dim: int, cond_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.modulation = nn.Linear(cond_dim, 6 * dim)
        nn.init.xavier_uniform_(self.modulation.weight)

    def forward(
        self, cond: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        chunks = self.modulation(cond).chunk(6, dim=1)
        return (chunks[0], chunks[1], chunks[2], chunks[3], chunks[4], chunks[5])

    @staticmethod
    def modulate_scale_shift(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        scale_view = scale.reshape(
            scale.shape[0], *(1,) * (x.ndim - scale.ndim), *scale.shape[1:]
        )
        shift_view = shift.reshape(
            shift.shape[0], *(1,) * (x.ndim - shift.ndim), *shift.shape[1:]
        )
        return x * (1.0 + scale_view) + shift_view

    @staticmethod
    def modulate_gate(x: Tensor, gate: Tensor) -> Tensor:
        gate_view = gate.reshape(
            gate.shape[0], *(1,) * (x.ndim - gate.ndim), *gate.shape[1:]
        )
        return gate_view * x


class TransolverAttention(nn.Module):
    """Multi-head Physics-Attention with strict padding masking before slice pooling."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout_prob: float = 0.0,
        attn_dropout_prob: float = 0.0,
        slice_base: int = 256,
        use_area_quadrature: bool = False,
        quadrature_eps: float = 1e-15,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})."
            )
        if not math.isfinite(quadrature_eps) or quadrature_eps <= 0.0:
            raise ValueError(
                f"quadrature_eps must be finite and positive, got {quadrature_eps}."
            )
        self.dim = dim
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.slice_base = slice_base
        self.attn_dropout_prob = attn_dropout_prob
        self.use_area_quadrature = use_area_quadrature
        self.quadrature_eps = quadrature_eps

        self.temperature = nn.Parameter(torch.ones([1, num_heads, 1, 1]) * 0.5)
        self.x_proj = nn.Linear(dim, dim)
        self.fx_proj = nn.Linear(dim, dim)
        self.slice_proj = nn.Linear(self.head_dim, slice_base)
        nn.init.orthogonal_(self.slice_proj.weight)
        self.qkv = nn.Linear(self.head_dim, self.head_dim * 3, bias=False)
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout_prob))

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        node_weights: Tensor | None = None,
    ) -> Tensor:
        x_mid = rearrange(self.x_proj(x), "b n (h c) -> b h n c", c=self.head_dim)
        fx_mid = rearrange(self.fx_proj(x), "b n (h c) -> b h n c", c=self.head_dim)
        slice_weights = F.softmax(self.slice_proj(x_mid) / self.temperature, dim=-1)

        if not self.use_area_quadrature:
            if mask is not None:
                mask_4d = rearrange(mask, "b n -> b 1 n 1").to(
                    dtype=slice_weights.dtype
                )
                slice_weights = slice_weights * mask_4d
                fx_mid = fx_mid * mask_4d

            scale = (slice_weights.sum(dim=2) + 1e-5).unsqueeze(-1)
            slice_att = (
                einsum(fx_mid, slice_weights, "b h n c, b h n g -> b h g c") / scale
            )
        else:
            if node_weights is None:
                raise ValueError(
                    "node_weights is required when use_area_quadrature=True."
                )
            if node_weights.ndim != 2 or node_weights.shape != x.shape[:2]:
                raise ValueError(
                    f"Expected node_weights shape {tuple(x.shape[:2])}, got {tuple(node_weights.shape)}."
                )

            node_weights_4d = rearrange(node_weights.float(), "b n -> b 1 n 1")
            if mask is not None:
                mask_4d = rearrange(mask, "b n -> b 1 n 1")
                mask_bool = mask_4d.to(dtype=torch.bool)
                mask_dtype = mask_4d.to(dtype=slice_weights.dtype)
                mask_fp32 = mask_4d.to(dtype=torch.float32)
                slice_weights = slice_weights * mask_dtype
                fx_mid = fx_mid * mask_dtype
                node_weights_4d = torch.where(mask_bool, node_weights_4d, 0.0)
                w_fp32 = slice_weights.float() * node_weights_4d * mask_fp32
            else:
                w_fp32 = slice_weights.float() * node_weights_4d

            denom = w_fp32.sum(dim=2).clamp_min(self.quadrature_eps).unsqueeze(-1)
            num = einsum(fx_mid.float(), w_fp32, "b h n c, b h n g -> b h g c")
            slice_att = (num / denom).to(dtype=fx_mid.dtype)

        qkv = rearrange(self.qkv(slice_att), "b h g (thr c) -> thr b h g c", thr=3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dropout = self.attn_dropout_prob if self.training else 0.0
        att = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout)

        merged = einsum(att, slice_weights, "b h g c, b h n g -> b h n c")
        merged = rearrange(merged, "b h n d -> b n (h d)")
        return self.readout(merged)


def _checkpoint_call(fn: Callable[..., Tensor], *args: object) -> Tensor:
    out = checkpoint.checkpoint(fn, *args, use_reentrant=False)
    if not isinstance(out, Tensor):
        raise TypeError("Checkpointed block function must return a Tensor.")
    return out


class TransolverBlock(nn.Module):
    """Unconditioned Transolver transformer block."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        dropout_prob: float = 0.0,
        attn_dropout_prob: float = 0.0,
        act_fn: Callable[[], nn.Module] = nn.SiLU,
        mlp_ratio: float = 4.0,
        slice_base: int = 256,
        use_checkpoint: bool = False,
        use_area_quadrature: bool = False,
        quadrature_eps: float = 1e-15,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.norm1 = nn.LayerNorm(dim)
        self.attn = TransolverAttention(
            dim=dim,
            num_heads=num_heads,
            dropout_prob=dropout_prob,
            attn_dropout_prob=attn_dropout_prob,
            slice_base=slice_base,
            use_area_quadrature=use_area_quadrature,
            quadrature_eps=quadrature_eps,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            [dim, int(dim * mlp_ratio), dim],
            act_fn=act_fn,
            dropout_prob=dropout_prob,
        )

    def _forward_attn(
        self,
        x: Tensor,
        mask: Tensor | None,
        node_weights: Tensor | None,
    ) -> Tensor:
        return self.attn(self.norm1(x), mask=mask, node_weights=node_weights)

    def _forward_mlp(self, x: Tensor) -> Tensor:
        return self.mlp(self.norm2(x))

    def _forward_block(
        self,
        x: Tensor,
        mask: Tensor | None,
        node_weights: Tensor | None,
    ) -> Tensor:
        x = x + self._forward_attn(x, mask, node_weights)
        x = x + self._forward_mlp(x)
        return x

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        cond: Tensor | None = None,
        node_weights: Tensor | None = None,
    ) -> Tensor:
        del cond
        if self.use_checkpoint and torch.is_grad_enabled():
            return _checkpoint_call(self._forward_block, x, mask, node_weights)
        return self._forward_block(x, mask, node_weights)


class DiTransolverBlock(nn.Module):
    """Fidelity-conditioned DiT Transolver block matching upstream."""

    def __init__(
        self,
        cond_dim: int,
        dim: int = 256,
        num_heads: int = 8,
        dropout_prob: float = 0.0,
        attn_dropout_prob: float = 0.0,
        act_fn: Callable[[], nn.Module] = nn.SiLU,
        mlp_ratio: float = 4.0,
        slice_base: int = 256,
        use_checkpoint: bool = False,
        use_area_quadrature: bool = False,
        quadrature_eps: float = 1e-15,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.norm1 = nn.LayerNorm(dim)
        self.attn = TransolverAttention(
            dim=dim,
            num_heads=num_heads,
            dropout_prob=dropout_prob,
            attn_dropout_prob=attn_dropout_prob,
            slice_base=slice_base,
            use_area_quadrature=use_area_quadrature,
            quadrature_eps=quadrature_eps,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(
            [dim, int(dim * mlp_ratio), dim],
            act_fn=act_fn,
            dropout_prob=dropout_prob,
        )
        self.dit = DiT(dim, cond_dim)

    def _forward_attn(
        self,
        x: Tensor,
        scale1: Tensor,
        shift1: Tensor,
        gate1: Tensor,
        mask: Tensor | None,
        node_weights: Tensor | None,
    ) -> Tensor:
        x_mod = self.dit.modulate_scale_shift(self.norm1(x), scale1, shift1)
        return self.dit.modulate_gate(
            self.attn(x_mod, mask=mask, node_weights=node_weights), gate1
        )

    def _forward_mlp(
        self, x: Tensor, scale2: Tensor, shift2: Tensor, gate2: Tensor
    ) -> Tensor:
        x_mod = self.dit.modulate_scale_shift(self.norm2(x), scale2, shift2)
        return self.dit.modulate_gate(self.mlp(x_mod), gate2)

    def _forward_block(
        self,
        x: Tensor,
        mask: Tensor | None,
        cond: Tensor,
        node_weights: Tensor | None,
    ) -> Tensor:
        scale1, shift1, gate1, scale2, shift2, gate2 = self.dit(cond)
        x = x + self._forward_attn(x, scale1, shift1, gate1, mask, node_weights)
        x = x + self._forward_mlp(x, scale2, shift2, gate2)
        return x

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        cond: Tensor | None = None,
        node_weights: Tensor | None = None,
    ) -> Tensor:
        if cond is None:
            raise ValueError("DiTransolverBlock requires a conditioning tensor.")
        if self.use_checkpoint and torch.is_grad_enabled():
            return _checkpoint_call(self._forward_block, x, mask, cond, node_weights)
        return self._forward_block(x, mask, cond, node_weights)


class AirfoilTransolver(nn.Module):
    """Padded-batch Transolver surrogate for 2D airfoil RANS fields.

    Accepts padded batched tensors `(coords, features, node_mask, fidelity)` and
    guarantees strict padding invariance: nodes with `node_mask == False` are
    zeroed before slice pooling and cannot affect valid-node predictions.
    """

    def __init__(self, config: TransolverConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else TransolverConfig()
        cfg = self.config
        if cfg.use_se2_features:
            self.feat_embed = MLP(
                [cfg.feature_dim, cfg.hidden_dim, cfg.hidden_dim],
                act_fn=nn.SiLU,
                dropout_prob=cfg.dropout,
            )
        else:
            half_dim = cfg.hidden_dim // 2
            self.coord_embed = ContinuousSincosEmbed(
                dim=cfg.pos_embed_dim, ndim=cfg.coord_dim
            )
            self.coord_encoder = MLP(
                [cfg.pos_embed_dim, half_dim],
                act_fn=nn.SiLU,
                dropout_prob=cfg.dropout,
            )
            self.feature_encoder = MLP(
                [cfg.feature_dim, half_dim],
                act_fn=nn.SiLU,
                dropout_prob=cfg.dropout,
            )
            self.coord_feature_fuser = MLP(
                [cfg.hidden_dim, cfg.hidden_dim],
                act_fn=nn.SiLU,
                dropout_prob=cfg.dropout,
            )

        self.cond_encoder: nn.Sequential | None
        blocks: list[nn.Module] = []
        if cfg.use_fidelity_cond:
            self.cond_encoder = nn.Sequential(
                ContinuousSincosEmbed(dim=cfg.pos_embed_dim, ndim=1),
                MLP(
                    [cfg.pos_embed_dim, cfg.pos_embed_dim // 2, cfg.cond_dim],
                    act_fn=nn.SiLU,
                    dropout_prob=cfg.dropout,
                ),
            )
            for _ in range(cfg.num_layers):
                blocks.append(
                    DiTransolverBlock(
                        cond_dim=cfg.cond_dim,
                        dim=cfg.hidden_dim,
                        num_heads=cfg.num_heads,
                        dropout_prob=cfg.dropout,
                        attn_dropout_prob=cfg.attn_dropout,
                        act_fn=nn.SiLU,
                        mlp_ratio=float(cfg.mlp_ratio),
                        slice_base=cfg.slice_num,
                        use_checkpoint=cfg.gradient_checkpointing,
                        use_area_quadrature=cfg.use_area_quadrature,
                        quadrature_eps=cfg.quadrature_eps,
                    )
                )
        else:
            self.cond_encoder = None
            for _ in range(cfg.num_layers):
                blocks.append(
                    TransolverBlock(
                        dim=cfg.hidden_dim,
                        num_heads=cfg.num_heads,
                        dropout_prob=cfg.dropout,
                        attn_dropout_prob=cfg.attn_dropout,
                        act_fn=nn.SiLU,
                        mlp_ratio=float(cfg.mlp_ratio),
                        slice_base=cfg.slice_num,
                        use_checkpoint=cfg.gradient_checkpointing,
                        use_area_quadrature=cfg.use_area_quadrature,
                        quadrature_eps=cfg.quadrature_eps,
                    )
                )

        self.blocks = nn.ModuleList(blocks)
        self.decoder = MLP(
            [cfg.hidden_dim, cfg.hidden_dim, cfg.out_dim],
            act_fn=nn.SiLU,
            dropout_prob=cfg.dropout,
        )

        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.apply(self._init_weights)
        for block in self.blocks:
            if isinstance(block, (TransolverBlock, DiTransolverBlock)):
                nn.init.orthogonal_(block.attn.slice_proj.weight)
                nn.init.orthogonal_(block.attn.x_proj.weight)
                nn.init.orthogonal_(block.attn.fx_proj.weight)
                nn.init.orthogonal_(block.attn.qkv.weight)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            deterministic_trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm1d)):
            nn.init.constant_(module.bias, 0.0)
            nn.init.constant_(module.weight, 1.0)

    def forward(
        self,
        coords: Tensor,
        features: Tensor,
        node_mask: Tensor,
        fidelity: Tensor | None = None,
        node_weights: Tensor | None = None,
    ) -> Tensor:
        cfg = self.config
        if not cfg.use_se2_features and (
            coords.ndim != 3 or coords.shape[-1] != cfg.coord_dim
        ):
            raise ValueError(
                f"Expected coords shape (B, N, {cfg.coord_dim}), got {tuple(coords.shape)}."
            )
        if features.ndim != 3 or features.shape[-1] != cfg.feature_dim:
            raise ValueError(
                f"Expected features shape (B, N, {cfg.feature_dim}), got {tuple(features.shape)}."
            )
        node_shape = features.shape[:2] if cfg.use_se2_features else coords.shape[:2]
        if node_mask.ndim != 2 or node_mask.shape != node_shape:
            raise ValueError(
                f"Expected node_mask shape {tuple(node_shape)}, got {tuple(node_mask.shape)}."
            )
        if not cfg.use_se2_features and features.shape[:2] != node_shape:
            raise ValueError(
                f"Batch/node mismatch between coords {tuple(coords.shape[:2])} and features {tuple(features.shape[:2])}."
            )

        mask = node_mask.to(dtype=torch.bool)
        mask_3d = mask.unsqueeze(-1)
        if not cfg.use_se2_features:
            mask_3d = mask_3d.to(dtype=coords.dtype)

        node_weights_masked: Tensor | None = None
        if cfg.use_area_quadrature:
            if node_weights is None:
                raise ValueError(
                    "node_weights tensor is required when use_area_quadrature=True."
                )
            if node_weights.ndim != 2 or node_weights.shape != node_shape:
                raise ValueError(
                    f"Expected node_weights shape {tuple(node_shape)}, got {tuple(node_weights.shape)}."
                )
            node_weights_masked = torch.where(
                mask, node_weights, torch.zeros_like(node_weights)
            )

        if cfg.use_se2_features:
            x = self.feat_embed(features)
        else:
            # Zero padded inputs before encoding so arbitrary pad values never leak.
            coords_masked = coords * mask_3d
            features_masked = features * mask_3d
            if cfg.coord_scale != 1.0:
                coords_masked = coords_masked * cfg.coord_scale

            coord_encoding = self.coord_encoder(self.coord_embed(coords_masked))
            feature_encoding = self.feature_encoder(features_masked)
            x = self.coord_feature_fuser(
                torch.cat([coord_encoding, feature_encoding], dim=-1)
            )
        x = x * mask_3d

        cond_encoding: Tensor | None = None
        if self.cond_encoder is not None:
            if fidelity is None:
                raise ValueError(
                    "fidelity tensor is required when use_fidelity_cond=True."
                )
            cond = fidelity.unsqueeze(-1) if fidelity.ndim == 1 else fidelity
            if cond.ndim != 2 or cond.shape != (node_shape[0], 1):
                raise ValueError(
                    f"Expected fidelity shape ({node_shape[0]}, 1), got {tuple(cond.shape)}."
                )
            if cfg.fidelity_scale != 1.0:
                cond = cond * cfg.fidelity_scale
            cond_encoding = self.cond_encoder(cond)

        for block in self.blocks:
            x = block(
                x,
                mask=mask,
                cond=cond_encoding,
                node_weights=node_weights_masked,
            )
            x = x * mask_3d

        out = self.decoder(x)
        return out * mask_3d


def count_parameters(model: nn.Module) -> int:
    """Return the total number of trainable parameters in a module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
