"""Physical-unit relative L2 objectives for padded airfoil mesh batches."""

from typing import Literal, overload

import torch
from data.normalization import AirfoilNormalizer
from torch import nn


def _masked_rel_l2(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float
) -> torch.Tensor:
    invalid = ~mask.unsqueeze(-1)
    pred = pred.masked_fill(invalid, 0)
    target = target.masked_fill(invalid, 0)
    # vector_norm gives a zero gradient at exact matches, unlike sqrt(sum(error**2)).
    error_norm = torch.linalg.vector_norm(pred - target, dim=1)
    return (error_norm / (target.square().sum(dim=1) + eps).sqrt()).mean()


class AirfoilRelL2Loss(nn.Module):
    """Sum the case-mean losses over all valid nodes and over wall nodes."""

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        if eps <= 0:
            raise ValueError("eps must be positive")
        self.eps = eps

    def forward(
        self,
        pred_norm: torch.Tensor,
        target_norm: torch.Tensor,
        on_surface: torch.Tensor,
        node_mask: torch.Tensor,
        normalizer: AirfoilNormalizer,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # Compute in at least float32 so the epsilon and small target scales survive AMP.
        dtype = torch.promote_types(
            torch.float32, torch.promote_types(pred_norm.dtype, target_norm.dtype)
        )
        return self.forward_physical(
            normalizer.denormalize_targets(pred_norm.to(dtype=dtype)),
            normalizer.denormalize_targets(target_norm.to(dtype=dtype)),
            on_surface,
            node_mask,
            metrics_as_tensors=True,
        )

    @overload
    def forward_physical(
        self,
        pred_phys: torch.Tensor,
        target_phys: torch.Tensor,
        on_surface: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        metrics_as_tensors: Literal[False] = False,
    ) -> tuple[torch.Tensor, dict[str, float]]: ...

    @overload
    def forward_physical(
        self,
        pred_phys: torch.Tensor,
        target_phys: torch.Tensor,
        on_surface: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        metrics_as_tensors: Literal[True],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...

    def forward_physical(
        self,
        pred_phys: torch.Tensor,
        target_phys: torch.Tensor,
        on_surface: torch.Tensor,
        node_mask: torch.Tensor,
        *,
        metrics_as_tensors: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float] | dict[str, torch.Tensor]]:
        """Compute the same objective directly on physical lab-frame targets."""
        dtype = torch.promote_types(
            torch.float32, torch.promote_types(pred_phys.dtype, target_phys.dtype)
        )
        pred, target = pred_phys.to(dtype=dtype), target_phys.to(dtype=dtype)
        volume = _masked_rel_l2(pred[..., :3], target[..., :3], node_mask, self.eps)
        surface_mask = node_mask & (on_surface > 0.5)
        # A case with no retained wall nodes contributes zero to the batch mean.
        surface = _masked_rel_l2(pred[..., 2:], target[..., 2:], surface_mask, self.eps)
        total = volume + surface
        parts = {
            "volume_loss": volume.detach(),
            "surface_loss": surface.detach(),
            "total_loss": total.detach(),
        }
        if metrics_as_tensors:
            return total, parts
        values = torch.stack(tuple(parts.values())).tolist()
        return total, dict(zip(parts, values, strict=True))
