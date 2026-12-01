"""ShapeNet-Car model adapters and reference field metrics."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from model import DOMAIN_KINDS


def pressure_force_loss(
    predictions, targets, force_weights, pressure_mean=0.0, pressure_std=1.0
):
    """Relative squared L2 error of the quad-integrated 3D surface pressure force."""
    scale = float(pressure_std) + 1e-8
    offset = float(pressure_mean)
    pred_p = predictions[:, 3] * scale + offset
    true_p = targets[:, 3] * scale + offset
    pred_force = (pred_p.unsqueeze(1) * force_weights).sum(dim=0)
    true_force = (true_p.unsqueeze(1) * force_weights).sum(dim=0)
    denom = torch.sum(true_force.square()).clamp_min(1e-8)
    return torch.sum((pred_force - true_force).square()) / denom


def field_loss(
    predictions,
    targets,
    surface,
    pressure_weight=0.5,
    vel_loss=False,
    target_std=None,
    force_loss_weight=0.0,
    force_weights=None,
    target_mean=None,
):
    if not surface.any() or surface.all():
        raise ValueError("A case must contain surface and exterior points.")
    error = torch.square(predictions - targets)
    if not vel_loss:
        loss = error[:, :3].mean() + pressure_weight * error[surface, 3].mean()
    else:
        if target_std is None:
            raise ValueError("target_std is required for Step 1 velocity loss.")
        variance_weights = torch.as_tensor(
            np.square(np.asarray(target_std[:3], dtype=np.float64)),
            dtype=predictions.dtype,
            device=predictions.device,
        )
        variance_weights = variance_weights / variance_weights.mean().clamp_min(1e-12)
        exterior_velocity = error[~surface, :3] * variance_weights
        loss = exterior_velocity.mean() + pressure_weight * error[surface, 3].mean()
    if force_loss_weight > 0.0:
        if force_weights is None or target_std is None or target_mean is None:
            raise ValueError(
                "force_weights, target_mean, and target_std are required for force loss."
            )
        loss = loss + force_loss_weight * pressure_force_loss(
            predictions,
            targets,
            force_weights,
            pressure_mean=target_mean[3],
            pressure_std=target_std[3],
        )
    return loss


def pressure_force_scores(predictions, targets, force_weights):
    """Compare integrated 3D pressure force and streamwise (z) drag component."""
    pred_force = (np.asarray(predictions)[:, 3:4] * np.asarray(force_weights)).sum(
        axis=0
    )
    true_force = (np.asarray(targets)[:, 3:4] * np.asarray(force_weights)).sum(axis=0)
    force_norm = float(np.linalg.norm(true_force))
    drag_norm = float(abs(true_force[2]))
    return {
        "pressure_force_relative_l2": float(
            np.linalg.norm(pred_force - true_force) / force_norm
        )
        if force_norm
        else float("nan"),
        "pressure_drag_relative_error": float(
            abs(pred_force[2] - true_force[2]) / drag_norm
        )
        if drag_norm
        else float("nan"),
    }


def field_scores(predictions, targets, surface):
    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    surface = np.asarray(surface, dtype=bool)
    if predictions.shape != targets.shape or predictions.shape != (len(surface), 4):
        raise ValueError("Expected matching [nodes, 4] predictions and targets.")
    if not surface.any() or surface.all():
        raise ValueError("A case must contain surface and exterior points.")
    pressure = targets[surface, 3]
    velocity = targets[~surface, :3]
    pressure_norm = np.linalg.norm(pressure)
    velocity_norm = np.linalg.norm(velocity)
    return {
        "pressure_relative_l2": float(
            np.linalg.norm(predictions[surface, 3] - pressure) / pressure_norm
        )
        if pressure_norm
        else float("nan"),
        "velocity_relative_l2": float(
            np.linalg.norm(predictions[~surface, :3] - velocity) / velocity_norm
        )
        if velocity_norm
        else float("nan"),
    }


def hybrid_edge_features(positions, edge_index):
    displacement = positions[edge_index[1]] - positions[edge_index[0]]
    distance = displacement.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.cat((displacement / distance, distance.log(), displacement), dim=1)


class BenchmarkModel(nn.Module):
    def __init__(
        self,
        kind,
        reference_path=None,
        hidden_dim=None,
        num_layers=None,
        num_heads=None,
    ):
        super().__init__()
        self.kind = kind
        hidden_dim = (
            hidden_dim
            if hidden_dim is not None
            else (256 if kind == "reference" else 32)
        )
        num_layers = (
            num_layers if num_layers is not None else (8 if kind == "reference" else 3)
        )
        num_heads = (
            num_heads if num_heads is not None else (8 if kind == "reference" else 4)
        )
        if kind in ("gnn", "gnn_hybrid_slice", *DOMAIN_KINDS):
            from model import Milestone1_GNN

            self.model = Milestone1_GNN(
                geom_dim=7,
                design_dim=0,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                out_dim=4,
                use_global=True,
                attention_tokens=32,
                attention_heads=num_heads,
                edge_dim=0 if kind == "gnn" else 7,
                global_mixer="latent" if kind == "gnn" else "slice",
                domain_kind=DOMAIN_KINDS.get(kind),
                position_dim=3,
            )
        elif kind == "local_transolver":
            from benchmarks.transolver.model import Transolver

            self.model = Transolver(
                geom_dim=7,
                design_dim=0,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                out_dim=4,
                num_heads=num_heads,
                num_slices=32,
            )
        elif kind == "reference":
            if reference_path is None:
                raise ValueError("The authors' Transolver repository path is required.")
            path = (
                Path(reference_path)
                / "Car-Design-ShapeNetCar"
                / "models"
                / "Transolver.py"
            )
            spec = importlib.util.spec_from_file_location(
                "shapenet_car_reference", path
            )
            if spec is None or spec.loader is None:
                raise ValueError(f"Cannot load reference model at {path}.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.model = module.Model(
                n_hidden=hidden_dim,
                n_layers=num_layers,
                space_dim=7,
                fun_dim=0,
                n_head=num_heads,
                mlp_ratio=2,
                out_dim=4,
                slice_num=32,
                unified_pos=False,
            )
        else:
            raise ValueError(f"Unknown ShapeNet-Car model: {kind}")

    def forward(self, inputs, positions, edge_index=None, domain=None):
        if self.kind == "reference":
            return self.model((SimpleNamespace(x=inputs, pos=positions), None))
        if (
            self.kind in ("gnn", "gnn_hybrid_slice", *DOMAIN_KINDS)
            and edge_index is None
        ):
            raise ValueError("The GNN requires mesh edges.")
        edge_attr = (
            hybrid_edge_features(positions, edge_index)
            if self.kind in ("gnn_hybrid_slice", *DOMAIN_KINDS)
            else None
        )
        if self.kind in DOMAIN_KINDS:
            if domain is None:
                raise ValueError("Missing wall mask and distance ratio.")
            return self.model(
                inputs,
                inputs.new_empty((len(inputs), 0)),
                edge_index,
                edge_attr,
                domain_inputs=(positions, *domain),
            )
        return self.model(
            inputs, inputs.new_empty((len(inputs), 0)), edge_index, edge_attr
        )
