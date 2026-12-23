"""Training objectives and baseline trainer for the airfoil mesh-robustness study."""

from .losses import AirfoilRelL2Loss
from .trainer import (
    TrainConfig,
    evaluate_val_loss,
    git_provenance,
    run_training,
    seed_everything,
)

__all__ = [
    "AirfoilRelL2Loss",
    "TrainConfig",
    "evaluate_val_loss",
    "git_provenance",
    "run_training",
    "seed_everything",
]
