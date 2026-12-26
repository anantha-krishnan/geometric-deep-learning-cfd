"""Physical quadrature, surface ordering, and aerodynamic force integration."""

from .forces import (
    ForceBreakdown,
    check_pressure_gauge_invariance,
    integrate_airfoil_forces,
)
from .quadrature import (
    nodal_area_weights,
    sdf_compensated_area_weights,
    surface_arc_length_order,
    triangle_signed_areas,
    weighted_rel_l2,
    weighted_rmse,
)
from .se2_features import (
    SE2_CONTINUOUS_CHANNEL_INDICES,
    SE2_FEATURE_DIM,
    SE2_FEATURE_NAMES,
    SE2FeatureNormalizer,
    build_se2_features,
    closest_surface_displacement,
    detect_airfoil_le_te,
    wind_basis_from_u_in,
)

__all__ = [
    "SE2_CONTINUOUS_CHANNEL_INDICES",
    "SE2_FEATURE_DIM",
    "SE2_FEATURE_NAMES",
    "ForceBreakdown",
    "SE2FeatureNormalizer",
    "build_se2_features",
    "check_pressure_gauge_invariance",
    "closest_surface_displacement",
    "detect_airfoil_le_te",
    "integrate_airfoil_forces",
    "nodal_area_weights",
    "sdf_compensated_area_weights",
    "surface_arc_length_order",
    "triangle_signed_areas",
    "weighted_rel_l2",
    "weighted_rmse",
    "wind_basis_from_u_in",
]
