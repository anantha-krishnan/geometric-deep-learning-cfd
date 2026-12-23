"""Common-domain remapping and multi-mesh evaluation metrics (Metrics A, B, and C)."""

from .metrics import (
    PHYSICAL_REGIONS,
    SURFACE_CHANNEL_NAMES,
    VOLUME_CHANNEL_NAMES,
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    compute_physical_region_masks,
    evaluate_native_accuracy,
    sample_physical_targets,
    surface_vertex_length_weights,
)
from .remapping import (
    ensure_ccw_connectivity,
    interpolate_surface_to_arc_grid,
    interpolate_volume_to_grid,
    make_common_volume_grid,
    measure_remapping_roundtrip_error,
)

__all__ = [
    "PHYSICAL_REGIONS",
    "SURFACE_CHANNEL_NAMES",
    "VOLUME_CHANNEL_NAMES",
    "aggregate_case_metrics",
    "compare_pair_on_common_domain",
    "compute_physical_region_masks",
    "ensure_ccw_connectivity",
    "evaluate_native_accuracy",
    "interpolate_surface_to_arc_grid",
    "interpolate_volume_to_grid",
    "make_common_volume_grid",
    "measure_remapping_roundtrip_error",
    "sample_physical_targets",
    "surface_vertex_length_weights",
]
