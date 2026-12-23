"""Read the pinned multi-fidelity airfoil HDF5 schema."""

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class AirfoilSample:
    """Nodal fields, surface topology, and OpenFOAM references for one mesh."""

    sample_id: str
    fidelity_id: str
    coords: npt.NDArray
    u_in: npt.NDArray
    sdf: npt.NDArray
    normals: npt.NDArray
    on_surface: npt.NDArray
    u: npt.NDArray
    p: npt.NDArray
    wss: npt.NDArray
    fidelity_raw: float
    connectivity: npt.NDArray
    aero_line_connectivity: npt.NDArray
    aero_line_length: npt.NDArray
    aero_line_normals: npt.NDArray
    aero_to_internal: npt.NDArray
    cd_openfoam: float
    cl_openfoam: float
    metadata_json: dict
    coeff_ref_json: dict | None
    raw_keys: list[str]
    raw_dtypes: dict[str, str]


def _array(h5: h5py.File, key: str) -> npt.NDArray:
    item = h5[key]
    if not isinstance(item, h5py.Dataset):
        raise TypeError(f"{key} is not an HDF5 dataset")
    return np.asarray(item[()])


def _scalar(h5: h5py.File, key: str) -> float:
    value = _array(h5, key)
    if value.ndim != 0:
        raise ValueError(f"{key} is not scalar: {value.shape}")
    return float(value.item())


def _json_object(raw: str | bytes, key: str) -> dict:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise TypeError(f"{key} must contain a JSON object")
    return value


def load_airfoil_hdf5(path: Path, dtype: npt.DTypeLike = np.float64) -> AirfoilSample:
    """Read one level using stored channel indices and leave topology indices integral.

    The upstream path is ``<sample_id>/<fidelity_id>.h5``; the root metadata
    records the fidelity ID but not the sample ID. Raw keys are dataset paths.
    """
    target_dtype = np.dtype(dtype)
    if target_dtype.kind != "f":
        raise ValueError(f"Expected a floating-point dtype, got {target_dtype}")
    with h5py.File(path, "r") as h5:
        raw_dtypes: dict[str, str] = {}

        def record_dtype(key: str, item: h5py.Group | h5py.Dataset) -> None:
            if isinstance(item, h5py.Dataset):
                raw_dtypes[key] = str(item.dtype)

        h5.visititems(record_dtype)
        fields = _array(h5, "data/fields").astype(target_dtype, copy=False)
        if fields.ndim != 2:
            raise ValueError(f"Expected a nodal field matrix, got {fields.shape}")

        def channel(name: str, width: int) -> npt.NDArray:
            indices = _array(h5, f"channels/{name}")
            if (
                indices.shape != (width,)
                or indices.dtype.kind not in "iu"
                or np.any(indices < 0)
                or np.any(indices >= fields.shape[1])
            ):
                raise ValueError(f"Invalid channel indices for {name}: {indices}")
            return fields[:, indices]

        connectivity = _array(h5, "mesh/connectivity")
        surface_edges = _array(h5, "mesh/aero_line_connectivity")
        surface_lengths = _array(h5, "mesh/aero_line_length")
        surface_normals = _array(h5, "mesh/aero_line_normals")
        surface_mapping = _array(h5, "mesh/aero_to_internal")
        if (
            connectivity.ndim != 2
            or connectivity.shape[1] != 3
            or connectivity.dtype.kind not in "iu"
        ):
            raise ValueError("mesh/connectivity must be an integral (T, 3) matrix")
        if (
            surface_edges.ndim != 2
            or surface_edges.shape[1] != 2
            or surface_edges.dtype.kind not in "iu"
        ):
            raise ValueError(
                "mesh/aero_line_connectivity must be an integral (S, 2) matrix"
            )
        segments = surface_edges.shape[0]
        if surface_lengths.shape != (segments,) or surface_normals.shape != (
            segments,
            2,
        ):
            raise ValueError(
                "Surface lengths and normals must match the surface segments"
            )
        if surface_mapping.ndim != 1 or surface_mapping.dtype.kind not in "iu":
            raise ValueError("mesh/aero_to_internal must be an integral (A,) vector")

        metadata = _json_object(h5.attrs["metadata_json"], "metadata_json")
        coeff_ref = h5.attrs.get("coeff_ref_json")
        return AirfoilSample(
            sample_id=path.parent.name,
            fidelity_id=str(metadata["fidelity_id"]),
            coords=channel("coords", 2),
            u_in=channel("u_in", 2),
            sdf=channel("sdf", 1),
            normals=channel("normals", 2),
            on_surface=channel("on_surface", 1),
            u=channel("u", 2),
            p=channel("p", 1),
            wss=channel("wss", 2),
            fidelity_raw=_scalar(h5, "cond/fidelity_raw"),
            connectivity=connectivity,
            aero_line_connectivity=surface_edges,
            aero_line_length=surface_lengths.astype(target_dtype, copy=False),
            aero_line_normals=surface_normals.astype(target_dtype, copy=False),
            aero_to_internal=surface_mapping,
            cd_openfoam=_scalar(h5, "reference/cd_openfoam"),
            cl_openfoam=_scalar(h5, "reference/cl_openfoam"),
            metadata_json=metadata,
            coeff_ref_json=_json_object(coeff_ref, "coeff_ref_json")
            if coeff_ref is not None
            else None,
            raw_keys=list(raw_dtypes),
            raw_dtypes=raw_dtypes,
        )
