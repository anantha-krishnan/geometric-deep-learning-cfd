"""Exercise the metadata CSV and pinned HDF5 loading contracts."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from data.download import ALL_LEVELS, screen_metadata
from data.hdf5_io import load_airfoil_hdf5


def test_screen_metadata_excludes_entire_cases(tmp_path: Path) -> None:
    rows = pd.DataFrame(
        {
            "sample_id": sample,
            "case_id": f"case_{sample}",
            "fidelity_id": level,
            "fidelity_index": int(level),
            "fidelity_raw": int(level) / 10,
            "meshing_fidelity": int(level) / 10,
            "dofs": 13 * 100,
            "n_nodes": 100,
            "simulation_time_raw": 40.0,
            "reynolds": 3e6,
            "aoa_deg": 5.0,
            "u_inf": 46.5,
            "status": "ok",
            "is_clean": True,
            "cd_openfoam": -0.003 if sample == "00002" and level == "00" else 0.01,
            "cl_openfoam": 0.8,
            "rel_residual": "",
            "rel_l2_error_ux": 0.1,
            "rel_l2_error_uy": 0.1,
            "rel_l2_error_p": 0.1,
            "rel_l2_error_wss": 1.2,
            # The threshold only applies to the combined error at intermediate levels.
            "rel_l2_error": 1.1
            if level == "00" or (sample == "00003" and level == "05")
            else 1.0,
            "simulation_time": 0.4,
            "cd_rel_amp": 0.01,
        }
        for sample in ("00001", "00002", "00003")
        for level in ALL_LEVELS
    )
    path = tmp_path / "metadata.csv"
    rows.to_csv(path, index=False)

    clean, summary = screen_metadata(path)

    assert list(clean) == ["00001"]
    assert tuple(clean["00001"]) == ALL_LEVELS
    assert clean["00001"]["00"]["rel_residual"] == ""
    assert summary.total_rows == 33
    assert (summary.screened_cases, summary.clean_cases, summary.excluded_cases) == (
        3,
        1,
        2,
    )
    assert summary.excluded_sample_ids == ["00002", "00003"]
    assert summary.excluded_by_reason == {
        "intermediate_rel_l2_gt_1": 1,
        "nonpositive_cd": 1,
    }


@pytest.fixture
def synthetic_hdf5(tmp_path: Path) -> Path:
    path = tmp_path / "00001" / "05.h5"
    path.parent.mkdir()
    xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
    edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64)
    tangent = xy[edges[:, 1]] - xy[edges[:, 0]]
    lengths = np.linalg.norm(tangent, axis=1)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0])) / lengths[:, None]
    fields = np.column_stack(
        (
            xy,
            np.tile([5, 1], (4, 1)),
            [0, 0, 0, 0.4],
            np.zeros((4, 2)),
            [1, 1, 1, 0],
            np.arange(8).reshape(4, 2),
            [2.4, 3.2, 4.1, 5.3],
            [[0.1, 0.3], [0.2, 0.4], [0.3, 0.5], [0, 0]],
        )
    )
    with h5py.File(path, "w") as h5:
        h5["data/fields"] = fields
        h5["data/edge_index"] = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
        for name, indices in {
            "coords": [0, 1],
            "u_in": [2, 3],
            "sdf": [4],
            "normals": [5, 6],
            "on_surface": [7],
            "u": [8, 9],
            "p": [10],
            "wss": [11, 12],
        }.items():
            h5[f"channels/{name}"] = np.array(indices, dtype=np.int64)
        h5["cond/fidelity_raw"] = 0.5
        h5["mesh/connectivity"] = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int32)
        h5["mesh/aero_line_connectivity"] = edges
        h5["mesh/aero_line_length"] = lengths
        h5["mesh/aero_line_normals"] = normals
        h5["mesh/aero_to_internal"] = np.arange(3, dtype=np.int64)
        h5["reference/cd_openfoam"] = 0.012
        h5["reference/cl_openfoam"] = 0.8
        h5.attrs["metadata_json"] = json.dumps({"fidelity_id": "05", "status": "ok"})
        h5.attrs["coeff_ref_json"] = json.dumps({"Cd": 0.012, "Cl": 0.8})
    return path


def test_load_airfoil_hdf5_reads_channels_and_preserves_topology(
    synthetic_hdf5: Path,
) -> None:
    sample = load_airfoil_hdf5(synthetic_hdf5, dtype=np.float32)

    assert (sample.sample_id, sample.fidelity_id, sample.fidelity_raw) == (
        "00001",
        "05",
        0.5,
    )
    assert sample.p.shape == sample.sdf.shape == sample.on_surface.shape == (4, 1)
    for vector in (sample.coords, sample.u_in, sample.normals, sample.u, sample.wss):
        assert vector.shape == (4, 2)
        assert vector.dtype == np.dtype("float32")
    np.testing.assert_array_equal(sample.u, [[0, 1], [2, 3], [4, 5], [6, 7]])
    np.testing.assert_allclose(sample.p[:, 0], [2.4, 3.2, 4.1, 5.3])
    np.testing.assert_array_equal(sample.aero_to_internal, [0, 1, 2])
    assert sample.connectivity.dtype == np.dtype("int32")
    assert sample.aero_line_connectivity.dtype == np.dtype("int64")
    assert sample.aero_to_internal.dtype == np.dtype("int64")
    assert (
        sample.aero_line_length.dtype
        == sample.aero_line_normals.dtype
        == np.dtype("float32")
    )
    assert (sample.cd_openfoam, sample.cl_openfoam) == (0.012, 0.8)
    assert sample.metadata_json == {"fidelity_id": "05", "status": "ok"}
    assert sample.coeff_ref_json == {"Cd": 0.012, "Cl": 0.8}
    assert len(sample.raw_keys) == 18
    assert sample.raw_dtypes["data/fields"] == "float64"
    assert sample.raw_dtypes["mesh/connectivity"] == "int32"


def test_load_airfoil_hdf5_honors_stored_channel_indices(synthetic_hdf5: Path) -> None:
    with h5py.File(synthetic_hdf5, "r+") as h5:
        h5["channels/u"][...] = [9, 8]

    sample = load_airfoil_hdf5(synthetic_hdf5)
    np.testing.assert_array_equal(sample.u, [[1, 0], [3, 2], [5, 4], [7, 6]])


def test_load_airfoil_hdf5_real_pilot_if_present() -> None:
    path = (
        Path(__file__).resolve().parents[1]
        / "datasets"
        / "multi-fidelity-airfoil"
        / "00560"
        / "00.h5"
    )
    if not path.is_file():
        pytest.skip("Stage 1 pilot HDF5 not downloaded")

    sample = load_airfoil_hdf5(path)
    assert (sample.sample_id, sample.fidelity_id) == ("00560", "00")
    assert sample.coords.shape == (7778, 2)
    assert sample.connectivity.shape == (15144, 3)
    assert np.isfinite(sample.p).all()
    np.testing.assert_array_equal(
        np.flatnonzero(sample.on_surface[:, 0] > 0.5), np.sort(sample.aero_to_internal)
    )
