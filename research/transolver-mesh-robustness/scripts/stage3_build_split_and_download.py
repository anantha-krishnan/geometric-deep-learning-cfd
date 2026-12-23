"""Build the Stage 3 split, download only its meshes, and verify every file."""

import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import (
    HF_DATASET_REPO,
    HF_DATASET_REVISION,
    download_file,
    file_sha256_and_size,
    screen_metadata,
)
from src.data.hdf5_io import load_airfoil_hdf5
from src.data.splits import (
    LEVELS,
    PILOT_NACA_BY_ID,
    TRIPLET,
    build_split,
    parse_naca,
)

DATA_DIR = PROJECT_ROOT / "datasets" / "multi-fidelity-airfoil"
PILOT_MANIFEST_PATH = PROJECT_ROOT / "configs" / "stage1_pilot_manifest.json"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "stage3_split_manifest.json"
EXPECTED_FILES = 264


@dataclass(frozen=True)
class FileSpec:
    sample_id: str
    level: str
    n_nodes: int
    cd: float
    cl: float

    @property
    def dataset_path(self) -> str:
        return f"{self.sample_id}/{self.level}.h5"


class FileRecord(TypedDict):
    relative_path: str
    bytes: int
    sha256: str
    n_nodes: int
    n_surface_nodes: int
    cd_openfoam: float
    cl_openfoam: float


def _verify_file(
    path: Path, spec: FileSpec, fingerprint: tuple[str, int]
) -> FileRecord:
    sha256, size = fingerprint
    # The pinned file stores an uncompressed float64 matrix of 13 nodal fields.
    if size < spec.n_nodes * 13 * 8 or not h5py.is_hdf5(path):
        raise ValueError(f"Invalid HDF5 file or too small for its mesh: {path}")
    sample = load_airfoil_hdf5(path)
    if (sample.sample_id, sample.fidelity_id, len(sample.coords)) != (
        spec.sample_id,
        spec.level,
        spec.n_nodes,
    ):
        raise ValueError(f"Unexpected sample, fidelity or node count: {path}")

    # Read all numeric datasets, including raw fields and edge indices not exposed
    # directly by the loader, to catch corruption beyond the surface/reference data.
    def verify_finite(key: str, item: h5py.Dataset | h5py.Group) -> None:
        if (
            isinstance(item, h5py.Dataset)
            and item.dtype.kind in "biufc"
            and not np.isfinite(item[()]).all()
        ):
            raise ValueError(f"NaN or Inf in {path}:{key}")

    with h5py.File(path, "r") as h5:
        h5.visititems(verify_finite)

    flags = sample.on_surface[:, 0]
    surface_nodes = np.flatnonzero(flags == 1)
    if (
        surface_nodes.size == 0
        or not np.all((flags == 0) | (flags == 1))
        or not np.array_equal(surface_nodes, np.sort(sample.aero_to_internal))
    ):
        raise ValueError(f"on_surface disagrees with aero_to_internal: {path}")
    if (
        sample.cd_openfoam <= 0
        or not math.isclose(sample.cd_openfoam, spec.cd, rel_tol=1e-8, abs_tol=1e-12)
        or not math.isclose(sample.cl_openfoam, spec.cl, rel_tol=1e-8, abs_tol=1e-12)
    ):
        raise ValueError(f"Invalid or mismatched OpenFOAM coefficients: {path}")
    return FileRecord(
        relative_path=path.relative_to(PROJECT_ROOT).as_posix(),
        bytes=size,
        sha256=sha256,
        n_nodes=spec.n_nodes,
        n_surface_nodes=int(surface_nodes.size),
        cd_openfoam=sample.cd_openfoam,
        cl_openfoam=sample.cl_openfoam,
    )


def _ensure_file(
    spec: FileSpec, expected: tuple[str, int] | None
) -> tuple[FileRecord, bool]:
    path = DATA_DIR / spec.dataset_path
    if path.is_file():
        try:
            fingerprint = file_sha256_and_size(path)
            if expected is not None and fingerprint != expected:
                raise ValueError("Size or SHA-256 differs from the previous manifest")
            return _verify_file(path, spec, fingerprint), False
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print(f"Refreshing {spec.dataset_path}: {exc}", flush=True)
    fingerprint = download_file(spec.dataset_path, path)
    return _verify_file(path, spec, fingerprint), True


def _prior_fingerprints() -> dict[str, tuple[str, int]]:
    if not MANIFEST_PATH.is_file():
        return {}
    prior = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if (prior.get("dataset_repo"), prior.get("dataset_revision")) != (
        HF_DATASET_REPO,
        HF_DATASET_REVISION,
    ):
        raise ValueError("Existing Stage 3 manifest is not for the pinned dataset")
    return {
        record["relative_path"]: (record["sha256"], record["bytes"])
        for record in prior["files"]
    }


def main() -> None:
    pilot = json.loads(PILOT_MANIFEST_PATH.read_text(encoding="utf-8-sig"))
    if (pilot["dataset_repo"], pilot["dataset_revision"]) != (
        HF_DATASET_REPO,
        HF_DATASET_REVISION,
    ):
        raise ValueError("Stage 1 manifest is not for the pinned dataset")
    metadata_path = DATA_DIR / "metadata.csv"
    if file_sha256_and_size(metadata_path) != (
        pilot["metadata_file"]["sha256"],
        pilot["metadata_file"]["bytes"],
    ):
        raise ValueError(
            f"Metadata does not match the pinned Stage 1 input: {metadata_path}"
        )
    clean, _ = screen_metadata(metadata_path)
    if {
        sample_id: parse_naca(clean[sample_id][TRIPLET[0]]["case_id"])[0]
        for sample_id in PILOT_NACA_BY_ID
    } != PILOT_NACA_BY_ID:
        raise ValueError("Pilot codes in metadata do not match the D012 exclusions")

    split = build_split(clean)
    manifest = {
        "dataset_repo": HF_DATASET_REPO,
        "dataset_revision": HF_DATASET_REVISION,
        "metadata_file": pilot["metadata_file"],
        **split,
    }
    print(json.dumps(split["partition_summary"], indent=2), flush=True)

    specs = []
    for partition, cases in split["partitions"].items():
        for case in cases:
            sample_id = case["sample_id"]
            for level in (LEVELS["train"],) if partition == "train" else TRIPLET:
                row = clean[sample_id][level]
                specs.append(
                    FileSpec(
                        sample_id,
                        level,
                        int(row["n_nodes"]),
                        float(row["cd_openfoam"]),
                        float(row["cl_openfoam"]),
                    )
                )
    if (
        len(specs) != EXPECTED_FILES
        or len({spec.dataset_path for spec in specs}) != EXPECTED_FILES
    ):
        raise ValueError(f"Expected exactly {EXPECTED_FILES} unique HDF5 files")

    prior = _prior_fingerprints()
    records: list[FileRecord] = []
    downloaded_bytes = 0
    downloaded_files = 0
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(
                _ensure_file,
                spec,
                prior.get(
                    (DATA_DIR / spec.dataset_path).relative_to(PROJECT_ROOT).as_posix()
                ),
            ): spec
            for spec in specs
        }
        try:
            for future in as_completed(futures):
                record, downloaded = future.result()
                records.append(record)
                if downloaded:
                    downloaded_bytes += record["bytes"]
                    downloaded_files += 1
                if len(records) % 20 == 0 or len(records) == EXPECTED_FILES:
                    print(f"Verified {len(records)}/{EXPECTED_FILES} files", flush=True)
        except Exception as exc:
            for pending in futures:
                pending.cancel()
            raise RuntimeError(
                f"Failed to download or verify {futures[future].dataset_path}"
            ) from exc

    manifest["files"] = sorted(records, key=lambda record: record["relative_path"])
    partial = MANIFEST_PATH.with_suffix(".json.part")
    try:
        partial.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        partial.replace(MANIFEST_PATH)
    finally:
        partial.unlink(missing_ok=True)
    total_bytes = sum(record["bytes"] for record in records)
    print(
        f"Wrote {MANIFEST_PATH}: {len(records)}/{EXPECTED_FILES} verified, "
        f"{total_bytes:,} total bytes, {downloaded_bytes:,} downloaded ({downloaded_files} files)",
        flush=True,
    )


if __name__ == "__main__":
    main()
