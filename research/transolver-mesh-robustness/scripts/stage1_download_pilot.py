"""Download only the four Stage 1 pilot cases and write a reproducibility manifest."""

import json
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download import (
    HF_DATASET_REPO,
    HF_DATASET_REVISION,
    PILOT_LEVELS,
    download_file,
    screen_metadata,
    select_pilot_cases,
)

DATA_DIR = PROJECT_ROOT / "datasets" / "multi-fidelity-airfoil"
MANIFEST_PATH = PROJECT_ROOT / "configs" / "stage1_pilot_manifest.json"


def _download_record(rel_path: str) -> dict[str, str | int]:
    path = DATA_DIR / rel_path
    sha256, size = download_file(rel_path, path)
    print(f"{rel_path}: {size:,} bytes", flush=True)
    return {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": size,
        "sha256": sha256,
    }


def main() -> None:
    metadata_file = _download_record("metadata.csv")
    clean, summary = screen_metadata(DATA_DIR / "metadata.csv")
    selected = select_pilot_cases(clean)
    print(
        f"Screened {summary.screened_cases:,} cases: {summary.clean_cases:,} clean, {summary.excluded_cases} excluded",
        flush=True,
    )
    files = [
        _download_record(f"{case.sample_id}/{level}.h5")
        for case in selected
        for level in PILOT_LEVELS
    ]
    manifest = {
        "dataset_repo": HF_DATASET_REPO,
        "dataset_revision": HF_DATASET_REVISION,
        "timestamp": datetime.now(UTC).isoformat(),
        "screening_summary": asdict(summary),
        "pilot_cases": [asdict(case) for case in selected],
        "pilot_levels": PILOT_LEVELS,
        "metadata_file": metadata_file,
        "files": files,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    part = MANIFEST_PATH.with_suffix(".json.part")
    try:
        part.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        part.replace(MANIFEST_PATH)
    finally:
        part.unlink(missing_ok=True)
    print(f"Wrote {MANIFEST_PATH} ({len(files)} HDF5 files)", flush=True)


if __name__ == "__main__":
    main()
