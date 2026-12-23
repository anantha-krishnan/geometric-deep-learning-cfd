"""Download and screen the pinned multi-fidelity airfoil dataset."""

import csv
import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from statistics import median
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

HF_DATASET_REPO = "psetinek/multi-fidelity-airfoil"
HF_DATASET_REVISION = "bd26bb81374b828cc35bc5b18a1bd5165148c9f3"
ALL_LEVELS = tuple(f"{index:02d}" for index in range(11))
PILOT_LEVELS = ("00", "05", "08", "10")
_CHUNK_SIZE = 1024 * 1024
_CASE_COLUMNS = ("case_id", "reynolds", "aoa_deg", "u_inf")
_NUMERIC_COLUMNS = (
    "fidelity_index",
    "fidelity_raw",
    "meshing_fidelity",
    "dofs",
    "n_nodes",
    "simulation_time_raw",
    "reynolds",
    "aoa_deg",
    "u_inf",
    "cd_openfoam",
    "cl_openfoam",
    "rel_residual",
    "rel_l2_error_ux",
    "rel_l2_error_uy",
    "rel_l2_error_p",
    "rel_l2_error_wss",
    "rel_l2_error",
    "simulation_time",
    "cd_rel_amp",
)
_REQUIRED_COLUMNS = {
    "sample_id",
    "fidelity_id",
    "status",
    "is_clean",
    *_CASE_COLUMNS,
    *_NUMERIC_COLUMNS,
}


@dataclass(frozen=True)
class PilotCase:
    """Operating conditions and shape for a selected development case."""

    sample_id: str
    case_id: str
    naca_code: str
    reynolds: float
    aoa_deg: float
    u_inf: float


@dataclass(frozen=True)
class ScreeningSummary:
    """Counts by reason may overlap; each excluded case is counted once overall."""

    total_rows: int
    screened_cases: int
    clean_cases: int
    excluded_cases: int
    excluded_sample_ids: list[str]
    excluded_by_reason: dict[str, int]


def file_sha256_and_size(path: Path) -> tuple[str, int]:
    """Return the hexadecimal SHA-256 digest and byte size in one pass."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest(), stream.tell()


def download_file(rel_path: str, destination: Path) -> tuple[str, int]:
    """Download one pinned file and return its (SHA-256, bytes)."""
    relative = PurePosixPath(rel_path)
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in rel_path
    ):
        raise ValueError(f"Expected a dataset-relative POSIX path, got {rel_path!r}")
    url = (
        f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/"
        f"{HF_DATASET_REVISION}/{quote(relative.as_posix())}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    for attempt in range(3):
        digest = hashlib.sha256()
        size = 0
        try:
            with urlopen(url, timeout=60) as response, part.open("wb") as stream:
                expected = response.headers.get("Content-Length")
                while chunk := response.read(_CHUNK_SIZE):
                    stream.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                if size == 0 or (expected is not None and size != int(expected)):
                    raise URLError(f"Incomplete download for {rel_path}: {size} bytes")
            part.replace(destination)
            return digest.hexdigest(), size
        except (URLError, TimeoutError) as exc:
            if attempt == 2 or (
                isinstance(exc, HTTPError)
                and exc.code not in {408, 429, 500, 502, 503, 504}
            ):
                raise
        finally:
            part.unlink(missing_ok=True)
        sleep(2**attempt)
    raise AssertionError("Download retry loop did not return or raise")


def _exclusion_reasons(rows: list[dict[str, str]]) -> set[str]:
    reasons = set()
    if Counter(row["fidelity_id"] for row in rows) != Counter(ALL_LEVELS):
        reasons.add("incomplete_or_duplicate_levels")
    if len({tuple(row[key] for key in _CASE_COLUMNS) for row in rows}) != 1:
        reasons.add("inconsistent_case_metadata")
    for row in rows:
        if row["status"].strip() != "ok":
            reasons.add("status_not_ok")
        if row["is_clean"].strip().lower() != "true":
            reasons.add("not_marked_clean")
        for name in _NUMERIC_COLUMNS:
            value = row[name].strip()
            # This revision does not report residuals (blank at every level).
            if name == "rel_residual" and not value:
                continue
            try:
                number = float(value)
            except ValueError:
                reasons.add("invalid_numeric")
                continue
            if not math.isfinite(number):
                reasons.add("invalid_numeric")
            elif name == "cd_openfoam" and number <= 0:
                reasons.add("nonpositive_cd")
            elif (
                name == "rel_l2_error"
                and row["fidelity_id"] in ALL_LEVELS[1:-1]
                and number > 1
            ):
                reasons.add("intermediate_rel_l2_gt_1")
    return reasons


def screen_metadata(
    path: Path,
) -> tuple[dict[str, dict[str, dict[str, str]]], ScreeningSummary]:
    """Screen every level of every case; return clean rows keyed by sample and level."""
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, restval="")
        missing = _REQUIRED_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        for row in reader:
            sample_id = row["sample_id"]
            if not re.fullmatch(r"[0-9]{5}", sample_id):
                raise ValueError(
                    f"Malformed sample_id at {path}:{reader.line_num}: {sample_id!r}"
                )
            grouped[sample_id].append(row)

    clean = {}
    exclusions = []
    counts: Counter[str] = Counter()
    for sample_id, rows in sorted(grouped.items()):
        reasons = _exclusion_reasons(rows)
        if reasons:
            exclusions.append(sample_id)
            counts.update(reasons)
        else:
            clean[sample_id] = {row["fidelity_id"]: row for row in rows}
    return clean, ScreeningSummary(
        total_rows=sum(map(len, grouped.values())),
        screened_cases=len(grouped),
        clean_cases=len(clean),
        excluded_cases=len(exclusions),
        excluded_sample_ids=exclusions,
        excluded_by_reason=dict(sorted(counts.items())),
    )


def _normal_pilot_levels(levels: Mapping[str, Mapping[str, str]]) -> bool:
    rows = [levels[level] for level in PILOT_LEVELS]
    nodes = [int(row["n_nodes"]) for row in rows]
    errors = [float(row["rel_l2_error"]) for row in rows]
    return all(a < b for a, b in pairwise(nodes)) and all(
        a >= b >= 0 for a, b in pairwise(errors)
    )


def select_pilot_cases(
    clean: Mapping[str, Mapping[str, Mapping[str, str]]],
) -> list[PilotCase]:
    """Select distinct NACA codes near the median Re of four clean strata.

    Low/mid/high are tertiles by case Reynolds number, with cutoffs computed
    before filtering for mesh growth and nonincreasing pilot-level L2 error.
    """
    reynolds = sorted(float(levels["00"]["reynolds"]) for levels in clean.values())
    if len(reynolds) < 4:
        raise ValueError("Not enough clean cases to select a four-case pilot")
    lower, upper = reynolds[len(reynolds) // 3], reynolds[2 * len(reynolds) // 3]
    strata: list[list[PilotCase]] = [[], [], [], []]
    for sample_id, levels in clean.items():
        row = levels["00"]
        naca = re.search(r"_naca([0-9]{4,5})_", row["case_id"])
        if naca is None or not _normal_pilot_levels(levels):
            continue
        code = naca[1]
        re_value, aoa = float(row["reynolds"]), float(row["aoa_deg"])
        candidate = PilotCase(
            sample_id, row["case_id"], code, re_value, aoa, float(row["u_inf"])
        )
        if len(code) == 4 and aoa < 0 and re_value < lower:
            strata[0].append(candidate)
        elif len(code) == 4 and 2 <= aoa <= 7 and lower <= re_value < upper:
            strata[1].append(candidate)
        elif len(code) == 5 and 2 <= aoa <= 7 and upper <= re_value:
            strata[2].append(candidate)
        elif len(code) == 5 and aoa > 10:
            strata[3].append(candidate)

    def select(index: int, used: frozenset[str]) -> list[PilotCase] | None:
        if index == len(strata):
            return []
        candidates = strata[index]
        if not candidates:
            return None
        target = median(case.reynolds for case in candidates)
        for case in sorted(
            candidates, key=lambda case: (abs(case.reynolds - target), case.sample_id)
        ):
            if case.naca_code not in used:
                remainder = select(index + 1, used | {case.naca_code})
                if remainder is not None:
                    return [case, *remainder]
        return None

    selected = select(0, frozenset())
    if selected is None:
        raise ValueError(
            "No selection covers all four pilot strata with distinct NACA shapes"
        )
    return selected
