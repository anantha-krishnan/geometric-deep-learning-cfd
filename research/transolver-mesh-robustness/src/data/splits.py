"""Deterministic, shape-disjoint case selection for Stage 3."""

import math
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Mapping
from random import Random
from statistics import median
from typing import TypedDict

from src.data.download import ALL_LEVELS

LEVELS = {"coarse": "00", "medium": "07", "finer": "09", "train": "07"}
TRIPLET = (LEVELS["coarse"], LEVELS["medium"], LEVELS["finer"])
SPLIT_COUNTS = {"train": 96, "val": 16, "test": 40}
SPLIT_SEED = 202603
PILOT_NACA_BY_ID = {
    "00829": "1211",
    "00560": "3319",
    "00410": "17014",
    "01875": "23114",
}
EXCLUDED_PILOT_IDS = frozenset(PILOT_NACA_BY_ID)
EXCLUDED_PILOT_NACA_CODES = frozenset(PILOT_NACA_BY_ID.values())
_AOA_CUTOFFS = (0, 5, 10)
_ASSIGNMENT_ORDER = ("val", "test", "train")


class SplitCase(TypedDict):
    sample_id: str
    case_id: str
    naca_code: str
    naca_family: str
    reynolds: float
    aoa_deg: float
    u_inf: float


type CleanMetadata = Mapping[str, Mapping[str, Mapping[str, str]]]


def parse_naca(case_id: str) -> tuple[str, str]:
    """Return the code (including leading zeros) and its digit family."""
    matches = re.findall(r"(?:^|_)naca([0-9]{4,5})(?=_|$)", case_id)
    if len(matches) != 1:
        raise ValueError(f"Expected one NACA code in case_id: {case_id!r}")
    code = matches[0]
    return code, f"{len(code)}-digit"


def _eligible_groups(clean: CleanMetadata) -> dict[str, list[SplitCase]]:
    groups: dict[str, list[SplitCase]] = defaultdict(list)
    for sample_id, levels in sorted(clean.items()):
        row = levels[TRIPLET[0]]
        code, family = parse_naca(row["case_id"])
        if sample_id in EXCLUDED_PILOT_IDS or code in EXCLUDED_PILOT_NACA_CODES:
            continue
        coarse, medium, finer = (int(levels[level]["n_nodes"]) for level in TRIPLET)
        if not (coarse < medium < finer) or not all(
            math.isfinite(cd) and cd > 0
            for cd in (float(levels[level]["cd_openfoam"]) for level in ALL_LEVELS)
        ):
            continue
        groups[code].append(
            SplitCase(
                sample_id=sample_id,
                case_id=row["case_id"],
                naca_code=code,
                naca_family=family,
                reynolds=float(row["reynolds"]),
                aoa_deg=float(row["aoa_deg"]),
                u_inf=float(row["u_inf"]),
            )
        )
    return groups


def _stratified_draw(
    pool: list[SplitCase],
    count: int,
    strata: tuple[Callable[[SplitCase], int], ...],
    rng: Random,
) -> list[SplitCase]:
    if count == 0:
        return []
    if not strata:
        return rng.sample(pool, count)

    key, *remaining_strata = strata
    bins: dict[int, list[SplitCase]] = defaultdict(list)
    for case in pool:
        bins[key(case)].append(case)

    # Largest remainders preserve the requested total at each nested stratum.
    quotas = {k: divmod(count * len(bins[k]), len(pool)) for k in sorted(bins)}
    extra = count - sum(base for base, _ in quotas.values())
    round_up = set(sorted(quotas, key=lambda k: (-quotas[k][1], k))[:extra])
    return [
        case
        for k, (base, _) in quotas.items()
        for case in _stratified_draw(
            bins[k], base + (k in round_up), tuple(remaining_strata), rng
        )
    ]


def _range_summary(values: list[float]) -> dict[str, float]:
    return {"min": min(values), "median": median(values), "max": max(values)}


def _summarize(cases: list[SplitCase]) -> dict:
    return {
        "count": len(cases),
        "unique_naca_count": len({case["naca_code"] for case in cases}),
        "naca_family_counts": {
            family: sum(case["naca_family"] == family for case in cases)
            for family in ("4-digit", "5-digit")
        },
        "reynolds": _range_summary([case["reynolds"] for case in cases]),
        "aoa_deg": _range_summary([case["aoa_deg"] for case in cases]),
        "high_aoa_count": sum(case["aoa_deg"] > _AOA_CUTOFFS[-1] for case in cases),
    }


def build_split(clean: CleanMetadata, split_seed: int = SPLIT_SEED) -> dict:
    """Use one seeded representative per shape, then stratify on family/AoA/Re."""
    groups = _eligible_groups(clean)
    required = sum(SPLIT_COUNTS.values())
    if len(groups) < required:
        raise ValueError(f"Need {required} eligible NACA codes; found {len(groups)}")

    rng = Random(split_seed)
    pool = [rng.choice(groups[code]) for code in sorted(groups)]
    re_values = sorted(case["reynolds"] for case in pool)
    re_cutoffs = (re_values[len(pool) // 3], re_values[2 * len(pool) // 3])
    strata: tuple[Callable[[SplitCase], int], ...] = (
        lambda case: len(case["naca_code"]),
        lambda case: bisect_left(_AOA_CUTOFFS, case["aoa_deg"]),
        lambda case: bisect_left(re_cutoffs, case["reynolds"]),
    )

    selected = {}
    for name in _ASSIGNMENT_ORDER:
        cases = _stratified_draw(pool, SPLIT_COUNTS[name], strata, rng)
        selected[name] = sorted(cases, key=lambda case: case["sample_id"])
        used = {case["naca_code"] for case in cases}
        pool = [case for case in pool if case["naca_code"] not in used]

    partitions = {name: selected[name] for name in SPLIT_COUNTS}
    summary = {name: _summarize(cases) for name, cases in partitions.items()}
    for name, stats in summary.items():
        if not stats["high_aoa_count"] or not all(stats["naca_family_counts"].values()):
            raise ValueError(
                f"Stratification failed to cover both families and high AoA in {name}"
            )

    manifest = {
        "split_seed": split_seed,
        "levels": dict(LEVELS),
        "excluded_pilot_ids": sorted(EXCLUDED_PILOT_IDS),
        "excluded_pilot_naca_codes": sorted(EXCLUDED_PILOT_NACA_CODES),
        "selection_rule": {
            "clean_case_count": len(clean),
            "clean_unique_naca_count": len(
                {
                    parse_naca(levels[TRIPLET[0]]["case_id"])[0]
                    for levels in clean.values()
                }
            ),
            "eligible_case_count": sum(map(len, groups.values())),
            "eligible_unique_naca_count": len(groups),
            "representative": (
                "One uniform seeded draw per NACA code, traversing codes in sorted "
                "order and candidates in sample_id order."
            ),
            "assignment": (
                "Use the same seeded RNG to sample without replacement from the remaining "
                "representatives. Apportion each partition by largest remainder within nested "
                "family, AoA and Re strata; break quota ties by ascending stratum key. "
                "Cutoffs are upper-inclusive; Re cutoffs are representative-pool tertiles."
            ),
            "partition_order": list(_ASSIGNMENT_ORDER),
            "aoa_cutoffs_deg": list(_AOA_CUTOFFS),
            "reynolds_cutoffs": list(re_cutoffs),
        },
        "partition_summary": summary,
        "partitions": partitions,
    }
    verify_split_integrity(manifest)
    return manifest


def verify_split_integrity(manifest: dict) -> None:
    """Raise ValueError for wrong counts, leaked IDs/shapes or altered exclusions."""
    for name, excluded in (
        ("excluded_pilot_ids", EXCLUDED_PILOT_IDS),
        ("excluded_pilot_naca_codes", EXCLUDED_PILOT_NACA_CODES),
    ):
        entries = manifest.get(name)
        if (
            not isinstance(entries, list)
            or len(entries) != len(excluded)
            or set(entries) != excluded
        ):
            raise ValueError(f"Incorrect pilot exclusions: {name}")

    partitions = manifest.get("partitions")
    if not isinstance(partitions, dict) or partitions.keys() != SPLIT_COUNTS.keys():
        raise ValueError("Expected exactly train, val and test partitions")
    seen_ids: set[str] = set()
    seen_codes: set[str] = set()
    for name, count in SPLIT_COUNTS.items():
        cases = partitions[name]
        if not isinstance(cases, list) or len(cases) != count:
            raise ValueError(f"Expected {count} cases in {name}")
        for case in cases:
            sample_id, code = case["sample_id"], case["naca_code"]
            if sample_id in EXCLUDED_PILOT_IDS or code in EXCLUDED_PILOT_NACA_CODES:
                raise ValueError(
                    f"Pilot case or NACA code in {name}: {sample_id}/{code}"
                )
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id in {name}: {sample_id}")
            if code in seen_codes:
                raise ValueError(f"Duplicate NACA code in {name}: {code}")
            if parse_naca(case["case_id"]) != (code, case["naca_family"]):
                raise ValueError(f"Mismatched NACA metadata in {name}: {sample_id}")
            seen_ids.add(sample_id)
            seen_codes.add(code)
