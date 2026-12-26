"""Select unused train-defined tails and run CFD-only Metric C on the frozen cohort."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data.download import (
    HF_DATASET_REPO,
    HF_DATASET_REVISION,
    file_sha256_and_size,
    screen_metadata,
)
from data.hdf5_io import load_airfoil_hdf5
from data.splits import SplitCase, _eligible_groups, verify_split_integrity
from eval.metrics import compare_pair_on_common_domain, sample_physical_targets
from eval.remapping import make_common_volume_grid

LEVELS = ("00", "07", "09")
MAX_CASES = 36
MAX_BYTES = 1_500_000_000
OUTPUT = ROOT / "artifacts" / "exploratory_cfd_v1"
DATA = ROOT / "datasets" / "multi-fidelity-airfoil"
PRIMARY = ("volume_rel_l2", "surface_rel_l2", "abs_diff_cd", "abs_diff_cl")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".json.part")
    pending.write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    pending.replace(path)


def thickness(case: SplitCase) -> int:
    return int(case["naca_code"][-2:])


def camber4(case: SplitCase) -> int | None:
    code = case["naca_code"]
    return int(code[0]) if len(code) == 4 else None


def hdf5_naca(digits: list[int]) -> str:
    if len(digits) not in (3, 4):
        raise ValueError(f"Unexpected NACA digit representation: {digits}")
    return "".join(str(v) for v in digits[:-1]) + f"{digits[-1]:02d}"


def profile_key(code: str) -> str:
    # Pinned upstream naca_generator.py: zero M (4-digit) or L (5-digit)
    # gives a flat camber line and the same thickness law in both families.
    return f"symmetric:{code[-2:]}" if code[0] == "0" else code


def stats(values: list[float | int]) -> dict[str, float]:
    low, high = np.quantile(values, [0.05, 0.95], method="linear")
    return {
        "min": min(values),
        "p05": float(low),
        "p95": float(high),
        "max": max(values),
    }


def choose(train: list[SplitCase], pool: list[SplitCase]) -> dict[str, Any]:
    bounds = {
        "aoa": stats([c["aoa_deg"] for c in train]),
        "re": stats([c["reynolds"] for c in train]),
        "speed": stats([c["u_inf"] for c in train]),
        "thickness": stats([thickness(c) for c in train]),
        "camber4": stats([v for c in train if (v := camber4(c)) is not None]),
    }
    b = bounds
    tails = {
        "high_aoa": [c for c in pool if c["aoa_deg"] > b["aoa"]["p95"]],
        "high_re": [c for c in pool if c["reynolds"] > b["re"]["p95"]],
        "low_re": [c for c in pool if c["reynolds"] < b["re"]["p05"]],
        "thick": [c for c in pool if thickness(c) >= b["thickness"]["p95"]],
        "high_camber4": [
            c for c in pool if (v := camber4(c)) is not None and v > b["camber4"]["p95"]
        ],
    }
    beyond = {
        "high_aoa": [c for c in pool if c["aoa_deg"] > b["aoa"]["max"]],
        "high_re": [c for c in pool if c["reynolds"] > b["re"]["max"]],
        "low_re": [c for c in pool if c["reynolds"] < b["re"]["min"]],
        "thick": [c for c in pool if thickness(c) > b["thickness"]["max"]],
        "high_camber4": [
            c for c in pool if (v := camber4(c)) is not None and v > b["camber4"]["max"]
        ],
    }
    tail_ids = {k: {c["sample_id"] for c in cases} for k, cases in tails.items()}
    beyond_ids = {k: {c["sample_id"] for c in cases} for k, cases in beyond.items()}
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    def take(
        group: str, candidates: list[SplitCase], n: int, match: str | None = None
    ) -> None:
        added = 0
        for case in candidates:
            if case["naca_code"] in seen:
                continue
            seen.add(case["naca_code"])
            sid = case["sample_id"]
            selected.append(
                {
                    **case,
                    "group": group,
                    "control_for": match,
                    "thickness_pct": thickness(case),
                    "four_digit_nominal_camber_pct": camber4(case),
                    "tail_membership": [k for k, ids in tail_ids.items() if sid in ids],
                    "strictly_beyond_training": [
                        k for k, ids in beyond_ids.items() if sid in ids
                    ],
                }
            )
            added += 1
            if added == n:
                break

    take(
        "high_aoa",
        sorted(tails["high_aoa"], key=lambda c: (-c["aoa_deg"], c["sample_id"])),
        10,
    )
    take(
        "high_re",
        sorted(tails["high_re"], key=lambda c: (-c["reynolds"], c["sample_id"])),
        5,
    )
    take(
        "low_re",
        sorted(tails["low_re"], key=lambda c: (c["reynolds"], c["sample_id"])),
        5,
    )
    take(
        "thick",
        sorted(tails["thick"], key=lambda c: (-thickness(c), c["sample_id"])),
        10,
    )
    central = [
        c
        for c in pool
        if not any(c["sample_id"] in ids for ids in tail_ids.values())
        and b["aoa"]["p05"] <= c["aoa_deg"] <= b["aoa"]["p95"]
    ]
    for target in [c for c in selected if c["group"] == "high_aoa"][:6]:
        # Greedy metadata-only approximate controls, not an AoA intervention.
        take(
            "approximate_control",
            sorted(
                central,
                key=lambda c: (
                    c["naca_family"] != target["naca_family"],
                    abs(c["reynolds"] - target["reynolds"])
                    / max(1.0, b["re"]["p95"] - b["re"]["p05"])
                    + abs(thickness(c) - target["thickness_pct"])
                    / max(1.0, b["thickness"]["p95"] - b["thickness"]["p05"]),
                    c["sample_id"],
                ),
            ),
            1,
            target["sample_id"],
        )

    def counts(cases: list[SplitCase]) -> dict[str, int]:
        return {"cases": len(cases), "shapes": len({c["naca_code"] for c in cases})}

    return {
        "train_bounds": bounds,
        "eligible": counts(pool),
        "eligible_shape_multiplicity": dict(
            Counter(Counter(c["naca_code"] for c in pool).values())
        ),
        "train_re_over_speed_min_max": [
            fn(c["reynolds"] / c["u_inf"] for c in train) for fn in (min, max)
        ],
        "tails": {
            key: {"tail": counts(cases), "beyond": counts(beyond[key])}
            for key, cases in tails.items()
        },
        "four_digit_camber_at_p95": counts(
            [c for c in pool if camber4(c) == b["camber4"]["p95"]]
        ),
        "selected_counts": dict(Counter(c["group"] for c in selected)),
        "selected": selected,
    }


def prepare() -> dict[str, Any]:
    inputs = {
        name: ROOT / "configs" / filename
        for name, filename in (
            ("split", "stage3_split_manifest.json"),
            ("pilot", "stage1_pilot_manifest.json"),
            ("protocol", "stage3_eval_protocol.json"),
        )
    }
    split, pilot, protocol = (json.loads(path.read_bytes()) for path in inputs.values())
    for manifest in (split, pilot, protocol["provenance"]):
        if (manifest["dataset_repo"], manifest["dataset_revision"]) != (
            HF_DATASET_REPO,
            HF_DATASET_REVISION,
        ):
            raise ValueError("Dataset provenance mismatch")
    verify_split_integrity(split)
    metadata = DATA / "metadata.csv"
    digest, size = file_sha256_and_size(metadata)
    if any(
        (m["metadata_file"]["sha256"], m["metadata_file"]["bytes"]) != (digest, size)
        for m in (split, pilot)
    ):
        raise ValueError("Pinned metadata checksum or size mismatch")
    clean, screening = screen_metadata(metadata)
    forbidden = [
        *pilot["pilot_cases"],
        *(c for part in split["partitions"].values() for c in part),
    ]
    forbidden_ids = {c["sample_id"] for c in forbidden} | set(
        split["excluded_pilot_ids"]
    )
    forbidden_codes = {c["naca_code"] for c in forbidden} | set(
        split["excluded_pilot_naca_codes"]
    )
    forbidden_cases = {c["case_id"] for c in forbidden}
    # _eligible_groups implements the frozen Stage 3 node and metadata eligibility rules.
    pool = [
        c
        for code, group in _eligible_groups(clean).items()
        if code not in forbidden_codes
        for c in group
        if c["sample_id"] not in forbidden_ids and c["case_id"] not in forbidden_cases
    ]
    duplicates = {k: v for k, v in Counter(c["case_id"] for c in pool).items() if v > 1}
    if duplicates:
        raise ValueError(f"Ambiguous physical case IDs: {duplicates}")
    plan = choose(split["partitions"]["train"], pool)
    selected = plan["selected"]
    if not 0 < len(selected) <= MAX_CASES or any(
        len({c[key] for c in selected}) != len(selected)
        for key in ("sample_id", "case_id", "naca_code")
    ):
        raise ValueError("Case cap or identity uniqueness violation")
    profiles = {profile_key(code) for code in forbidden_codes}
    blocked_profiles = profiles.copy()
    profile_exclusions = []
    retained = []
    for c in selected:
        key = profile_key(c["naca_code"])
        if key in profiles:
            profile_exclusions.append(
                {
                    **c,
                    "profile": key,
                    "matching_split_or_pilot_codes": sorted(
                        code for code in forbidden_codes if profile_key(code) == key
                    ),
                    "reason": "frozen_profile_alias"
                    if key in blocked_profiles
                    else "cohort_profile_alias",
                }
            )
        else:
            retained.append(c)
            profiles.add(key)
    # Do not replace exclusions after preselection.
    plan["selected"] = selected = retained
    plan["selected_counts"] = dict(Counter(c["group"] for c in selected))
    plan["profile_exclusions_no_replacements"] = profile_exclusions
    for c in selected:
        c["expected_levels"] = {
            level: {
                key: clean[c["sample_id"]][level][key]
                for key in ("n_nodes", "cd_openfoam", "cl_openfoam", "rel_residual")
            }
            for level in LEVELS
        }
    return {
        **plan,
        "purpose": "Exploratory validation-only CFD; no model, training, frozen split changes, or test outcomes",
        "dataset_repo": HF_DATASET_REPO,
        "dataset_revision": HF_DATASET_REVISION,
        "metadata": {"sha256": digest, "bytes": size},
        "inputs_sha256": {
            name: file_sha256_and_size(path)[0] for name, path in inputs.items()
        },
        "base_git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "script_sha256": file_sha256_and_size(Path(__file__))[0],
        "screening": asdict(screening),
        "case_id_duplicates": duplicates,
        "excluded_identity_counts": {
            "sample_ids": len(forbidden_ids),
            "case_ids": len(forbidden_cases),
            "naca_codes": len(forbidden_codes),
        },
        "max_bytes": MAX_BYTES,
        "levels": list(LEVELS),
        "protocol_grid": protocol["common_domain"],
        "pairs": protocol["mesh_levels"]["cross_mesh_pairs"],
    }


class PublisherRedirect(HTTPRedirectHandler):
    def __init__(self, follow: bool) -> None:
        self.follow = follow

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        address = urlsplit(newurl)
        host = address.hostname or ""
        if (
            self.follow
            and address.scheme == "https"
            and (
                host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))
            )
        ):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def pinned_file(sid: str, level: str) -> tuple[str, int, str]:
    url = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/{HF_DATASET_REVISION}/{sid}/{level}.h5"
    opener = build_opener(PublisherRedirect(False))
    try:
        response = opener.open(Request(url, method="HEAD"), timeout=25)
    except HTTPError as exc:
        if exc.code not in (302, 303, 307, 308):
            raise
        response = exc
    with response:
        h = response.headers
        size = int(h.get("X-Linked-Size", "0"))
        digest = h.get("X-Linked-ETag", "").strip('"')
        if (
            h.get("X-Repo-Commit") != HF_DATASET_REVISION
            or size <= 0
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError(
                f"Pinned publisher size/SHA-256 unavailable for {sid}/{level}"
            )
    return url, size, digest


def acquire(spec: tuple[str, int, str], path: Path, receipt: dict[str, Any]) -> None:
    url, size, digest = spec
    receipt.update(
        {"sha256": digest, "bytes": size, "source": url, "received_bytes": 0}
    )
    if path.exists():
        if file_sha256_and_size(path) != (digest, size):
            raise ValueError(f"Existing file fails publisher checksum: {path}")
        receipt["status"] = "verified_existing"
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".h5.part")
    opener = build_opener(PublisherRedirect(True))
    got = hashlib.sha256()
    start = monotonic()
    try:
        with opener.open(url, timeout=25) as response, part.open("wb") as stream:
            if (
                response.status != 200
                or int(response.headers.get("Content-Length", str(size))) != size
            ):
                raise ValueError("Unexpected payload HTTP status or Content-Length")
            while receipt["received_bytes"] < size:
                if monotonic() - start > 120:
                    raise TimeoutError("Per-file transfer time limit reached")
                block = response.read1(
                    min(1024 * 1024, size - receipt["received_bytes"])
                )
                if not block:
                    break
                receipt["received_bytes"] += len(block)
                got.update(block)
                stream.write(block)
        if receipt["received_bytes"] != size or got.hexdigest() != digest:
            raise ValueError("Publisher SHA-256 or size mismatch")
        part.replace(path)
        receipt["status"] = "verified_download"
    finally:
        part.unlink(missing_ok=True)


def run(plan: dict[str, Any], prior_unrecorded_byte_bound: int = 0) -> int:
    grid_config = plan["protocol_grid"]["volume_grid"]
    grid, _ = make_common_volume_grid(
        tuple(grid_config["x_bounds"]),
        tuple(grid_config["y_bounds"]),
        grid_config["nx"],
        grid_config["ny"],
    )
    results: list[dict[str, Any]] = []
    spent = prior_unrecorded_byte_bound
    started = datetime.now(UTC).isoformat()
    status: dict[str, Any] = {
        "started_utc": started,
        "selection_sha256": file_sha256_and_size(OUTPUT / "selection.json")[0],
        "cases": results,
        "received_bytes": 0,
        "advertised_bytes_reserved": spent,
        "prior_unrecorded_byte_bound": prior_unrecorded_byte_bound,
        "interpretation": "Pairwise CFD/remapping difference proxies only; no solver or grid convergence criterion.",
    }
    for case in plan["selected"]:
        sid = case["sample_id"]
        row: dict[str, Any] = {
            "sample_id": sid,
            "group": case["group"],
            "status": "failed",
            "files": {},
            "metrics": {},
        }
        results.append(row)
        try:
            specs = {level: pinned_file(sid, level) for level in LEVELS}
            requested = sum(spec[1] for spec in specs.values())
            if spent + requested > MAX_BYTES:
                raise ValueError("Cumulative payload budget would be exceeded")
            spent += (
                requested  # Reserve even failed attempts; no replacements or retries.
            )
            samples = {}
            for level in LEVELS:
                path = OUTPUT / "hdf5" / sid / f"{level}.h5"
                receipt: dict[str, Any] = {"status": "failed"}
                row["files"][level] = receipt
                acquire(specs[level], path, receipt)
                sample = load_airfoil_hdf5(path)
                meta = sample.metadata_json
                sim = meta["simulation_params"]
                expected = case["expected_levels"][level]
                if not (
                    sample.fidelity_id == level
                    and len(sample.coords) == int(expected["n_nodes"])
                    and meta["status"] == "ok"
                    and float(sim["aoa"]) == case["aoa_deg"]
                    and float(sim["reynolds"]) == case["reynolds"]
                    and float(sim["Uinf"]) == case["u_inf"]
                    and hdf5_naca(sim["digits"]) == case["naca_code"]
                    and math.isclose(
                        sample.cd_openfoam, float(expected["cd_openfoam"]), rel_tol=1e-6
                    )
                    and math.isclose(
                        sample.cl_openfoam,
                        float(expected["cl_openfoam"]),
                        rel_tol=1e-6,
                        abs_tol=1e-10,
                    )
                ):
                    raise ValueError(
                        f"HDF5 identity, node count or metadata mismatch: {sid}/{level}"
                    )
                receipt["solver_metadata"] = {
                    key: meta.get(key)
                    for key in (
                        "solver_last_time",
                        "yplus_min",
                        "yplus_max",
                        "yplus_avg",
                    )
                }
                receipt["solver_metadata"]["n_iter_configured"] = sim.get("n_iter")
                receipt["openfoam_loads"] = {
                    "cd": sample.cd_openfoam,
                    "cl": sample.cl_openfoam,
                }
                samples[level] = sample
            targets = {
                level: sample_physical_targets(sample)
                for level, sample in samples.items()
            }
            for a, b in plan["pairs"]:
                out = compare_pair_on_common_domain(
                    samples[a],
                    targets[a],
                    samples[b],
                    targets[b],
                    grid,
                    n_surf_grid=plan["protocol_grid"]["surface_arc_grid"]["n_grid"],
                )
                out["abs_diff_openfoam_cd"] = abs(
                    samples[a].cd_openfoam - samples[b].cd_openfoam
                )
                out["abs_diff_openfoam_cl"] = abs(
                    samples[a].cl_openfoam - samples[b].cl_openfoam
                )
                json.dumps(out, allow_nan=False)
                row["metrics"][f"{a}_vs_{b}"] = out
            row["status"] = "complete"
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            # Keep preselected cases/failures; redact signed CDN URLs from HTTP errors.
            msg = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else str(exc)
            row["error"] = f"{type(exc).__name__}: {msg}"
        status["received_bytes"] += sum(
            f.get("received_bytes", 0) for f in row["files"].values()
        )
        status["advertised_bytes_reserved"] = spent
        write_json(OUTPUT / "metric_c_cases.json", status)
        print(
            f"{sid} [{case['group']}]: {row['status']} {row.get('error', '')}",
            flush=True,
        )
    status["ended_utc"] = datetime.now(UTC).isoformat()
    status["counts"] = dict(Counter(r["status"] for r in results))
    status["group_pair_medians_completed_only"] = {}
    for group in plan["selected_counts"]:
        completed = [
            r for r in results if r["group"] == group and r["status"] == "complete"
        ]
        status["group_pair_medians_completed_only"][group] = {
            pair: {
                "n": len(completed),
                **{
                    m: float(np.median([r["metrics"][pair][m] for r in completed]))
                    for m in PRIMARY
                },
            }
            for a, b in plan["pairs"]
            if completed
            for pair in [f"{a}_vs_{b}"]
        }
    write_json(OUTPUT / "metric_c_cases.json", status)
    return int(status["counts"].get("failed", 0) > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Download and compare the frozen selection on CPU",
    )
    parser.add_argument("--prior-unrecorded-byte-bound", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.prior_unrecorded_byte_bound <= MAX_BYTES:
        parser.error("prior byte bound must be within the transfer cap")
    selection = OUTPUT / "selection.json"
    plan = prepare()
    if not args.execute:
        if selection.exists() and json.loads(selection.read_bytes()) != json.loads(
            json.dumps(plan)
        ):
            raise ValueError("Refusing to overwrite a different frozen selection")
        write_json(selection, plan)
        print(plan["eligible"], plan["selected_counts"], selection)
        return 0
    frozen = json.loads(selection.read_bytes())
    if frozen != json.loads(json.dumps(plan)):
        raise ValueError("Frozen selection does not match current inputs and code")
    if (OUTPUT / "metric_c_cases.json").exists():
        raise ValueError(
            "Execution receipts already exist; refusing to overwrite the run"
        )
    return run(frozen, args.prior_unrecorded_byte_bound)


if __name__ == "__main__":
    raise SystemExit(main())
