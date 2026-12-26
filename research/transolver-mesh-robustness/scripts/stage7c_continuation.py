"""Validate immutable validation-run prefixes before continuing inference."""

from argparse import ArgumentParser, Namespace
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from stage5_evaluate_baseline import _read_json_with_sha256


def add_resume_args(parser: ArgumentParser) -> None:
    parser.add_argument("--resume", type=Path, help="Read-only budget-stopped report")
    parser.add_argument("--resume-sha256", help="Expected SHA-256 of that report")


def check_prefix(
    rows: Sequence[Mapping[str, Any]], ids: Sequence[str], advertised: Sequence[str]
) -> None:
    actual = [row["sample_id"] for row in rows]
    if actual != list(ids[: len(rows)]) or actual != list(advertised):
        raise ValueError(
            "Case coverage is not an exact manifest prefix (gap, overlap, or order)"
        )


def load_prefix(
    args: Namespace,
    ids: list[str],
    *,
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
    runtime: Mapping[str, Any],
    budget: float,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if args.resume is None and args.resume_sha256 is None:
        return [], None
    if args.resume is None or args.resume_sha256 is None:
        raise ValueError("--resume and --resume-sha256 are required together")
    prior, sha = _read_json_with_sha256(args.resume)
    if sha != args.resume_sha256.lower():
        raise ValueError("Resume report hash mismatch")
    if prior["status"] != "budget_stopped" or prior["planned_sample_ids"] != ids:
        raise ValueError("Resume report is not a budget-stopped run on this manifest")
    rows = prior["per_case"]
    check_prefix(rows, ids, prior["sample_ids"])
    if len(rows) >= len(ids):
        raise ValueError("Resume report already covers all cases")
    for section, expected in (
        (prior, config),
        (prior["provenance"], provenance),
        (prior["runtime"], runtime),
    ):
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"Resume report setting/provenance mismatch: {key}")
    previous_budget = prior["runtime"].get("case_boundary_budget_seconds")
    if previous_budget is None:
        argv = prior["command_args"]
        previous_budget = float(argv[argv.index("--max-seconds") + 1])
    if previous_budget != budget:
        raise ValueError("Resume report budget differs")
    return list(rows), {
        "path": str(args.resume.resolve()),
        "sha256": sha,
        "inherited_sample_ids": prior["sample_ids"],
        "provenance": prior["provenance"],
        "runtime": prior["runtime"],
        "command_args": prior["command_args"],
        "continuation": prior.get("continuation"),
    }
