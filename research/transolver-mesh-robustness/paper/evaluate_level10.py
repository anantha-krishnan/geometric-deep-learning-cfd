"""Evaluate the six frozen seed-43 checkpoints on level 10 for the validation split.

Zero-training extension of the frozen 00/07/09 protocol. Levels 00, 07 and 09 are
recomputed only to prove that this script reproduces the saved Stage 5 results.
Only the 16 validation cases are downloaded or opened.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlopen

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from data.download import (
    HF_DATASET_REPO,
    HF_DATASET_REVISION,
    download_file,
    file_sha256_and_size,
)
from data.hdf5_io import AirfoilSample, load_airfoil_hdf5
from data.normalization import AirfoilNormalizer
from eval.metrics import (
    aggregate_case_metrics,
    compare_pair_on_common_domain,
    evaluate_native_accuracy,
    sample_physical_targets,
)
from eval.remapping import make_common_volume_grid
from models.transolver import AirfoilTransolver, TransolverConfig
from physics.dimensionless import validate_sample_reynolds
from physics.se2_features import SE2FeatureNormalizer
from stage5_evaluate_baseline import (
    _load_s2_normalizer_verified,
    predict_physical_fields,
)

ART = ROOT / "artifacts"
DATA = ROOT / "datasets" / "multi-fidelity-airfoil"
OUT = ART / "level10_val"
HERO = "01547"
HERO_RUN = ART / "video_presentation" / "level10_exploration"
ALIASES = {"00246", "00076", "01278"}
SAVED_LEVELS = ("00", "07", "09")
LEVELS = (*SAVED_LEVELS, "10")
PAIRS = (("07", "10"), ("00", "10"))
RUNS = {
    "baseline": (
        "stage4_baseline/baseline_lvl07_seed43",
        "stage5_eval/baseline_lvl07_seed43/val",
    ),
    "h1": (
        "stage7_h1/h1_quadrature_lvl07_seed43",
        "stage7_h1/h1_quadrature_lvl07_seed43/eval_val",
    ),
    "h2": (
        "stage7_h2/h2_coordscale250_lvl07_seed43",
        "stage7_h2/h2_coordscale250_lvl07_seed43/eval_val",
    ),
    "h3": (
        "stage7_h3/h3_sdf_quadrature_lvl07_seed43",
        "stage7_h3/h3_sdf_quadrature_lvl07_seed43/eval_val",
    ),
    "s1": (
        "stage8_s1/s1_se2_h3_lvl07_seed43",
        "stage8_s1/s1_se2_h3_lvl07_seed43/eval_val",
    ),
    "s2": (
        "stage8b_s2/s2_dimless_s1_h3_lvl07_seed43",
        "stage8b_s2/s2_dimless_s1_h3_lvl07_seed43/eval_val",
    ),
}
PARITY_KEYS = (
    "volume_weighted_rel_l2",
    "surface_weighted_rel_l2",
    "cd_pred",
    "cl_pred",
)
PARITY_RTOL = 1e-6


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def published_receipt(sample_id: str) -> tuple[str, int]:
    """Return the LFS SHA-256 and size published for a case's level-10 file."""
    url = (
        f"https://huggingface.co/api/datasets/{HF_DATASET_REPO}/tree/"
        f"{HF_DATASET_REVISION}/{sample_id}?recursive=false&expand=true"
    )
    with urlopen(url, timeout=60) as response:
        entries = json.load(response)
    entry = next(e for e in entries if e["path"] == f"{sample_id}/10.h5")
    return entry["lfs"]["oid"], int(entry["lfs"]["size"])


def fetch_level10(sample_id: str) -> tuple[Path, dict[str, Any]]:
    hero_path = HERO_RUN / "input" / HERO / "10.h5"
    path = hero_path if sample_id == HERO else DATA / sample_id / "10.h5"
    expected = published_receipt(sample_id)
    if path.is_file():
        actual = file_sha256_and_size(path)
    else:
        actual = download_file(f"{sample_id}/10.h5", path)
    if actual != expected:
        raise ValueError(f"Checksum/size mismatch for {path}: {actual} != {expected}")
    return path, {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": actual[0],
        "bytes": actual[1],
    }


def load_samples(
    cases: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]
) -> tuple[dict[tuple[str, str], AirfoilSample], dict[str, Any]]:
    index = {e["relative_path"]: e for e in manifest["files"]}
    samples, receipts = {}, {}
    for number, case in enumerate(cases, 1):
        sid = str(case["sample_id"])
        for level in SAVED_LEVELS:
            relative = f"datasets/multi-fidelity-airfoil/{sid}/{level}.h5"
            entry = index[relative]
            if file_sha256_and_size(ROOT / relative) != (
                entry["sha256"],
                entry["bytes"],
            ):
                raise ValueError(f"Checksum/size mismatch for {relative}")
            samples[sid, level] = load_airfoil_hdf5(ROOT / relative)
        path, receipts[sid] = fetch_level10(sid)
        samples[sid, "10"] = load_airfoil_hdf5(path)
        for level in LEVELS:
            sample = samples[sid, level]
            if (sample.sample_id, sample.fidelity_id) != (sid, level):
                raise ValueError(f"Unexpected mesh identity for {sid}/{level}")
            validate_sample_reynolds(
                sample,
                expected_reynolds=float(case["reynolds"]),
                expected_u_inf=float(case["u_inf"]),
            )
        receipts[sid]["n_nodes"] = len(samples[sid, "10"].coords)
        print(
            f"Mesh {number}/{len(cases)}: {sid} "
            f"({receipts[sid]['n_nodes']:,} nodes at level 10)",
            flush=True,
        )
    return samples, receipts


def load_model(name: str, device: torch.device):
    folder = ART / RUNS[name][0]
    record = read_json(folder / "run_record.json")
    checkpoint = torch.load(
        folder / "best_checkpoint.pt", map_location="cpu", weights_only=True
    )
    config = checkpoint["config"]
    if (
        record["status"] != "completed"
        or record["best_step"] != checkpoint["step"]
        or record["config"] != config
        or record["model_config"] != checkpoint["model_config"]
        or (config["seed"], config["train_level"], config["fixed_fidelity"])
        != (43, "07", 0.7)
    ):
        raise ValueError(f"Checkpoint/run mismatch: {name}")
    if name == "s2":
        sources = record["manifest_meta"]["python_source_sha256"]
        changed = [
            p for p, sha in sources.items() if file_sha256_and_size(ROOT / p)[0] != sha
        ]
        if changed:
            raise ValueError(f"Recorded S2 sources changed: {changed}")
        normalizer, _ = _load_s2_normalizer_verified(
            folder / "s2_normalizer.json", record, checkpoint
        )
    elif name == "s1":
        normalizer = SE2FeatureNormalizer.load_json(folder / "se2_normalizer.json")
    else:
        normalizer = AirfoilNormalizer.load_json(folder / "normalizer.json")
    model = AirfoilTransolver(TransolverConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.requires_grad_(False).eval().to(device)
    quadrature = {
        "quadrature_sdf_beta": config.get("quadrature_sdf_beta", 0.0),
        "quadrature_sdf_delta": config.get("quadrature_sdf_delta", 1e-4),
    }
    return model, normalizer, quadrature


def parity_error(name: str, rows: Sequence[Mapping[str, Any]]) -> float:
    """Largest relative difference from the saved 00/07/09 and hero level-10 results."""
    path = ART / RUNS[name][1] / "per_case_metric_a.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        saved: dict[tuple[str, str], Mapping[str, Any]] = {
            (r["sample_id"].zfill(5), r["fidelity_id"].zfill(2)): r
            for r in csv.DictReader(handle)
        }
    hero = read_json(HERO_RUN / "run.json")["models"][name]["native_accuracy"]
    saved[HERO, "10"] = hero
    checked, worst = 0, 0.0
    for row in rows:
        reference = saved.get((row["sample_id"], row["level"]))
        if reference is None:
            continue
        checked += 1
        for key in PARITY_KEYS:
            old = float(reference[key])
            worst = max(worst, abs(float(row[key]) - old) / max(abs(old), 1e-12))
    if checked != len(saved) or worst > PARITY_RTOL:
        raise ValueError(f"{name}: saved results not reproduced ({checked}, {worst})")
    return worst


def summarize(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for value in sorted({str(r[field]) for r in rows}):
        own = [r for r in rows if r[field] == value]
        clean = [r for r in own if r["sample_id"] not in ALIASES]
        out[value] = {
            "val": aggregate_case_metrics(own),
            "clean": aggregate_case_metrics(clean),
        }
    return out


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("CUDA with native bf16 is required")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(0.60, device)
    manifest_path = ROOT / "configs" / "stage3_split_manifest.json"
    manifest = read_json(manifest_path)
    protocol = read_json(ROOT / "configs" / "stage3_eval_protocol.json")
    cases = manifest["partitions"]["val"]
    if (
        len({c["sample_id"] for c in cases}) != 16
        or protocol["conditioning"]["fixed_fidelity_raw"] != 0.7
    ):
        raise ValueError("Unexpected validation split or conditioning")
    started = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    samples, receipts = load_samples(cases, manifest)
    write_json(OUT / "level10_receipts.json", receipts)
    grid, _ = make_common_volume_grid()

    def compare(sid: str, fields: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
        return [
            {
                "sample_id": sid,
                "pair": f"{a}_vs_{b}",
                **compare_pair_on_common_domain(
                    samples[sid, a], fields[a], samples[sid, b], fields[b], grid
                ),
            }
            for a, b in PAIRS
        ]

    summary: dict[str, Any] = {
        "status": "running",
        "scope": "Validation split, seed 43, zero-training post-hoc level-10 extension",
        "dataset_revision": HF_DATASET_REVISION,
        "manifest_sha256": file_sha256_and_size(manifest_path)[0],
        "script_sha256": file_sha256_and_size(Path(__file__))[0],
        "sample_ids": [str(c["sample_id"]) for c in cases],
        "clean_excludes": sorted(ALIASES),
        "models": {},
    }
    cfd_rows = []
    for case in cases:
        sid = str(case["sample_id"])
        targets = {lv: sample_physical_targets(samples[sid, lv]) for lv in LEVELS}
        cfd_rows += compare(sid, targets)
    write_csv(OUT / "cfd_metric_c.csv", cfd_rows)
    summary["metric_c"] = summarize(cfd_rows, "pair")

    for number, name in enumerate(RUNS, 1):
        model, normalizer, quadrature = load_model(name, device)
        torch.cuda.reset_peak_memory_stats(device)
        accuracy, consistency, seconds = [], [], []
        for case in cases:
            sid = str(case["sample_id"])
            fields = {}
            for level in LEVELS:
                sample = samples[sid, level]
                tick = perf_counter()
                fields[level] = predict_physical_fields(
                    model, sample, normalizer, 0.7, device, True, **quadrature
                )
                if level == "10":
                    seconds.append(perf_counter() - tick)
                native = evaluate_native_accuracy(sample, fields[level])
                accuracy.append({"sample_id": sid, "level": level, **native})
            consistency += compare(sid, fields)
        worst = parity_error(name, accuracy)
        write_csv(OUT / f"{name}_metric_a.csv", accuracy)
        write_csv(OUT / f"{name}_metric_b.csv", consistency)
        summary["models"][name] = {
            "checkpoint_sha256": file_sha256_and_size(
                ART / RUNS[name][0] / "best_checkpoint.pt"
            )[0],
            "saved_result_parity_max_rel_diff": worst,
            "level10_seconds_max": max(seconds),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "metric_a": summarize(accuracy, "level"),
            "metric_b": summarize(consistency, "pair"),
        }
        write_json(OUT / "summary.json", summary)
        median = summary["models"][name]["metric_a"]["10"]["val"]
        print(
            f"Model {number}/{len(RUNS)} {name}: parity {worst:.1e}, level-10 medians "
            f"vol {median['volume_weighted_rel_l2']['median']:.4f}, "
            f"|dCd| {median['abs_err_cd_vs_of']['median']:.5f}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()
    summary["status"] = "completed"
    summary["wall_seconds"] = perf_counter() - started
    write_json(OUT / "summary.json", summary)
    print(f"Completed in {summary['wall_seconds']:.0f} s: {OUT}", flush=True)


if __name__ == "__main__":
    main()
