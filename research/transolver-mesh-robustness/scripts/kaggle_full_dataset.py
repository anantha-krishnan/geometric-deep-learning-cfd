"""Kaggle driver for the frozen baseline/final-model descriptive sweep."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import torch

LEVELS = ("00", "07", "10")
PAIRS = (("00", "07"), ("07", "10"), ("00", "10"))
MODELS = ("baseline", "final")
EXAMPLES = ("01547", "01029")
ARCS = ("LE", "mid_upper", "mid_lower", "TE")
CHANNELS = ("u_x", "u_y", "p", "wss_x", "wss_y")
FIDELITY = 0.7
SHARD_SIZE = 20
N_CASES = 1627
FP32_REFERENCE_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "kaggle_pilot_fp32_reference.json"
)


def json_text(data: Any) -> str:
    return json.dumps(data, allow_nan=False, sort_keys=True)


def clean_metrics(row: dict) -> dict:
    return {
        k: None if isinstance(v, float) and not math.isfinite(v) else v
        for k, v in row.items()
    }


@contextmanager
def atomic_zip(path: Path, compression: int = ZIP_DEFLATED):
    part = path.with_suffix(".zip.part")
    try:
        with ZipFile(part, "w", compression, compresslevel=3) as archive:
            yield archive
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def write_array(archive: ZipFile, name: str, array: np.ndarray) -> None:
    with archive.open(name, "w") as stream:
        np.save(stream, array, allow_pickle=False)


def load_models(bundle_dir: Path, manifest: dict, device: torch.device) -> dict:
    from data.normalization import AirfoilNormalizer
    from models.transolver import AirfoilTransolver, TransolverConfig
    from stage5_evaluate_baseline import _load_s2_normalizer_verified

    loaded = {}
    for name in MODELS:
        folder = bundle_dir / name
        record_path = folder / "run_record.json"
        checkpoint_path = folder / "best_checkpoint.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        config = checkpoint["config"]
        if (
            record["status"] != "completed"
            or record["run_id"] != manifest["runs"][name]
            or record["config"] != config
            or record["model_config"] != checkpoint["model_config"]
            or record["best_step"] != checkpoint["step"]
            or (config["seed"], config["train_level"], config["fixed_fidelity"])
            != (43, "07", FIDELITY)
            or bool(config.get("use_dimensionless_physics")) != (name == "final")
        ):
            raise ValueError(f"Checkpoint/run mismatch: {name}")
        if name == "final":
            for rel, expected in record["manifest_meta"][
                "python_source_sha256"
            ].items():
                raw = (bundle_dir / "pinned" / rel).read_bytes()
                lf = raw.replace(b"\r\n", b"\n")
                if not any(
                    hashlib.sha256(data).hexdigest() == expected
                    for data in (raw, lf, lf.replace(b"\n", b"\r\n"))
                ):
                    raise ValueError(
                        f"Source does not match training provenance: {rel}"
                    )
            normalizer, _ = _load_s2_normalizer_verified(
                folder / "s2_normalizer.json", record, checkpoint
            )
        else:
            normalizer = AirfoilNormalizer.load_json(folder / "normalizer.json")
        model = AirfoilTransolver(TransolverConfig(**checkpoint["model_config"]))
        model.load_state_dict(checkpoint["model"], strict=True)
        loaded[name] = (
            model.requires_grad_(False).eval().to(device),
            normalizer,
            {
                "quadrature_sdf_beta": config.get("quadrature_sdf_beta", 0.0),
                "quadrature_sdf_delta": config.get("quadrature_sdf_delta", 1e-4),
            },
        )
    return loaded


def read_inventory(metadata: Path, bundle: Path) -> dict[str, dict]:
    from data.download import screen_metadata
    from screen_exploratory_cfd import profile_key

    _, audit = screen_metadata(metadata)
    flagged = set(audit.excluded_sample_ids)
    split = json.loads(
        (bundle / "pinned" / "configs" / "stage3_split_manifest.json").read_text(
            encoding="utf-8"
        )
    )["partitions"]
    partition = {c["sample_id"]: role for role, cases in split.items() for c in cases}
    train_shapes = {profile_key(c["naca_code"]) for c in split["train"]}
    exploratory = json.loads((bundle / "exploratory.json").read_text(encoding="utf-8"))
    cases: dict[str, dict] = {}
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sid, level = row["sample_id"], row["fidelity_id"]
            match = re.search(r"_naca([0-9]{4,5})_", row["case_id"])
            if match is None:
                raise ValueError(f"Cannot parse NACA profile for {sid}.")
            code = match.group(1)
            case = cases.setdefault(
                sid,
                {
                    "sample_id": sid,
                    "case_id": row["case_id"],
                    "naca_code": code,
                    "naca_family": f"{len(code)}-digit",
                    "thickness_pct_chord": int(code[-2:]),
                    "shape_key": profile_key(code),
                    "shape_seen_in_train": profile_key(code) in train_shapes,
                    "partition": partition.get(sid, "outside_split"),
                    "exploratory_group": exploratory.get(sid, ""),
                    "screened_clean": sid not in flagged,
                    "aoa_deg": float(row["aoa_deg"]),
                    "reynolds": float(row["reynolds"]),
                    "u_inf": float(row["u_inf"]),
                    "mesh_nodes": {},
                },
            )
            if level in LEVELS:
                if level in case["mesh_nodes"] or case["case_id"] != row["case_id"]:
                    raise ValueError(
                        f"Duplicate level or inconsistent identity: {sid}/{level}"
                    )
                for key in ("aoa_deg", "reynolds", "u_inf"):
                    if not math.isclose(case[key], float(row[key])):
                        raise ValueError(f"Metadata mismatch for {sid}/{level}: {key}")
                case["mesh_nodes"][level] = int(row["n_nodes"])
    if (
        len(cases) != N_CASES
        or len(flagged) != 7
        or any(set(c["mesh_nodes"]) != set(LEVELS) for c in cases.values())
    ):
        raise ValueError(
            f"Unexpected inventory: {len(cases)} cases, {len(flagged)} flagged."
        )
    return dict(sorted(cases.items()))


def evaluate_case(
    case: dict,
    out: Path,
    mesh_loader,
    models: dict,
    device: torch.device,
    use_bf16: bool,
    runtime: dict,
    signature: str,
) -> None:
    from eval.metrics import (
        compare_pair_on_common_domain,
        evaluate_native_accuracy,
        sample_physical_targets,
    )
    from eval.remapping import make_common_volume_grid
    from physics.dimensionless import validate_sample_reynolds
    from stage5_evaluate_baseline import predict_physical_fields
    from stage8b_dcd_xray import MODELS as AUDIT_MODELS
    from stage8b_dcd_xray import measure

    sid = case["sample_id"]
    samples, refs, fields = {}, {}, {model: {} for model in MODELS}
    receipt: dict[str, Any] = {
        "case": case,
        "signature": signature,
        "runtime": runtime,
        "meshes": {},
        "accuracy": [],
        "drift": [],
        "arcs": [],
        "array_members": [],
    }
    grid, _ = make_common_volume_grid()
    with atomic_zip(out) as archive:
        for level in LEVELS:
            sample, sha, nbytes = mesh_loader(sid, level)
            if (sample.sample_id, sample.fidelity_id) != (sid, level):
                raise ValueError(
                    f"HDF5 identity mismatch at {sid}/{level}: "
                    f"got {sample.sample_id}/{sample.fidelity_id}"
                )
            if len(sample.coords) != case["mesh_nodes"][level]:
                raise ValueError(
                    f"HDF5 node-count mismatch at {sid}/{level}: "
                    f"got {len(sample.coords)}, expected {case['mesh_nodes'][level]}"
                )
            validate_sample_reynolds(
                sample, expected_reynolds=case["reynolds"], expected_u_inf=case["u_inf"]
            )
            samples[level], refs[level] = sample, sample_physical_targets(sample)
            receipt["meshes"][level] = {
                "path": f"{sid}/{level}.h5",
                "sha256": sha,
                "bytes": nbytes,
                "n_nodes": len(sample.coords),
            }
            for name, (model, normalizer, quadrature) in models.items():
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                tick = time.perf_counter()
                values = predict_physical_fields(
                    model, sample, normalizer, FIDELITY, device, use_bf16, **quadrature
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                seconds = time.perf_counter() - tick
                peak = (
                    torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda"
                    else None
                )
                fields[name][level] = values
                metric = clean_metrics(evaluate_native_accuracy(sample, values))
                q = 0.5 * case["u_inf"] ** 2
                for domain, channels in (
                    ("volume", ("ux", "uy", "p")),
                    ("surface", ("p", "wss_x", "wss_y")),
                ):
                    for ch in channels:
                        denom = case["u_inf"] if ch in ("ux", "uy") else q
                        metric[f"nd_rmse_{domain}_{ch}"] = (
                            metric[f"{domain}_weighted_rmse_{ch}"] / denom
                        )
                receipt["accuracy"].append(
                    {
                        **metric,
                        "model": name,
                        "level": level,
                        "inference_seconds": seconds,
                        "peak_gpu_allocated_bytes": peak,
                    }
                )
                write_array(archive, f"{level}/{name}.npy", values.astype(np.float32))

            audit_models = dict(zip(MODELS, AUDIT_MODELS, strict=True))
            drag = measure(
                sample,
                {label: fields[name][level] for name, label in audit_models.items()},
            )
            for name, label in audit_models.items():
                row = drag["models"][label]
                common = {k: v for k, v in row.items() if k != "arcs"}
                for arc, detail in row["arcs"].items():
                    receipt["arcs"].append(
                        {
                            **common,
                            **detail,
                            "model": name,
                            "level": level,
                            "arc": arc,
                            "Cd_p_gt_total": drag["Cd_p_gt"],
                            "Cd_f_gt_total": drag["Cd_f_gt"],
                        }
                    )
            if sid in EXAMPLES:
                for name, values in {
                    "coords": sample.coords,
                    "triangles": sample.connectivity,
                    "wall_index": sample.aero_to_internal,
                    "wall_edges": sample.aero_line_connectivity,
                    "wall_length": sample.aero_line_length,
                    "wall_normals": sample.aero_line_normals,
                    "sdf": sample.sdf,
                    "cfd": refs[level],
                }.items():
                    write_array(archive, f"{level}/{name}.npy", values)
        for name, values in [*fields.items(), ("cfd", refs)]:
            for a, b in PAIRS:
                row = compare_pair_on_common_domain(
                    samples[a], values[a], samples[b], values[b], grid
                )
                receipt["drift"].append(
                    {
                        **clean_metrics(row),
                        "model": name,
                        "pair": f"{a}_vs_{b}",
                        "signed_diff_cd_b_minus_a": row["cd_b"] - row["cd_a"],
                        "signed_diff_cl_b_minus_a": row["cl_b"] - row["cl_a"],
                    }
                )
        receipt["array_members"] = archive.namelist()
        archive.writestr("receipt.json", json_text(receipt))


def checked_receipt(archive: ZipFile, sid: str, signature: str | None) -> dict:
    receipt = json.loads(archive.read("receipt.json"))
    if (
        receipt["case"]["sample_id"] != sid
        or (signature is not None and receipt["signature"] != signature)
        or len(receipt["array_members"]) != len(set(receipt["array_members"]))
        or set(archive.namelist()) != {*receipt["array_members"], "receipt.json"}
        or not {f"{level}/{name}.npy" for level in LEVELS for name in MODELS}
        <= set(receipt["array_members"])
        or {(r["model"], r["level"]) for r in receipt["accuracy"]}
        != {(name, level) for name in MODELS for level in LEVELS}
        or {(r["model"], r["pair"]) for r in receipt["drift"]}
        != {(name, f"{a}_vs_{b}") for name in (*MODELS, "cfd") for a, b in PAIRS}
    ):
        raise ValueError(f"Invalid or incompatible case receipt: {sid}")
    return receipt


def publish_shard(output: Path, staged: list[Path], signature: str) -> Path:
    ids = [p.stem for p in staged]
    name = hashlib.sha256(json_text([signature, ids]).encode()).hexdigest()[:16]
    path = output / f"native_{ids[0]}_{ids[-1]}_{name}.zip"
    with atomic_zip(path, ZIP_STORED) as archive:
        entries = {}
        for p in staged:
            with ZipFile(p) as case_zip:
                receipt = checked_receipt(case_zip, p.stem, signature)
                broken = case_zip.testzip()
                if broken is not None:
                    raise ValueError(f"Corrupt staged member {p.name}:{broken}")
            member = f"cases/{p.name}"
            archive.write(p, member)
            info = archive.getinfo(member)
            entries[p.stem] = {
                "member": member,
                "bytes": info.file_size,
                "crc32": info.CRC,
                "receipt": receipt,
            }
        archive.writestr(
            "index.json", json_text({"signature": signature, "cases": entries})
        )
    for p in staged:
        p.unlink()
    return path


def scan_shards(
    roots: list[Path], signature: str | None
) -> dict[str, tuple[Path, dict]]:
    found: dict[str, tuple[Path, dict]] = {}
    signatures = set()
    for path in sorted({p for root in roots for p in root.rglob("native_*.zip")}):
        with ZipFile(path) as archive:
            index = json.loads(archive.read("index.json"))
            sig = index["signature"]
            signatures.add(sig)
            if signature is not None and sig != signature:
                raise ValueError(f"Incompatible native shard: {path}")
            if set(archive.namelist()) != {
                "index.json",
                *(r["member"] for r in index["cases"].values()),
            }:
                raise ValueError(f"Native shard members do not match its index: {path}")
            for sid, entry in index["cases"].items():
                info = archive.getinfo(entry["member"])
                prior = found.get(sid)
                if (
                    entry["member"] != f"cases/{sid}.zip"
                    or (info.file_size, info.CRC) != (entry["bytes"], entry["crc32"])
                    or entry["receipt"]["signature"] != sig
                    or entry["receipt"]["case"]["sample_id"] != sid
                    or (
                        prior
                        and (prior[1]["bytes"], prior[1]["crc32"])
                        != (entry["bytes"], entry["crc32"])
                    )
                ):
                    raise ValueError(
                        f"Invalid or conflicting native shard entry: {path}:{sid}"
                    )
                found[sid] = prior or (path, entry)
    if len(signatures) > 1:
        raise ValueError(
            "Attached shards describe different runs or precision settings."
        )
    return found


def to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    stream = io.StringIO(newline="")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(stream, fieldnames=keys)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def save_plot(archive: ZipFile, name: str, fig: Any) -> None:
    with io.BytesIO() as image:
        fig.savefig(image, format="png", dpi=180, bbox_inches="tight")
        archive.writestr(f"figures/{name}.png", image.getvalue())


def example_plots(
    archive: ZipFile, sid: str, source: bytes, arcs: list[dict], speed: float
) -> None:
    import matplotlib.pyplot as plt
    from eval.remapping import interpolate_volume_to_grid

    with ZipFile(io.BytesIO(source)) as sample:

        def array(name: str):
            with sample.open(f"07/{name}.npy") as member:
                return np.load(member, allow_pickle=False)

        x, y = np.linspace(-0.25, 2.0, 350), np.linspace(-0.65, 0.65, 210)
        grid = np.column_stack([v.ravel() for v in np.meshgrid(x, y)])
        xy, tris, wall = array("coords"), array("triangles"), array("wall_index")
        images = {}
        for name in ("cfd", *MODELS):
            values, valid = interpolate_volume_to_grid(
                xy, tris, array(name)[:, :3], grid
            )
            images[name] = np.where(valid, values[:, 2] / (0.5 * speed**2), np.nan)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.7), layout="constrained")
    errors = {m: abs(images[m] - images["cfd"]) for m in MODELS}
    limit = max(np.nanpercentile(v, 98) for v in errors.values()) or 1e-9
    for ax, (label, data) in zip(axs, [("CFD $C_p$", images["cfd"]), *errors.items()]):
        is_cfd = label.startswith("CFD")
        im = ax.pcolormesh(
            x,
            y,
            data.reshape(len(y), len(x)),
            cmap="RdBu_r" if is_cfd else "magma",
            vmin=None if is_cfd else 0,
            vmax=None if is_cfd else limit,
        )
        ax.scatter(*xy[wall, :2].T, c="k", s=0.15)
        ax.set(
            xlabel="x/c",
            title=label if is_cfd else f"{label}: absolute $C_p$ error",
            aspect="equal",
        )
        fig.colorbar(im, ax=ax, shrink=0.65)
    fig.suptitle(
        f"{sid} | mesh 07 | error colours clipped at a shared 98th-percentile scale"
    )
    save_plot(archive, f"{sid}_pressure", fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 2.8), layout="constrained")
    for i, name in enumerate(MODELS):
        rows = {r["arc"]: r for r in arcs if r["level"] == "07" and r["model"] == name}
        ax.bar(
            np.arange(len(ARCS)) + 0.34 * i,
            [1e3 * rows[arc]["err_Cd_p"] for arc in ARCS],
            width=0.34,
            label=name,
        )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(
        xticks=np.arange(len(ARCS)) + 0.17,
        xticklabels=ARCS,
        ylabel="Signed pressure-drag error (× 1,000)",
        title=f"{sid} | mesh 07",
    )
    ax.legend()
    save_plot(archive, f"{sid}_drag_arcs", fig)
    plt.close(fig)


def export_results(
    output: Path,
    found: dict[str, tuple[Path, dict]],
    inventory: dict[str, dict],
    manifest: dict,
    failures: list[dict],
) -> Path:
    import matplotlib.pyplot as plt

    accuracy, drift, arcs, paired, meshes, native_index = [], [], [], [], [], []
    if set(found) - set(inventory):
        raise ValueError("A native shard contains cases outside the pinned inventory.")
    for sid, (path, entry) in sorted(found.items()):
        receipt = entry["receipt"]
        if receipt["case"] != inventory[sid]:
            raise ValueError(
                f"Shard cohort/mesh metadata does not match inventory: {sid}"
            )
        case = {k: v for k, v in receipt["case"].items() if k != "mesh_nodes"}
        accuracy.extend(
            {**case, **receipt["runtime"], **r} for r in receipt["accuracy"]
        )
        drift.extend({**case, **r} for r in receipt["drift"])
        arcs.extend({**case, **r} for r in receipt["arcs"])
        meshes.extend(
            {"sample_id": sid, "level": lv, **r} for lv, r in receipt["meshes"].items()
        )
        native_index.append(
            {
                "sample_id": sid,
                "shard": path.name,
                "member": entry["member"],
                "bytes": entry["bytes"],
                "crc32": f"{entry['crc32']:08x}",
            }
        )
        native = {(r["model"], r["level"]): r for r in receipt["accuracy"]}
        for key in (
            "volume_weighted_rel_l2",
            "surface_weighted_rel_l2",
            "abs_err_cd_vs_of",
            "abs_err_cl_vs_of",
        ):
            for level in LEVELS:
                base, final = (native[m, level][key] for m in MODELS)
                delta_baseline, delta_final = (
                    native[m, level][key] - native[m, "07"][key] for m in MODELS
                )
                paired.append(
                    {
                        **case,
                        "level": level,
                        "metric": key,
                        "baseline": base,
                        "final": final,
                        "final_minus_baseline": final - base,
                        "baseline_change_from_07": delta_baseline,
                        "final_change_from_07": delta_final,
                        "paired_change": delta_final - delta_baseline,
                    }
                )
    complete = set(found) == set(inventory)
    path = output / ("paper_results.zip" if complete else "paper_results_partial.zip")
    summary = {
        "complete": complete,
        "n_cases": len(found),
        "expected_cases": len(inventory),
        "model_predictions": len(accuracy),
        "missing_ids": sorted(set(inventory) - set(found)),
        "screened_clean_cases_completed": sum(
            inventory[s]["screened_clean"] for s in found
        ),
        "scope": "Descriptive only, includes train, validation, historically reserved test and exploratory cases.",
        "levels": LEVELS,
        "conditioning_fidelity_raw": FIDELITY,
        "channels": CHANNELS,
        "prediction_dtype": "float32; physical lab-frame; same row order as pinned HDF5",
        "signatures": sorted({e["receipt"]["signature"] for _, e in found.values()}),
        "bundle": manifest,
    }
    with atomic_zip(path) as archive:
        archive.writestr("summary.json", json_text(summary))
        if manifest["precision"] == "fp32":
            archive.write(FP32_REFERENCE_PATH, "pilot_reference_fp32.json")
        archive.writestr(
            "README.txt",
            "Descriptive frozen-model sweep, not an independent test. "
            "Filter screened_clean and shape_seen_in_train, and retain partition labels.\n"
            "metric_a = native accuracy; metric_bc = model drift and CFD floor (model=cfd).\n"
            "paired = final minus baseline, plus change from mesh 07 (negative favours final).\n"
            "For any case use native_index.csv to find the nested case ZIP containing "
            "LEVEL/{baseline,final}.npy; use mesh_receipts.csv to download and verify "
            "the exact reference HDF5. Arrays are native-node lab-frame outputs in "
            "[u_x,u_y,p,wss_x,wss_y] order (kinematic pressure/shear).\n"
            "The two example case ZIPs also include their CFD and mesh arrays.\n"
            "Example plots are descriptive previews; compare both models on identical meshes.\n"
            "FP32 inference is a separate precision protocol from the paper's BF16; "
            "do not merge results without reporting the precision change.\n",
        )
        for name, rows in {
            "metric_a": accuracy,
            "metric_bc": drift,
            "drag_arcs": arcs,
            "paired": paired,
            "mesh_receipts": meshes,
            "native_index": native_index,
            "session_failures": failures,
            "case_inventory": [
                {
                    **{k: v for k, v in row.items() if k != "mesh_nodes"},
                    **{f"n_nodes_{lv}": n for lv, n in row["mesh_nodes"].items()},
                }
                for row in inventory.values()
            ],
        }.items():
            archive.writestr(f"{name}.csv", to_csv(rows))
        for sid in EXAMPLES:
            if sid not in found:
                continue
            shard, entry = found[sid]
            with ZipFile(shard) as source:
                raw = source.read(entry["member"])
            with ZipFile(io.BytesIO(raw)) as sample:
                checked_receipt(sample, sid, entry["receipt"]["signature"])
            archive.writestr(f"examples/{sid}.zip", raw, compress_type=ZIP_STORED)
            example_plots(
                archive, sid, raw, entry["receipt"]["arcs"], inventory[sid]["u_inf"]
            )

        screened = [r for r in paired if r["screened_clean"]]
        bins: dict[tuple, list[float]] = defaultdict(list)
        for r in screened:
            for model in MODELS:
                bins[r["metric"], r["level"], model].append(r[model])
        if bins:
            fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), layout="constrained")
            for ax, metric, label in zip(
                axs,
                dict.fromkeys(r["metric"] for r in screened),
                (
                    "Volume relative L2",
                    "Surface relative L2",
                    "Absolute Cd error",
                    "Absolute Cl error",
                ),
            ):
                for model in MODELS:
                    values = [bins[metric, lv, model] for lv in LEVELS]
                    ax.plot(LEVELS, [np.median(v) for v in values], "o-", label=model)
                    ax.plot(
                        LEVELS,
                        [np.percentile(v, 90) for v in values],
                        ":",
                        color=ax.lines[-1].get_color(),
                    )
                ax.set(title=label, xlabel="Mesh level")
            axs[0].legend()
            fig.suptitle(
                f"{summary['screened_clean_cases_completed']} screened-clean cases "
                f"({'complete' if complete else 'partial'}); median (solid), p90 (dotted)"
            )
            save_plot(archive, "mesh_sweep", fig)
            plt.close(fig)
    if complete:
        (output / "paper_results_partial.zip").unlink(missing_ok=True)
    return path


def check_pilot(found: dict[str, tuple[Path, dict]], bundle: Path) -> None:
    receipt = found["01547"][1]["receipt"]
    precision = receipt["runtime"]["precision"]
    if precision == "bf16":
        expected = json.loads(
            (bundle / "pilot_reference.json").read_text(encoding="utf-8")
        )
        reference_label = "BF16 paper"
    elif precision == "fp32":
        from data.download import HF_DATASET_REVISION

        reference = json.loads(FP32_REFERENCE_PATH.read_text(encoding="utf-8"))
        manifest = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
        if (
            reference["precision"] != precision
            or reference["conditioning"] != FIDELITY
            or reference["sample_id"] != receipt["case"]["sample_id"]
            or reference["dataset_revision"] != HF_DATASET_REVISION
            or reference["source_commit"] != manifest["source_commit"]
            or any(
                reference["checkpoint_sha256"][model]
                != manifest["sha256"][f"{model}/best_checkpoint.pt"]
                for model in MODELS
            )
            or any(
                reference["meshes"][level][key] != receipt["meshes"][level][key]
                for level in LEVELS
                for key in ("sha256", "bytes", "n_nodes")
            )
        ):
            raise ValueError("FP32 pilot reference provenance does not match the run.")
        expected = reference["models"]
        reference_label = "FP32 reference"
    else:
        raise ValueError(f"Unknown pilot precision: {precision!r}")
    rows = receipt["accuracy"]
    if len(rows) != len(MODELS) * len(LEVELS) or {
        (row["model"], row["level"]) for row in rows
    } != {(model, level) for model in MODELS for level in LEVELS}:
        raise ValueError("Pilot does not contain every model and mesh level.")
    for r in rows:
        ref = expected[r["model"]][r["level"]]
        for key, atol, rtol in (
            ("volume_weighted_rel_l2", 0.002, 0.05),
            ("surface_weighted_rel_l2", 0.002, 0.05),
            ("cd_pred", 0.002, 0.0),
            ("cl_pred", 0.015, 0.0),
        ):
            if not math.isclose(r[key], ref[key], abs_tol=atol, rel_tol=rtol):
                raise ValueError(
                    f"Pilot parity: {r['model']}/{r['level']} {key}: "
                    f"{r[key]:.6g} vs {reference_label} {ref[key]:.6g} "
                    f"(atol={atol}, rtol={rtol})"
                )


def run(
    bundle: Path,
    manifest: dict,
    output: Path,
    resume_roots: list[Path],
    *,
    mode: str,
    precision: str,
    max_new_cases: int | None,
    max_hours: float | None,
) -> Path:
    from data.download import (
        HF_DATASET_REPO,
        HF_DATASET_REVISION,
        download_file,
        file_sha256_and_size,
    )
    from data.hdf5_io import load_airfoil_hdf5

    if mode not in {"pilot", "full", "export-only"} or precision not in {
        "bf16",
        "fp32",
    }:
        raise ValueError("Choose pilot/full/export-only and bf16/fp32.")
    if (max_new_cases is not None and max_new_cases < 1) or (
        max_hours is not None and max_hours <= 0
    ):
        raise ValueError("Run caps must be positive or None.")
    if not all(root.is_dir() for root in resume_roots):
        raise FileNotFoundError(f"Invalid resume directories: {resume_roots}")
    output.mkdir(parents=True, exist_ok=True)
    metadata = bundle / "metadata.csv"
    inventory = read_inventory(metadata, bundle)
    protocol = {
        "bundle": manifest,
        "dataset_repo": HF_DATASET_REPO,
        "dataset_revision": HF_DATASET_REVISION,
        "levels": LEVELS,
        "pairs": PAIRS,
        "precision": precision,
        "conditioning": FIDELITY,
    }
    signature = hashlib.sha256(json_text(protocol).encode()).hexdigest()
    roots = [output, *resume_roots]
    found = scan_shards(roots, signature)
    failures: list[dict] = []
    if mode == "export-only":
        return export_results(output, found, inventory, protocol, failures)

    requested = (
        list(EXAMPLES)
        if mode == "pilot"
        else list(dict.fromkeys([*EXAMPLES, *inventory]))
    )
    if mode == "full":
        if not all(s in found for s in EXAMPLES):
            raise RuntimeError(
                "Run pilot first and keep or attach both pilot cases' native shard."
            )
        check_pilot(found, bundle)
    if any(s not in found for s in requested):
        if not torch.cuda.is_available():
            raise RuntimeError("Enable a Kaggle GPU or select export-only.")
        if precision == "bf16" and not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError(
                "Select native BF16 hardware (e.g. L4/A100 if offered), or explicitly use fp32 for a separate sweep."
            )
        device = torch.device("cuda", torch.cuda.current_device())
        torch.set_float32_matmul_precision("highest")
        runtime = {
            "precision": precision,
            "gpu": torch.cuda.get_device_name(device),
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "python_version": sys.version.split()[0],
        }
        models = load_models(bundle, manifest, device)
        stage = output / "staging"
        stage.mkdir(exist_ok=True)
        staged: list[Path] = []
        started, attempted = time.monotonic(), 0
        failure_log = output / "session_failures.jsonl"
        with TemporaryDirectory(prefix="airfoil_mesh_") as meshes:

            def mesh_loader(sid: str, level: str):
                path = Path(meshes) / sid / f"{level}.h5"
                try:
                    sha, size = download_file(f"{sid}/{level}.h5", path)
                    if file_sha256_and_size(path) != (sha, size):
                        raise OSError(f"Downloaded file changed: {path}")
                    return load_airfoil_hdf5(path), sha, size
                finally:
                    path.unlink(missing_ok=True)

            try:
                for sid in requested:
                    if sid in found:
                        continue
                    if (max_new_cases is not None and attempted >= max_new_cases) or (
                        max_hours is not None
                        and time.monotonic() - started >= 3600 * max_hours
                    ):
                        break
                    path = stage / f"{sid}.zip"
                    attempted += 1
                    try:
                        if not path.exists():
                            evaluate_case(
                                inventory[sid],
                                path,
                                mesh_loader,
                                models,
                                device,
                                precision == "bf16",
                                runtime,
                                signature,
                            )
                        staged.append(path)
                    except (ArithmeticError, OSError, RuntimeError, ValueError) as exc:
                        item = {
                            "sample_id": sid,
                            "error": type(exc).__name__,
                            "message": str(exc),
                        }
                        failures.append(item)
                        with failure_log.open("a", encoding="utf-8") as stream:
                            stream.write(json_text(item) + "\n")
                        print(f"FAILED {sid}: {type(exc).__name__}: {exc}", flush=True)
                        if mode == "pilot" or isinstance(
                            exc, torch.cuda.OutOfMemoryError
                        ):
                            raise
                    if len(staged) >= SHARD_SIZE or sid == EXAMPLES[-1]:
                        if staged:
                            print(
                                f"Published {publish_shard(output, staged, signature).name}",
                                flush=True,
                            )
                            staged.clear()
                        if sid == EXAMPLES[-1]:
                            check_pilot(scan_shards(roots, signature), bundle)
            finally:
                if staged:
                    path = publish_shard(output, staged, signature)
                    print(f"Published {path.name}", flush=True)
    found = scan_shards(roots, signature)
    if mode == "pilot":
        if not all(s in found for s in EXAMPLES):
            raise RuntimeError(
                "Pilot incomplete. Set caps to at least two cases and rerun."
            )
        check_pilot(found, bundle)
        print(
            "Pilot matched the precision-specific 01547 reference within tolerance.",
            flush=True,
        )
    result = export_results(output, found, inventory, protocol, failures)
    print(
        f"{len(found)}/{len(inventory)} complete; {len(failures)} failed this session: {result}",
        flush=True,
    )
    return result
