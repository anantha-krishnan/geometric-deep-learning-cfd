"""Arc-wise pressure-drag audit of the baseline and the proposed models.

Zero-training inference on the 16 validation airfoils at the training level 07.
Extends the saved Stage 8B audit (S1+H3 and S2 only) to the baseline and H3, and
first checks that the two already audited models are reproduced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / "src"), str(RESEARCH / "scripts")]

from data.download import file_sha256_and_size
from data.hdf5_io import load_airfoil_hdf5
from evaluate_level10 import ART, ROOT, load_model, read_json, write_json
from stage5_evaluate_baseline import predict_physical_fields
from stage8b_dcd_xray import measure

OUT = ART / "level10_val" / "drag_arc_audit_level07.json"
SAVED = ART / "stage8b_s2/s2_dimless_s1_h3_lvl07_seed43/xray_dcd/s2_dcd_xray.json"
NAMES = {"baseline": "baseline", "h3": "H3", "s1": "S1+H3", "s2": "S2"}
ARCS = ("LE", "mid_upper", "mid_lower", "TE")


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
        including_emulation=False
    ):
        raise RuntimeError("CUDA with native bf16 is required")
    device = torch.device("cuda", torch.cuda.current_device())
    manifest = read_json(ROOT / "configs" / "stage3_split_manifest.json")
    receipts = {e["relative_path"]: e for e in manifest["files"]}
    samples = {}
    for case in manifest["partitions"]["val"]:
        sid = str(case["sample_id"])
        relative = f"datasets/multi-fidelity-airfoil/{sid}/07.h5"
        entry = receipts[relative]
        if file_sha256_and_size(ROOT / relative) != (entry["sha256"], entry["bytes"]):
            raise ValueError(f"Checksum/size mismatch for {relative}")
        samples[sid] = load_airfoil_hdf5(ROOT / relative)
    if len(samples) != 16:
        raise ValueError("Expected 16 validation cases")

    fields: dict[str, dict[str, np.ndarray]] = {sid: {} for sid in samples}
    for key, label in NAMES.items():
        model, normalizer, quadrature = load_model(key, device)
        for sid, sample in samples.items():
            fields[sid][label] = predict_physical_fields(
                model, sample, normalizer, 0.7, device, True, **quadrature
            )
        del model
        torch.cuda.empty_cache()

    cases = {sid: measure(samples[sid], fields[sid])["models"] for sid in samples}
    saved = {row["sample_id"]: row for row in read_json(SAVED)["val_07_paired"]}
    for sid, models in cases.items():
        for label, suffix in (("S1+H3", "S1"), ("S2", "S2")):
            np.testing.assert_allclose(
                models[label]["err_Cd_p"], saved[sid][f"err_Cd_p_{suffix}"], atol=1e-12
            )

    summary = {}
    for label in NAMES.values():
        rows = [models[label] for models in cases.values()]
        summary[label] = {
            "median_abs_total_error": float(
                np.median([abs(r["err_vs_OF"]) for r in rows])
            ),
            "median_abs_pressure_error": float(
                np.median([abs(r["err_Cd_p"]) for r in rows])
            ),
            "median_sum_abs_arc_error": float(
                np.median(
                    [sum(abs(r["arcs"][a]["err_Cd_p"]) for a in ARCS) for r in rows]
                )
            ),
            "median_cancelled": float(
                np.median([r["p_arc_cancellation"] for r in rows])
            ),
            "median_surface_cp_rmse": float(np.median([r["surf_Cp"] for r in rows])),
            "arcs": {
                arc: {
                    "median_abs_drag_error": float(
                        np.median([abs(r["arcs"][arc]["err_Cd_p"]) for r in rows])
                    ),
                    "median_cp_rmse": float(
                        np.median([r["arcs"][arc]["Cp_rmse"] for r in rows])
                    ),
                    "airfoils_better_than_baseline_drag": sum(
                        abs(m[label]["arcs"][arc]["err_Cd_p"])
                        < abs(m["baseline"]["arcs"][arc]["err_Cd_p"])
                        for m in cases.values()
                    ),
                    "airfoils_better_than_baseline_cp": sum(
                        m[label]["arcs"][arc]["Cp_rmse"]
                        < m["baseline"]["arcs"][arc]["Cp_rmse"]
                        for m in cases.values()
                    ),
                }
                for arc in ARCS
            },
        }
    write_json(OUT, {"level": "07", "n": 16, "summary": summary, "cases": cases})
    print(json.dumps(summary, indent=1))
    for sid, models in cases.items():
        cells = {
            k: (
                round(
                    1e3 * sum(abs(models[k]["arcs"][a]["err_Cd_p"]) for a in ARCS), 2
                ),
                round(1e3 * models[k]["err_Cd_p"], 2),
            )
            for k in ("baseline", "S2")
        }
        print(sid, "(sum of arc errors, net) x1e3", cells)


if __name__ == "__main__":
    main()
