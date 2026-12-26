"""Evaluate only the locked Stage 8B S2 candidate on its 16 validation cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stage5_evaluate_baseline import run_stage5_evaluation

RUN_DIR = ROOT / "artifacts" / "stage8b_s2" / "s2_dimless_s1_h3_lvl07_seed43"


def main() -> None:
    record = json.loads((RUN_DIR / "run_record.json").read_text(encoding="utf-8"))
    if (
        record["run_id"] != RUN_DIR.name
        or record["status"] != "completed"
        or record["config"]["seed"] != 43
        or record["config"]["use_dimensionless_physics"] is not True
    ):
        raise ValueError(
            "Stage 8B val evaluation requires the completed S2 seed-43 run"
        )
    out_dir = RUN_DIR / "eval_val"
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Stage 8B val outputs: {out_dir}")
    run_stage5_evaluation(
        RUN_DIR,
        partition="val",
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
