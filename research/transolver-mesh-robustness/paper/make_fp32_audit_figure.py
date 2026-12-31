"""Render the 1,382-case FP32 full-inventory audit figure for the manuscript.

Reads only the saved shard index receipts from the FP32 evaluation archive.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ARCHIVE = Path(r"C:\Users\z0054zwy\Downloads\archive\transolver_full_dataset_eval")
OUT = Path(__file__).resolve().parent / "figures" / "fp32_dataset_audit.png"
WIDE = 7.16
BASE_COLOR = "#6b7280"
FINAL_COLOR = "#138368"
TRAIN_COLOR = "#b45309"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "lines.linewidth": 1.1,
        "savefig.facecolor": "white",
    }
)


def load_archive() -> tuple[dict, dict, list[str]]:
    cases = {}
    for shard in sorted(ARCHIVE.glob("native_*")):
        index = json.loads((shard / "index.json").read_text(encoding="utf-8"))
        for sid, entry in index["cases"].items():
            cases[sid] = entry["receipt"]
    acc: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    drf: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for sid, receipt in cases.items():
        if receipt["runtime"]["precision"] != "fp32":
            raise ValueError(f"Unexpected precision for {sid}")
        for row in receipt["accuracy"]:
            lv = str(row.get("level") or row.get("fidelity_id")).zfill(2)
            acc[lv][row["model"]][sid] = row
        for row in receipt["drift"]:
            pair = (
                f"{str(row['fidelity_id_a']).zfill(2)}_"
                f"vs_{str(row['fidelity_id_b']).zfill(2)}"
            )
            drf[pair][row["model"]][sid] = row
    return acc, drf, sorted(cases)


def main() -> None:
    acc, drf, sids = load_archive()
    n = len(sids)
    levels = ("00", "07", "10")
    nodes = [
        float(np.median([acc[lv]["baseline"][s]["n_nodes"] for s in sids]))
        for lv in levels
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(WIDE, 2.35), gridspec_kw={"width_ratios": (1.05, 1.0, 1.25)}
    )

    # Panel (a): Median volume and surface error across meshes
    ax = axes[0]
    for model, color, marker, label in (
        ("baseline", BASE_COLOR, "s", "Transolver"),
        ("final", FINAL_COLOR, "^", "Mesh+Wind+ND"),
    ):
        vol = [
            float(
                np.median([acc[lv][model][s]["volume_weighted_rel_l2"] for s in sids])
            )
            for lv in levels
        ]
        surf = [
            float(
                np.median([acc[lv][model][s]["surface_weighted_rel_l2"] for s in sids])
            )
            for lv in levels
        ]
        ax.plot(nodes, vol, marker=marker, ms=3.5, color=color, label=f"{label}, vol")
        ax.plot(
            nodes,
            surf,
            marker=marker,
            ms=3.0,
            color=color,
            ls="--",
            alpha=0.8,
            label=f"{label}, surf",
        )
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xlim(5.5e3, 2.5e5)
    ax.axvspan(1.48e4, 2.25e4, color="#fde3c4", lw=0, zorder=0)
    ax.set_xticks(
        nodes, [f"{lv}\n{k / 1e3:.0f}k" for lv, k in zip(levels, nodes, strict=True)]
    )
    ax.get_xticklabels()[1].set(color=TRAIN_COLOR, fontweight="bold")
    ax.set_ylim(0, 0.45)
    ax.text(
        nodes[1],
        0.97,
        "train",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=5.8,
        color=TRAIN_COLOR,
        fontweight="bold",
    )
    ax.set_xlabel("Inference mesh, nodes", labelpad=1)
    ax.set_ylabel("Median relative $L_2$ error", labelpad=1)
    ax.set_title(f"(a) Mesh stability (n = {n:,})")
    ax.grid(axis="y", alpha=0.25, lw=0.4)
    ax.legend(
        frameon=False,
        loc="center right",
        bbox_to_anchor=(1.0, 0.50),
        fontsize=5.4,
        handlelength=1.6,
    )

    # Panel (b): All 1,382 airfoils at level 10, Baseline vs Final volume error
    ax = axes[1]
    bx = np.array([acc["10"]["baseline"][s]["volume_weighted_rel_l2"] for s in sids])
    fy = np.array([acc["10"]["final"][s]["volume_weighted_rel_l2"] for s in sids])
    lim = float(np.percentile(bx, 99.5)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.7, alpha=0.6, label="$y = x$")
    ax.scatter(bx, fy, s=4, color=FINAL_COLOR, alpha=0.35, lw=0, rasterized=True)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.text(
        0.04,
        0.95,
        f"100% below diagonal\n({int(np.sum(fy < bx)):,}/{n:,})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.8,
        color="#0b5345",
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.2},
    )
    ax.set_xlabel("Transolver vol. error (mesh 10)", labelpad=1)
    ax.set_ylabel("Mesh+Wind+ND vol. error (mesh 10)", labelpad=1)
    ax.set_title("(b) Every airfoil at level 10")
    ax.grid(alpha=0.25, lw=0.4)

    # Panel (c): Share of airfoils improved at level 10 (and 07->10 drift)
    ax = axes[2]
    items = [
        ("Volume (10)", "acc", "10", "volume_weighted_rel_l2"),
        ("Wake (10)", "acc", "10", "region_wake_weighted_rel_l2"),
        ("07–10 vol. drift", "drf", "07_vs_10", "volume_rel_l2"),
        ("Near-wall (10)", "acc", "10", "region_near_wall_weighted_rel_l2"),
        ("Shear x (10)", "acc", "10", "surface_weighted_rel_l2_wss_x"),
        ("Surface (10)", "acc", "10", "surface_weighted_rel_l2"),
        ("Drag (10)", "acc", "10", "abs_err_cd_vs_of"),
        ("Lift (10)", "acc", "10", "abs_err_cl_vs_of"),
        ("Drag (07)", "acc", "07", "abs_err_cd_vs_of"),
    ]
    labels, pcts, colors = [], [], []
    for label, kind, key, metric in items:
        src = acc[key] if kind == "acc" else drf[key]
        wins = sum(src["final"][s][metric] < src["baseline"][s][metric] for s in sids)
        pct = 100.0 * wins / n
        labels.append(label)
        pcts.append(pct)
        colors.append(FINAL_COLOR if pct >= 95.0 else "#d98032")
    y = np.arange(len(labels))
    ax.barh(y, pcts, height=0.68, color=colors)
    ax.invert_yaxis()
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 124)
    ax.set_xticks([0, 50, 100])
    ax.axvline(50, color="k", lw=0.5, ls=":", alpha=0.5)
    for yi, pct in zip(y, pcts, strict=True):
        ax.text(pct + 1.8, yi, f"{pct:.1f}%", va="center", fontsize=5.5)
    ax.set_xlabel("Airfoils improved over Transolver (%)", labelpad=1)
    ax.set_title("(c) Win rate across 1,382 airfoils")
    ax.grid(axis="x", alpha=0.25, lw=0.4)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.20, wspace=0.48)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=400)
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
