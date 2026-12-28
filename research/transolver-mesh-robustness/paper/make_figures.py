"""Render the paper figures at IEEE print size on a white background.

Reads saved artifacts only: no HDF5 case files, checkpoints, inference or test
data. Slide/video figures under ``artifacts/video_presentation`` are not modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
VIDEO = ART / "video_presentation"
SLICES = VIDEO / "slice_diagnosis"
FINEST = VIDEO / "level10_exploration"
OUT = Path(__file__).resolve().parent / "figures"

HERO = "01547"
LEVELS = ("00", "07", "09")
HERO_LEVELS = ("00", "07", "10")
ROLES = {
    "00": "Coarse mesh 00\n(inference only)",
    "07": "Training mesh 07",
    "10": "Finest mesh 10\n(inference only)",
}
TRAIN = "#b45309"
UNSEEN = "#172536"
MODELS = ("baseline", "h3", "s1", "s2")
LABELS = {
    "cfd": "CFD",
    "baseline": "Baseline",
    "h1": "H1 (raw area)",
    "h3": "H3",
    "s1": "H3+S1",
    "s2": "H3+S1+S2",
}
COLORS = {
    "baseline": "#6b7280",
    "h1": "#c8402f",
    "h3": "#1f77b4",
    "s1": "#8a5ba8",
    "s2": "#138368",
}
POOL_MODELS = ("baseline", "h1", "h3")
POOL_LAYERS = (0, 6, 11)
FULL = (-2.5, 4.65, -1.9, 1.85)
CLOSE = (-0.15, 1.45, -0.42, 0.42)
WINDOW = (-0.4, 2.4, -0.8, 0.8)
GRID = (120, 240)
RING = "#0093a8"
WIDE, COLUMN = 7.16, 3.5
# Low mass must stay visible on white, so the palest end of magma_r is dropped.
POOL_CMAP = LinearSegmentedColormap.from_list(
    "pool_light", plt.get_cmap("magma_r")(np.linspace(0.10, 1.0, 256))
)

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
        "lines.linewidth": 1.0,
        "savefig.facecolor": "white",
    }
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=400)
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def airfoil(ax, points: np.ndarray) -> None:
    ax.add_patch(
        Polygon(points[:, :2], closed=True, fc="white", ec="#172536", lw=0.6, zorder=3)
    )


def panel_axes(ax, bounds, *, left: bool, bottom: bool) -> None:
    ax.set_xlim(*bounds[:2])
    ax.set_ylim(*bounds[2:])
    ax.set_aspect("equal")
    ax.tick_params(labelleft=left, labelbottom=bottom)
    if left:
        ax.set_ylabel("$y/c$", labelpad=1)
    if bottom:
        ax.set_xlabel("$x/c$", labelpad=1)


def side_bar(fig, position, cmap, norm, label: str, extend: str) -> None:
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes(position), extend=extend
    )
    bar.ax.tick_params(labelsize=6)
    bar.set_label(label, fontsize=6.5, labelpad=2)


def role_color(level: str) -> str:
    return TRAIN if level == "07" else UNSEEN


def hero_fields() -> dict[str, np.ndarray]:
    """Merge the saved 00/07/09 hero telemetry with the level-10 inference."""
    path = FINEST / "level10_fields.npz"
    run = read_json(FINEST / "run.json")
    if (
        run["status"] != "completed"
        or hashlib.sha256(path.read_bytes()).hexdigest() != run["fields_sha256"]
    ):
        raise ValueError("Level-10 fields do not match their completed run record")
    with np.load(VIDEO / "all_targets" / "telemetry.npz", allow_pickle=False) as saved:
        data = {
            k: saved[k] for k in saved.files if k.startswith(HERO) or k == "grid_xy"
        }
    with np.load(path, allow_pickle=False) as fine:
        np.testing.assert_allclose(fine["grid_xy"], data["grid_xy"], atol=1e-6)
        data[f"{HERO}_10_coords"] = fine["coords"]
        data[f"{HERO}_10_triangles"] = fine["triangles"]
        for model in ("cfd", *MODELS):
            key = f"{HERO}_10_{model}"
            data[key + "_grid"] = fine[model + "_grid"]
            data[key + "_mask"] = fine["grid_mask"]
            data[key + "_surface"] = np.hstack(
                (fine["surface_xy"], fine[model + "_surface"])
            )
    return data


def mesh_sweep() -> None:
    folder = ART / "level10_val"
    summary = read_json(folder / "summary.json")
    if summary["status"] != "completed" or len(summary["sample_ids"]) != 16:
        raise ValueError("Incomplete level-10 validation evaluation")
    levels = (*LEVELS, "10")
    fig, axes = plt.subplots(
        1, 4, figsize=(WIDE, 2.3), gridspec_kw={"width_ratios": (1, 1, 1, 1.05)}
    )
    keys = ("volume_weighted_rel_l2", "surface_weighted_rel_l2", "abs_err_cd_vs_of")
    nodes: list[float] = []
    for column, (model, marker) in enumerate(
        zip(MODELS, ("s", "o", "D", "^"), strict=True)
    ):
        metrics = summary["models"][model]["metric_a"]
        nodes = [metrics[lv]["val"]["n_nodes"]["median"] for lv in levels]
        with (folder / f"{model}_metric_a.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            drag = {
                (r["sample_id"], r["level"]): float(r["cd_pred"])
                for r in csv.DictReader(handle)
            }
        change = {
            sid: 1e3 * (drag[sid, "10"] - drag[sid, "07"])
            for sid in summary["sample_ids"]
        }
        offsets = np.linspace(-0.22, 0.22, len(change))
        axes[3].scatter(
            column + offsets, list(change.values()), s=7, color=COLORS[model], lw=0
        )
        axes[3].scatter(
            column + offsets[list(change).index(HERO)],
            change[HERO],
            s=26,
            fc="none",
            ec="k",
            lw=0.7,
        )
        print(f"  drag change {model}: {np.round(sorted(change.values()), 2)}")
        for ax, key in zip(axes, keys, strict=False):
            scale = 1e3 if key.startswith("abs") else 1.0
            values = [scale * metrics[lv]["val"][key]["median"] for lv in levels]
            print(f"  sweep {model} {key}: {np.round(values, 5)}")
            ax.plot(
                nodes,
                values,
                marker=marker,
                ms=3.2,
                color=COLORS[model],
                label=LABELS[model],
            )
    names = (
        "(a) Volume error",
        "(b) Surface error",
        r"(c) Drag error ($\times10^{-3}$)",
    )
    for ax, name in zip(axes, names, strict=False):
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xlim(5.6e3, 2.5e5)
        ax.axvspan(1.5e4, 2.22e4, color="#fde3c4", lw=0, zorder=0)
        ax.set_xticks(
            nodes,
            [f"{lv}\n{n / 1e3:.0f}k" for lv, n in zip(levels, nodes, strict=True)],
        )
        ax.get_xticklabels()[1].set(color=TRAIN, fontweight="bold")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.text(
            nodes[1],
            0.975,
            "training\nmesh",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=5.8,
            color=TRAIN,
            fontweight="bold",
        )
        ax.set_xlabel("Inference mesh, nodes", labelpad=1)
        ax.set_title(name)
        ax.grid(axis="y", alpha=0.25, lw=0.4)
    axes[3].axhline(0, color="k", lw=0.5)
    axes[3].set_xticks(range(4), ["Base-\nline", "H3", "H3+\nS1", "H3+S1\n+S2"])
    axes[3].set_xlabel("One dot per airfoil", labelpad=1)
    axes[3].set_title(r"(d) $C_d$ change, 07 to 10 ($\times10^{-3}$)")
    axes[3].grid(axis="y", alpha=0.25, lw=0.4)
    axes[0].set_ylabel("Median error, 16 airfoils", labelpad=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.20, wspace=0.27)
    save(fig, "mesh_sweep.png")


def native_meshes(data) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 4.8))
    windows = ((-0.045, 0.19, -0.10, 0.10), (0.84, 1.24, -0.17, 0.17))
    for col, level in enumerate(HERO_LEVELS):
        coords = data[f"{HERO}_{level}_coords"]
        tri = data[f"{HERO}_{level}_triangles"]
        edges = np.unique(
            np.sort(np.concatenate((tri[:, :2], tri[:, 1:], tri[:, [2, 0]])), axis=1),
            axis=0,
        )
        segments = coords[edges]
        low, high = segments.min(axis=1), segments.max(axis=1)
        for row, bounds in enumerate(windows):
            x0, x1, y0, y1 = bounds
            keep = (
                (high[:, 0] >= x0)
                & (low[:, 0] <= x1)
                & (high[:, 1] >= y0)
                & (low[:, 1] <= y1)
            )
            ax = axes[row, col]
            ax.add_collection(
                LineCollection(
                    list(segments[keep]),
                    colors="#24678a",
                    linewidths=0.07 if level == "10" else 0.18,
                )
            )
            airfoil(ax, data[f"{HERO}_{level}_cfd_surface"])
            panel_axes(ax, bounds, left=col == 0, bottom=True)
        role = ROLES[level].replace("\n", " ")
        axes[0, col].set_title(
            f"{role}\n{len(coords):,} nodes", color=role_color(level)
        )
    fig.subplots_adjust(
        left=0.08, right=0.995, top=0.935, bottom=0.075, wspace=0.06, hspace=0.16
    )
    save(fig, "native_meshes.png")


def stage6_counterfactual() -> None:
    probe = read_json(ART / "stage6_probes" / "stage6_probe_report.json")
    probe = probe["summary"]["probe1"]
    metrics = (
        ("abs_diff_cd", r"$|\Delta C_d|$"),
        ("abs_diff_cl", r"$|\Delta C_l|$"),
        ("surface_rel_l2", "Surface"),
        ("volume_rel_l2", "Volume"),
    )
    pairs = ("00_vs_07", "07_vs_09", "00_vs_09")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.95), width_ratios=(1.55, 1))
    for i, pair in enumerate(pairs):
        cut = [
            100
            * (
                1
                - probe["metric_b_after"][pair][key]["median"]
                / probe["metric_b_before"][pair][key]["median"]
            )
            for key, _ in metrics
        ]
        print(f"  frozen-slice reduction {pair}: {np.round(cut, 1)}")
        axes[0].bar(
            np.arange(4) + 0.26 * (i - 1),
            cut,
            0.25,
            color=("#9ec5dd", "#4a90b8", "#1b4f72")[i],
            label=pair.replace("_vs_", r"$\leftrightarrow$"),
        )
    axes[0].set_xticks(range(4), [label for _, label in metrics])
    axes[0].set_ylim(0, 128)
    axes[0].set_yticks(range(0, 101, 25))
    axes[0].set_ylabel("Drift removed (%)", labelpad=1)
    axes[0].legend(
        ncol=3, frameon=False, loc="upper center", columnspacing=0.7, handlelength=1
    )
    axes[0].set_title("(a) Frozen-07 slices")

    path = ART / "stage5_eval/baseline_lvl07_seed43/val/per_case_metric_a.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    zones = ("near_wall", "wake", "far_field")
    nodes, area = [], []
    for level in LEVELS:
        own = [r for r in rows if r["fidelity_id"].zfill(2) == level]
        nodes.append(
            np.median(
                [
                    100 * float(r["region_near_wall_n_nodes"]) / float(r["n_nodes"])
                    for r in own
                ]
            )
        )
        area.append(
            np.median(
                [
                    100
                    * float(r["region_near_wall_area"])
                    / sum(float(r[f"region_{z}_area"]) for z in zones)
                    for r in own
                ]
            )
        )
    print(f"  near-wall node share {np.round(nodes, 1)}, area {np.round(area, 2)}")
    axes[1].bar(np.arange(3) - 0.2, nodes, 0.38, color="#d98032", label="nodes")
    axes[1].bar(np.arange(3) + 0.2, area, 0.38, color="#172536", label="area")
    for i, (n, a) in enumerate(zip(nodes, area, strict=True)):
        axes[1].text(i - 0.2, n + 1.5, f"{n:.1f}", ha="center", fontsize=5.5)
        axes[1].text(i + 0.22, a + 1.5, f"{a:.2f}", ha="center", fontsize=5.5)
    axes[1].set_xticks(range(3), LEVELS)
    axes[1].set_xlabel("Mesh", labelpad=1)
    axes[1].set_ylabel("Near-wall share (%)", labelpad=1)
    axes[1].set_ylim(0, 82)
    axes[1].legend(frameon=False, ncol=2, loc="upper center", handlelength=1)
    axes[1].set_title("(b) Node crowding")
    fig.subplots_adjust(left=0.105, right=0.995, top=0.90, bottom=0.165, wspace=0.36)
    save(fig, "stage6_counterfactual.png")


def pool_panel(ax, data, weights, bounds, *, left: bool, bottom: bool) -> None:
    x0, x1, y0, y1 = bounds
    coords = data["coords"]
    mass, _, _ = np.histogram2d(
        coords[:, 0],
        coords[:, 1],
        bins=(260, 138),
        range=((x0, x1), (y0, y1)),
        weights=weights,
    )
    ax.imshow(
        np.ma.masked_less_equal(100 * mass.T, 0),
        origin="lower",
        extent=bounds,
        interpolation="nearest",
        cmap=POOL_CMAP,
        norm=LogNorm(1e-5, 10),
    )
    ax.add_collection(
        LineCollection(
            list(data["wall"][data["wall_edges"]]), colors="#172536", linewidths=0.6
        )
    )
    panel_axes(ax, bounds, left=left, bottom=bottom)


def typical_slice(data, info) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 1.75))
    for col, name in enumerate(POOL_MODELS):
        stats = info["models"][name]["layers"]["6"]
        pool_panel(
            axes[col], data, data[f"{name}_6_token"], FULL, left=col == 0, bottom=True
        )
        axes[col].set_title(
            f"{LABELS[name]}: {stats['selected_nodes_for_90pct']:,} nodes hold 90%"
        )
    q = data["h1_6_token"]
    count = info["models"]["h1"]["layers"]["6"]["selected_nodes_for_90pct"]
    top = np.argsort(q)[::-1][:count]
    points = data["coords"][top]
    print(f"  H1 L6 top nodes {np.round(100 * q[top], 1)}: {100 * q[top].sum():.1f}%")
    axes[1].scatter(
        points[:, 0], points[:, 1], s=20, fc="none", ec=RING, lw=0.9, zorder=5
    )
    label_x = np.linspace(-2.05, 0.35, count)
    for i, index in enumerate(np.argsort(points[:, 0])):
        axes[1].annotate(
            f"{100 * q[top[index]]:.1f}%",
            xy=points[index],
            xytext=(label_x[i], 0.95 if i % 2 == 0 else -0.95),
            ha="center",
            va="center",
            fontsize=6,
            color="#006d7d",
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
            arrowprops={"arrowstyle": "-", "color": RING, "lw": 0.6},
            zorder=6,
        )
    fig.subplots_adjust(left=0.052, right=0.915, top=0.90, bottom=0.16, wspace=0.06)
    side_bar(
        fig,
        [0.928, 0.19, 0.010, 0.68],
        POOL_CMAP,
        LogNorm(1e-5, 10),
        "Pooling mass per bin (%)",
        "both",
    )
    save(fig, "h1_typical_slice_collapse_light.png")


def near_airfoil(data, info) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(WIDE, 4.35))
    for row, layer in enumerate(POOL_LAYERS):
        for col, name in enumerate(POOL_MODELS):
            ax = axes[row, col]
            stats = info["models"][name]["layers"][str(layer)]
            pool_panel(
                ax,
                data,
                data[f"{name}_{layer}_mean"],
                CLOSE,
                left=col == 0,
                bottom=row == 2,
            )
            ax.set_title(
                f"{LABELS[name]}, L{layer}: $N_{{\\mathrm{{eff}}}}$ = "
                f"{stats['median_slice_n_eff']:,.1f}, "
                f"near wall {100 * stats['near_wall_normalized_mass']:.1f}%",
                fontsize=6.3,
                pad=2.5,
            )
    fig.subplots_adjust(
        left=0.058, right=0.915, top=0.965, bottom=0.07, wspace=0.05, hspace=0.17
    )
    side_bar(
        fig,
        [0.928, 0.25, 0.010, 0.50],
        POOL_CMAP,
        LogNorm(1e-5, 10),
        "Mean pooling mass per bin (%)",
        "both",
    )
    save(fig, "near_airfoil_pooling_layers_light.png")


def depth_diagnosis(info) -> None:
    h1 = read_json(
        ART / "stage7_h1/h1_quadrature_lvl07_seed43/diag_val/h1_diagnostic_report.json"
    )
    h3 = read_json(
        ART
        / "stage7_h3/h3_sdf_quadrature_lvl07_seed43/diagnostics_val/xray_h3_seed43.json"
    )
    case1 = next(c for c in h1["per_case"] if c["sample_id"] == HERO)
    case3 = next(c for c in h3["per_case"] if c["sample_id"] == HERO)
    drift = {
        "baseline": case1["drift"]["baseline"]["00_vs_07"],
        "h1": case1["drift"]["h1"]["00_vs_07"],
        "h3": case3["slice_drift"]["00_vs_07"],
    }
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.05))
    depth = range(12)
    for name, marker in zip(POOL_MODELS, ("s", "^", "o"), strict=True):
        rows = info["models"][name]["layers"]
        series = (
            [rows[str(i)]["median_slice_n_eff"] for i in depth],
            [100 * rows[str(i)]["near_wall_normalized_mass"] for i in depth],
            [drift[name][str(i)] for i in depth],
        )
        for ax, values in zip(axes, series, strict=True):
            ax.plot(
                depth,
                values,
                marker=marker,
                ms=2.8,
                color=COLORS[name],
                label=LABELS[name],
            )
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"Median $N_{\mathrm{eff}}$ per slice", labelpad=1)
    axes[0].set_title("(a) Effective support")
    axes[0].legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.47))
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel(r"Mass with $\mathrm{sdf}\leq 0.05c$ (%)", labelpad=1)
    axes[1].set_title("(b) Near-wall pooling mass")
    axes[2].set_ylabel("Relative slice drift", labelpad=1)
    axes[2].set_title(r"(c) $00\leftrightarrow07$ post-attention drift")
    for ax in axes:
        ax.set_xlabel("Layer", labelpad=1)
        ax.set_xticks(depth)
        ax.grid(alpha=0.25, lw=0.4)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.165, wspace=0.24)
    save(fig, "layer_depth_3panel_diagnosis_light.png")


def masked_fields(data, sid: str, models, levels, channel: int):
    xy = data["grid_xy"].reshape(*GRID, 2)
    valid = np.ones(GRID, dtype=bool)
    fields = {}
    for level in levels:
        for model in models:
            key = f"{sid}_{level}_{model}"
            values = data[key + "_grid"].reshape(*GRID, 3)
            valid &= data[key + "_mask"].reshape(GRID)
            valid &= np.isfinite(values).all(axis=2)
            fields[level, model] = values[:, :, channel]
    x, y = xy[:, :, 0], xy[:, :, 1]
    roi = valid & (x >= WINDOW[0]) & (x <= WINDOW[1])
    roi &= (y >= WINDOW[2]) & (y <= WINDOW[3])
    if not roi.any():
        raise ValueError(f"No common fluid points for {sid}")
    return xy, valid, roi, fields


def draw_field(ax, xy, valid, values, cmap, norm, wall, *, left, bottom) -> None:
    ax.imshow(
        np.ma.masked_where(~valid, values),
        origin="lower",
        interpolation="nearest",
        extent=(xy[0, 0, 0], xy[0, -1, 0], xy[0, 0, 1], xy[-1, 0, 1]),
        cmap=cmap,
        norm=norm,
    )
    airfoil(ax, wall)
    panel_axes(ax, WINDOW, left=left, bottom=bottom)


def tag_mean(ax, value: float) -> None:
    ax.text(
        0.975,
        0.05,
        f"mean {value:.4f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.8,
        bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 1.0},
        zorder=4,
    )


def pressure_hero(data, u_inf: float) -> None:
    xy, valid, roi, fields = masked_fields(
        data, HERO, ("cfd", *MODELS), ("07", "10"), 2
    )
    q = 0.5 * u_inf**2
    wall = data[f"{HERO}_07_cfd_surface"]
    fig, axes = plt.subplots(3, 5, figsize=(WIDE, 3.05))
    err_norm, drift_norm = Normalize(0, 0.25), Normalize(0, 0.12)
    for col, model in enumerate(("cfd", *MODELS)):
        is_cfd = model == "cfd"
        axes[0, col].set_title("CFD" if is_cfd else LABELS[model])
        for row, level in enumerate(("07", "10")):
            ax = axes[row, col]
            error = np.abs(fields[level, model] - fields[level, "cfd"]) / q
            draw_field(
                ax,
                xy,
                valid,
                fields[level, "cfd"] / q if is_cfd else error,
                "RdBu_r" if is_cfd else "inferno",
                Normalize(-1.5, 1.0) if is_cfd else err_norm,
                wall,
                left=is_cfd,
                bottom=False,
            )
            if not is_cfd:
                tag_mean(ax, float(error[roi].mean()))
                print(f"  hero p {model} mesh {level}: {error[roi].mean():.4f}")
        drift = np.abs(fields["07", model] - fields["10", model]) / q
        draw_field(
            axes[2, col],
            xy,
            valid,
            drift,
            "inferno",
            drift_norm,
            wall,
            left=is_cfd,
            bottom=True,
        )
        tag_mean(axes[2, col], float(drift[roi].mean()))
        print(f"  hero p {model} 07v10 drift: {drift[roi].mean():.4f}")
    axes[0, 0].set_ylabel("Training 07\nerror", color=TRAIN)
    axes[1, 0].set_ylabel("Finest 10\nerror", color=UNSEEN)
    axes[2, 0].set_ylabel("Change\n07 to 10", color=UNSEEN)
    fig.subplots_adjust(
        left=0.08, right=0.915, top=0.945, bottom=0.09, wspace=0.05, hspace=0.07
    )
    side_bar(
        fig,
        [0.928, 0.42, 0.010, 0.48],
        "inferno",
        err_norm,
        r"$|p-p_{\mathrm{CFD}}|/q$",
        "max",
    )
    side_bar(
        fig,
        [0.928, 0.10, 0.010, 0.24],
        "inferno",
        drift_norm,
        r"$|p_{07}-p_{10}|/q$",
        "max",
    )
    save(fig, "pressure_accuracy_and_consistency.png")


def field_grid(data, u_inf: float, channel: int, symbol: str, mode: str, name: str):
    models = ("cfd", *MODELS)
    xy, valid, roi, fields = masked_fields(data, HERO, models, HERO_LEVELS, channel)
    fields = {key: value / u_inf for key, value in fields.items()}
    reference = np.concatenate([fields[lv, "cfd"][roi] for lv in HERO_LEVELS])
    low, high = np.quantile(reference, (0.01, 0.99))
    ref_norm = Normalize(low, high)
    errors = {
        (lv, m): np.abs(fields[lv, m] - fields[lv, "cfd"])
        for lv in HERO_LEVELS
        for m in MODELS
    }
    err_norm = Normalize(
        0, np.quantile(np.concatenate([e[roi] for e in errors.values()]), 0.98)
    )
    fig, axes = plt.subplots(3, 5, figsize=(WIDE, 3.05))
    for row, level in enumerate(HERO_LEVELS):
        wall = data[f"{HERO}_{level}_cfd_surface"]
        for col, model in enumerate(models):
            ax = axes[row, col]
            is_error = mode == "errors" and model != "cfd"
            draw_field(
                ax,
                xy,
                valid,
                errors[level, model] if is_error else fields[level, model],
                "inferno" if is_error else "RdBu_r",
                err_norm if is_error else ref_norm,
                wall,
                left=col == 0,
                bottom=row == 2,
            )
            if is_error:
                mean = float(errors[level, model][roi].mean())
                tag_mean(ax, mean)
                print(f"  {name} {level} {model}: {mean:.4f}")
            if row == 0:
                ax.set_title(LABELS[model])
        axes[row, 0].set_ylabel(
            ROLES[level], labelpad=2, fontsize=6.2, color=role_color(level)
        )
    fig.subplots_adjust(
        left=0.08, right=0.915, top=0.945, bottom=0.09, wspace=0.05, hspace=0.07
    )
    if mode == "errors":
        side_bar(
            fig,
            [0.928, 0.545, 0.010, 0.38],
            "RdBu_r",
            ref_norm,
            f"CFD {symbol}$/U_\\infty$",
            "both",
        )
        side_bar(
            fig,
            [0.928, 0.105, 0.010, 0.38],
            "inferno",
            err_norm,
            f"Error in {symbol}$/U_\\infty$",
            "max",
        )
    else:
        side_bar(
            fig,
            [0.928, 0.20, 0.010, 0.63],
            "RdBu_r",
            ref_norm,
            f"{symbol}$/U_\\infty$",
            "both",
        )
    save(fig, name)


def reynolds_scaling() -> None:
    summary = read_json(
        ART / "stage8b_s2/s2_dimless_s1_h3_lvl07_seed43/eval_ood/s2_ood_summary.json"
    )
    scaling = summary["speed_scaling"]
    ids = set(scaling["sample_ids"])
    cases = [c for c in summary["cases"] if c["case"]["sample_id"] in ids]
    if len(cases) != scaling["n"]:
        raise ValueError("Speed-scaling cohort mismatch")
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    speed = np.array([c["case"]["u_inf"] for c in cases])
    line = np.linspace(speed.min(), speed.max(), 50)
    for key, model, marker in (
        ("baseline", "baseline", "s"),
        ("h3", "h3", "o"),
        ("s1_h3", "s1", "D"),
        ("s2", "s2", "^"),
    ):
        fit = scaling["fits"]["vol u_x"][key]["nondimensional"]
        values = np.array([c["A"]["07"][key]["nd_rmse_volume_ux"] for c in cases])
        slope, intercept = np.polyfit(np.log(speed), np.log(values), 1)
        np.testing.assert_allclose(slope, fit["b"], atol=1e-6)
        ax.scatter(speed, values, s=9, marker=marker, color=COLORS[model], lw=0)
        ax.plot(
            line,
            np.exp(intercept) * line**slope,
            color=COLORS[model],
            label=f"{LABELS[model]}: $b_{{nd}}={slope:+.3f}$",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks([30, 45, 60, 90], ["30", "45", "60", "90"])
    ax.set_yticks([0.01, 0.02, 0.03, 0.05], ["0.01", "0.02", "0.03", "0.05"])
    ax.set_ylim(0.0065, 0.125)
    ax.set_xlabel(r"Freestream speed $U_\infty$ (m/s), collinear with Re", labelpad=1)
    ax.set_ylabel(r"$u_x$ RMSE $/\,U_\infty$", labelpad=1)
    ax.grid(alpha=0.25, lw=0.4)
    ax.legend(frameon=False, loc="upper center", ncol=2, columnspacing=1)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.985, bottom=0.145)
    save(fig, "re_scaling_collapse.png")


def surface_drag(data, info) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.05))
    cfd = data[f"{HERO}_07_cfd_surface"]
    axes[0].plot(cfd[:, 0], cfd[:, 2], "k--", lw=1.1, label="CFD", zorder=5)
    upper = cfd[:, 1] >= 0
    order = np.argsort(cfd[upper, 0])
    for model in MODELS:
        surface = data[f"{HERO}_07_{model}_surface"]
        style = {"color": COLORS[model], "lw": 0.8, "label": LABELS[model]}
        axes[0].plot(surface[:, 0], surface[:, 2], **style)
        axes[1].plot(
            cfd[upper, 0][order],
            (surface[:, 2] - cfd[:, 2])[upper][order],
            **style,
        )
    axes[0].invert_yaxis()
    axes[0].set_ylabel("$C_p$", labelpad=1)
    axes[0].set_title("(a) Wall pressure, mesh 07")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_ylabel(r"$C_p-C_{p,\mathrm{CFD}}$", labelpad=1)
    axes[1].set_title("(b) Upper-surface pressure error")
    for ax in axes[:2]:
        ax.set_xlabel("$x/c$", labelpad=1)
        ax.grid(alpha=0.25, lw=0.4)
    arcs = ("LE", "mid_upper", "mid_lower", "TE")
    for key, model, shift in (("S1+H3", "s1", -0.19), ("S2", "s2", 0.19)):
        rows = info["arcs"]["models"][key]["arcs"]
        values = [1e3 * rows[arc]["err_Cd_p"] for arc in arcs]
        axes[2].bar(
            np.arange(4) + shift, values, 0.36, color=COLORS[model], label=LABELS[model]
        )
        print(f"  hero arc err x1e3 {model}: {np.round(values, 3)}")
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set_xticks(range(4), ["LE", "Mid upper", "Mid lower", "TE"])
    axes[2].set_ylabel(r"Signed $C_{d,p}$ error ($\times10^{-3}$)", labelpad=1)
    axes[2].set_title("(c) Pressure drag by arc")
    axes[2].grid(axis="y", alpha=0.25, lw=0.4)
    axes[2].legend(frameon=False)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.90, bottom=0.165, wspace=0.27)
    save(fig, "surface_pressure_and_drag.png")


def ood_cases(data, info) -> None:
    groups = (
        ("high_aoa", "High AoA"),
        ("high_re", "High Re"),
        ("low_re", "Low Re"),
        ("thick", "Thick"),
    )
    fig, axes = plt.subplots(4, 3, figsize=(COLUMN, 3.15))
    err_norm = Normalize(0, 0.25)
    for row, (group, label) in enumerate(groups):
        case = info["ood"][group]
        sid = case["sample_id"]
        xy, valid, roi, fields = masked_fields(
            data, sid, ("cfd", "baseline", "s2"), ("07",), 2
        )
        q = 0.5 * float(case["u_inf"]) ** 2
        reference = fields["07", "cfd"] / q
        for col, model in enumerate(("cfd", "baseline", "s2")):
            ax = axes[row, col]
            is_cfd = model == "cfd"
            error = np.abs(fields["07", model] / q - reference)
            draw_field(
                ax,
                xy,
                valid,
                reference if is_cfd else error,
                "RdBu_r" if is_cfd else "inferno",
                Normalize(-1.5, 1.0) if is_cfd else err_norm,
                data[f"{sid}_07_cfd_surface"],
                left=False,
                bottom=False,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if not is_cfd:
                mean = float(error[roi].mean())
                tag_mean(ax, mean)
                print(f"  {group} {sid} {model} window mean {mean:.4f}")
            if row == 0:
                ax.set_title(("CFD $C_p$", "Baseline error", "H3+S1+S2 error")[col])
        axes[row, 0].set_ylabel(f"{label}\n{sid}", fontsize=6.2, labelpad=2)
    fig.subplots_adjust(
        left=0.085, right=0.835, top=0.95, bottom=0.012, wspace=0.04, hspace=0.06
    )
    side_bar(
        fig,
        [0.85, 0.18, 0.018, 0.6],
        "inferno",
        err_norm,
        r"$|p-p_{\mathrm{CFD}}|/q$",
        "max",
    )
    save(fig, "exploratory_cases.png")


def wall_shear(data, u_inf: float) -> None:
    q = 0.5 * u_inf**2
    edges = np.linspace(0, 1, 41)
    fig, axes = plt.subplots(2, 3, figsize=(WIDE, 2.75), sharex=True, sharey="row")
    for row, (channel, symbol) in enumerate(((5, "x"), (6, "y"))):
        for col, level in enumerate(HERO_LEVELS):
            ax = axes[row, col]
            cfd = data[f"{HERO}_{level}_cfd_surface"]
            which = np.clip(np.digitize(cfd[:, 0], edges) - 1, 0, 39)
            for model in MODELS:
                surface = data[f"{HERO}_{level}_{model}_surface"]
                error = np.abs(surface[:, channel] - cfd[:, channel]) / q
                binned = [error[which == i].mean() for i in range(40)]
                ax.plot(
                    (edges[:-1] + edges[1:]) / 2,
                    1e3 * np.array(binned),
                    color=COLORS[model],
                    lw=0.9,
                    label=LABELS[model],
                )
            ax.set_yscale("log")
            ax.grid(alpha=0.25, lw=0.4)
            if row == 0:
                ax.set_title(ROLES[level].replace("\n", " "), color=role_color(level))
            else:
                ax.set_xlabel("$x/c$", labelpad=1)
        axes[row, 0].set_ylabel(
            rf"$|\Delta\tau_{{w,{symbol}}}|/q$ ($\times10^{{-3}}$)", labelpad=1
        )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, loc="upper center")
    fig.subplots_adjust(
        left=0.065, right=0.995, top=0.875, bottom=0.12, wspace=0.05, hspace=0.09
    )
    save(fig, "wall_shear_errors.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    capture = read_json(SLICES / "capture.json")
    with np.load(SLICES / "native_pooling.npz", allow_pickle=False) as data:
        typical_slice(data, capture)
        near_airfoil(data, capture)
    depth_diagnosis(capture)
    stage6_counterfactual()
    reynolds_scaling()

    info = read_json(VIDEO / "telemetry" / "telemetry.json")
    u_inf = float(info["hero"]["u_inf"])
    with np.load(VIDEO / "telemetry" / "telemetry.npz", allow_pickle=False) as data:
        surface_drag(data, info)
        ood_cases(data, info)
    hero = hero_fields()
    mesh_sweep()
    native_meshes(hero)
    pressure_hero(hero, u_inf)
    field_grid(hero, u_inf, 0, "$u_x$", "fields", "ux_fields.png")
    field_grid(hero, u_inf, 0, "$u_x$", "errors", "ux_errors.png")
    field_grid(hero, u_inf, 1, "$u_y$", "errors", "uy_errors.png")
    wall_shear(hero, u_inf)


if __name__ == "__main__":
    main()
