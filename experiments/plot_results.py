"""Generate publication-style 6-arm composite benchmark figure from 200-seed hidden-thruster CSV."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TRIALS_CSV = RESULTS_DIR / "ablation_trials_200seeds.csv"
OUT_PNG = RESULTS_DIR / "benchmark_composite.png"

ABLATION_ORDER = ["nominal", "rls_alloc", "passive_adaptive", "random_probing", "active_only", "integrated"]
ABLATION_LABELS = {
    "nominal": "Nominal\n(Frozen)",
    "rls_alloc": "RLS +\nAlloc",
    "passive_adaptive": "Passive\nAdaptive",
    "random_probing": "Random\nProbing",
    "active_only": "Active Only\n(Frozen)",
    "integrated": "Integrated\n(Ours)",
}
SHORT_LABELS = {
    "nominal": "Nominal (Fixed + Frozen)",
    "rls_alloc": "RLS + Control Alloc (Classical)",
    "passive_adaptive": "Passive Adaptive (Causal MLP)",
    "random_probing": "Random Probing + Causal",
    "active_only": "Active Only (MCTS + Frozen)",
    "integrated": "Integrated (MCTS + Causal)",
}
COLORS = {
    "nominal": "#6c757d",
    "rls_alloc": "#d97706",
    "passive_adaptive": "#2a9d8f",
    "random_probing": "#8b5cf6",
    "active_only": "#e76f51",
    "integrated": "#1d4ed8",
}


def load_trials(csv_path: Path = TRIALS_CSV) -> dict[str, dict[str, np.ndarray]]:
    raw: dict[str, list[dict[str, str]]] = {k: [] for k in ABLATION_ORDER}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            abl = row["ablation"]
            if abl in raw:
                raw[abl].append(row)

    data: dict[str, dict[str, np.ndarray]] = {}
    for abl, rows in raw.items():
        data[abl] = {
            "time_to_id": np.array([float(r["time_to_id_s"]) for r in rows]),
            "form_rmse": np.array([float(r["formation_rmse_m"]) for r in rows]),
            "a0_rmse": np.array([float(r["agent0_rmse_m"]) for r in rows]),
            "min_clr": np.array([float(r["min_clearance_m"]) for r in rows]),
            "violation": np.array([r["clearance_violation"] == "True" for r in rows]),
            "recovered": np.array([r["recovered"] == "True" for r in rows]),
            "loss": np.array([float(r["fault_loss_fraction"]) for r in rows]),
        }
    return data


def plot_composite(csv_path: Path = TRIALS_CSV, out_path: Path = OUT_PNG) -> Path:
    data = load_trials(csv_path)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Localization Time vs. Post-Fault Formation RMSE (50 seeds, shaded IQR)
    ax = axes[0]
    for abl in ABLATION_ORDER:
        d = data[abl]
        x = d["time_to_id"]
        y = d["form_rmse"]
        c = COLORS[abl]
        ax.scatter(x, y, color=c, alpha=0.20, s=20, edgecolors="none", zorder=2)

        xm, x25, x75 = np.median(x), np.percentile(x, 25), np.percentile(x, 75)
        ym, y25, y75 = np.median(y), np.percentile(y, 25), np.percentile(y, 75)

        rect = plt.Rectangle(
            (x25, y25),
            max(x75 - x25, 0.012),
            max(y75 - y25, 0.0015),
            facecolor=c,
            alpha=0.16,
            edgecolor=c,
            linewidth=1.0,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.errorbar(
            xm,
            ym,
            xerr=[[xm - x25], [x75 - xm]],
            yerr=[[ym - y25], [y75 - ym]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=1.7,
            capsize=3,
            markersize=7.0,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=SHORT_LABELS[abl],
            zorder=5,
        )

    n_seeds = len(data["integrated"]["time_to_id"])
    ax.set_xscale("log")
    ax.set_xlim(0.08, 6.0)
    ax.set_ylim(-0.002, 0.125)
    ax.set_xlabel("Hidden-Thruster Localization Time (s, log, lower = better)")
    ax.set_ylabel("Post-Fault Formation RMSE (m, lower = better)")
    ax.set_title(f"A. Dual-Control Tradeoff ({n_seeds} Seeds, Shaded IQR)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    # Panel B: Minimum Inter-Agent Clearance (d_min = 0.80 m)
    ax = axes[1]
    rng = np.random.default_rng(0)
    positions = np.arange(len(ABLATION_ORDER))
    clr_lists = [data[abl]["min_clr"] for abl in ABLATION_ORDER]

    bp = ax.boxplot(
        clr_lists,
        positions=positions,
        widths=0.46,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", linewidth=2.0),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
    )
    for idx, abl in enumerate(ABLATION_ORDER):
        c = COLORS[abl]
        bp["boxes"][idx].set_facecolor(c)
        bp["boxes"][idx].set_alpha(0.74)
        bp["boxes"][idx].set_edgecolor(c)
        bp["whiskers"][2 * idx].set_color(c)
        bp["whiskers"][2 * idx + 1].set_color(c)
        bp["caps"][2 * idx].set_color(c)
        bp["caps"][2 * idx + 1].set_color(c)

        y_pts = data[abl]["min_clr"]
        x_pts = positions[idx] + rng.uniform(-0.14, 0.14, size=len(y_pts))
        ax.scatter(x_pts, y_pts, color=c, alpha=0.35, s=15, edgecolors="none", zorder=3)

        viols = int(np.sum(data[abl]["violation"]))
        tag = f"{viols}/{n_seeds}"
        tag_color = "#b91c1c" if viols > 0 else "#047857"
        ax.text(positions[idx], 0.752, tag, ha="center", va="top", fontsize=7.8, fontweight="bold", color=tag_color)

    ax.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.7, zorder=4, label="Safety limit $d_{\\min} = 0.80$ m")
    ax.axhspan(0.70, 0.80, color="#fecaca", alpha=0.28, zorder=1)
    ax.set_xticks(positions)
    ax.set_xticklabels([ABLATION_LABELS[a] for a in ABLATION_ORDER], fontsize=7.6)
    ax.set_ylim(0.70, 1.07)
    ax.set_ylabel("Minimum Inter-Agent Clearance (m)")
    ax.set_title(f"B. Formation Clearance & Violations ({n_seeds} Seeds)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # Panel C: Recovery Rate & Median Localization Time
    ax = axes[2]
    rec_rates = [100.0 * float(np.mean(data[abl]["recovered"])) for abl in ABLATION_ORDER]
    bars = ax.bar(
        positions,
        rec_rates,
        width=0.52,
        color=[COLORS[a] for a in ABLATION_ORDER],
        alpha=0.88,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )
    for bar, val, abl in zip(bars, rec_rates, ABLATION_ORDER):
        med_id = float(np.median(data[abl]["time_to_id"]))
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.0f}%\n({med_id:.2f}s)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#111827",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([ABLATION_LABELS[a] for a in ABLATION_ORDER], fontsize=7.6)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Recovery Rate (% < 0.25 m, 0 violations)")
    ax.set_title("C. Recovery Rate & Median Fault ID Time")

    fig.suptitle(
        f"Agile Cross-Flow Hidden-Thruster Recovery — {n_seeds}-Seed × 6-Arm Benchmark (incl. Classical RLS + Alloc)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = plot_composite()
    print(f"Saved 5-arm composite benchmark chart -> {p}")
