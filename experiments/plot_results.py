"""Generate publication-style composite benchmark figure from 50-seed ablation CSV."""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TRIALS_CSV = RESULTS_DIR / "ablation_trials_50seeds.csv"
OUT_PNG = RESULTS_DIR / "benchmark_composite.png"

ABLATION_ORDER = ["nominal", "passive_adaptive", "active_only", "integrated"]
ABLATION_LABELS = {
    "nominal": "Nominal\n(Fixed + Frozen)",
    "passive_adaptive": "Passive Adaptive\n(Fixed + Causal)",
    "active_only": "Active Only\n(MCTS + Frozen)",
    "integrated": "Integrated (Ours)\n(MCTS + Causal)",
}
SHORT_LABELS = {
    "nominal": "Nominal",
    "passive_adaptive": "Passive Adaptive",
    "active_only": "Active Only",
    "integrated": "Integrated (Ours)",
}
COLORS = {
    "nominal": "#6c757d",          # slate gray
    "passive_adaptive": "#2a9d8f", # teal
    "active_only": "#e76f51",      # coral/orange-red
    "integrated": "#1d4ed8",       # strong cobalt blue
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
            "planner_p95": np.array([float(r["planner_p95_ms"]) for r in rows]),
            "ctrl_p95": np.array([float(r["controller_p95_ms"]) for r in rows]),
        }
    return data


def plot_composite(csv_path: Path = TRIALS_CSV, out_path: Path = OUT_PNG) -> Path:
    data = load_trials(csv_path)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Time-to-ID vs. Post-Fault Formation RMSE (50 seeds + IQR)
    # ------------------------------------------------------------------
    ax = axes[0]
    for abl in ABLATION_ORDER:
        d = data[abl]
        x = d["time_to_id"]
        y = d["form_rmse"]
        c = COLORS[abl]

        # Individual seeds (light scatter)
        ax.scatter(x, y, color=c, alpha=0.22, s=22, edgecolors="none", zorder=2)

        # Median + IQR crossbars
        xm, x25, x75 = np.median(x), np.percentile(x, 25), np.percentile(x, 75)
        ym, y25, y75 = np.median(y), np.percentile(y, 25), np.percentile(y, 75)

        # Shaded IQR box
        rect = plt.Rectangle(
            (x25, y25),
            max(x75 - x25, 0.015),
            max(y75 - y25, 0.002),
            facecolor=c,
            alpha=0.18,
            edgecolor=c,
            linewidth=1.1,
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
            elinewidth=1.8,
            capsize=3,
            markersize=7.5,
            markeredgecolor="white",
            markeredgewidth=1.0,
            label=SHORT_LABELS[abl],
            zorder=5,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.08, 20.0)
    ax.set_ylim(-0.003, 0.145)
    ax.set_xlabel("Time-to-Identification (s, log scale, lower = better)")
    ax.set_ylabel("Post-Fault Formation RMSE (m, lower = better)")
    ax.set_title("A. Dual-Control Tradeoff (50 Seeds, Shaded IQR)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)
    ax.annotate(
        "Fastest ID (0.21 s)\n& tight RMSE (0.034 m)",
        xy=(0.21, 0.034),
        xytext=(0.45, 0.048),
        fontsize=8.2,
        color=COLORS["integrated"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=COLORS["integrated"], lw=1.2),
    )

    # ------------------------------------------------------------------
    # Panel B: Minimum Inter-Agent Clearance (50 seeds, d_min = 0.80 m)
    # ------------------------------------------------------------------
    ax = axes[1]
    rng = np.random.default_rng(0)
    positions = np.arange(len(ABLATION_ORDER))
    clr_lists = [data[abl]["min_clr"] for abl in ABLATION_ORDER]

    bp = ax.boxplot(
        clr_lists,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", linewidth=2.0),
        whiskerprops=dict(linewidth=1.3),
        capprops=dict(linewidth=1.3),
    )
    for idx, abl in enumerate(ABLATION_ORDER):
        c = COLORS[abl]
        bp["boxes"][idx].set_facecolor(c)
        bp["boxes"][idx].set_alpha(0.72)
        bp["boxes"][idx].set_edgecolor(c)
        bp["whiskers"][2 * idx].set_color(c)
        bp["whiskers"][2 * idx + 1].set_color(c)
        bp["caps"][2 * idx].set_color(c)
        bp["caps"][2 * idx + 1].set_color(c)

        # Jittered seed points
        y_pts = data[abl]["min_clr"]
        x_pts = positions[idx] + rng.uniform(-0.14, 0.14, size=len(y_pts))
        ax.scatter(x_pts, y_pts, color=c, alpha=0.38, s=16, edgecolors="none", zorder=3)

        viols = int(np.sum(data[abl]["violation"]))
        tag = f"{viols}/50 viols"
        tag_color = "#b91c1c" if viols > 0 else "#047857"
        ax.text(
            positions[idx],
            0.715,
            tag,
            ha="center",
            va="top",
            fontsize=8.2,
            fontweight="bold",
            color=tag_color,
        )

    ax.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.8, zorder=4, label="Safety limit $d_{\\min} = 0.80$ m")
    ax.axhspan(0.68, 0.80, color="#fecaca", alpha=0.28, zorder=1)
    ax.set_xticks(positions)
    ax.set_xticklabels([ABLATION_LABELS[a] for a in ABLATION_ORDER], fontsize=8.2)
    ax.set_ylim(0.68, 1.07)
    ax.set_ylabel("Minimum Inter-Agent Clearance (m)")
    ax.set_title("B. Formation Safety Clearance (50 Seeds)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    # ------------------------------------------------------------------
    # Panel C: Recovery Rate (%) & Fault Severity Breakdown
    # ------------------------------------------------------------------
    ax = axes[2]
    rec_rates = [100.0 * float(np.mean(data[abl]["recovered"])) for abl in ABLATION_ORDER]
    bars = ax.bar(
        positions,
        rec_rates,
        width=0.55,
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
            f"{val:.0f}%\n({med_id:.2f}s ID)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#111827",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels([ABLATION_LABELS[a] for a in ABLATION_ORDER], fontsize=8.2)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Recovery Rate (% trials < 0.25 m, 0 violations)")
    ax.set_title("C. Recovery Rate & Median Fault ID Time")

    fig.suptitle(
        "Causal Fault Recovery Meets Active Planning — 50-Seed Ablation Benchmark (30%–100% Thruster Loss)",
        fontsize=12.5,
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
    print(f"Saved composite benchmark chart -> {p}")
