"""Generate two publication-grade architectural figures (300 DPI):

1. results/architecture_overview.png:
   Coupled 4-rate closed-loop architecture (100 Hz Plant, 20 Hz Hidden-Thruster Bayes Filter,
   10 Hz Belief-Space MCTS Planner, 50 Hz Interventional Causal MLP, and lag-free 50 Hz ref sum).
2. results/mechanism_internals.png:
   3-panel deep dive showing how each module works individually and connects to its neighbors.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    fc: str,
    ec: str,
    title_color: str = "#0f172a",
    badge: str | None = None,
    badge_fc: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=2.0,
        zorder=3,
    )
    ax.add_patch(patch)

    if badge:
        bw = 0.072
        bh = 0.044
        b_patch = FancyBboxPatch(
            (x + w - bw - 0.012, y + h - bh - 0.014),
            bw,
            bh,
            boxstyle="round,pad=0.005,rounding_size=0.014",
            facecolor=badge_fc or ec,
            edgecolor="none",
            zorder=4,
        )
        ax.add_patch(b_patch)
        ax.text(
            x + w - bw / 2 - 0.012,
            y + h - bh / 2 - 0.014,
            badge,
            ha="center",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color="white",
            zorder=5,
        )

    ax.text(
        x + 0.022,
        y + h - 0.038,
        title,
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=title_color,
        zorder=5,
    )
    body = "\n".join(lines)
    ax.text(
        x + 0.022,
        y + h - 0.095,
        body,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#334155",
        linespacing=1.42,
        zorder=5,
    )


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    ls: str = "-",
    lw: float = 2.0,
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=p2,
        xytext=p1,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.65,head_width=0.38",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=6,
    )


def draw_architecture_overview(out_path: Path = RESULTS_DIR / "architecture_overview.png") -> Path:
    fig, ax = plt.subplots(figsize=(13.5, 7.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title
    ax.text(
        0.50,
        0.965,
        "Coupled Multi-Rate Architecture: Active Fault Probing + Interventional Causal Control",
        ha="center",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.50,
        0.922,
        "Outer 10 Hz belief-space MCTS actively localizes hidden thruster faults while inner 50 Hz single-layer causal adaptation stabilizes the vehicle",
        ha="center",
        va="top",
        fontsize=9.5,
        color="#475569",
    )

    # Outer Loop Box (Top Left): 10 Hz Active MCTS
    _box(
        ax,
        x=0.04,
        y=0.55,
        w=0.38,
        h=0.29,
        title="Chance-Constrained MCTS Planner",
        lines=[
            "• Shallow tree search (depth 3, 48 rollouts, UCB1)",
            "• 0.30 s horizon filter: prunes P_viol(a) > 0.05",
            "• Reward: Thruster + Mode ΔH(b) − Track − Barrier",
            "• Dual-control gate: stops once P(T*) ≥ 0.92",
            "• Runtime: 52.6–59.6 ms p95  (budget: 100 ms)",
        ],
        fc="#eff6ff",
        ec="#2563eb",
        badge="10 Hz",
    )

    # Top Right: 20 Hz Hidden-Thruster Bayes Filter
    _box(
        ax,
        x=0.56,
        y=0.55,
        w=0.40,
        h=0.29,
        title="Hidden-Thruster Fault Belief Filter",
        lines=[
            "• Tracks 13 joint modes: [Nom] + [T0..T3 × 3 levels]",
            "• Never told which thruster failed (unknown T0..T3)",
            "• Parallel RK4 velocity prediction per mode",
            "• Conditioned on ACTUAL u(t) (immune to adaptation)",
            "• Emits b(k), E[η|b], and localized thruster T*",
        ],
        fc="#f5f3ff",
        ec="#7c3aed",
        badge="20 Hz",
    )

    # Live 50 Hz Reference Summing Junction (Middle Left)
    junc = Circle((0.23, 0.445), 0.026, facecolor="#f8fafc", edgecolor="#2563eb", linewidth=2.0, zorder=5)
    ax.add_patch(junc)
    ax.text(0.23, 0.445, "+", ha="center", va="center", fontsize=14, fontweight="bold", color="#2563eb", zorder=6)

    # Live 50 Hz Nominal Trajectory pill feeding into junction
    nom_pill = FancyBboxPatch(
        (0.015, 0.415),
        0.15,
        0.06,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor="#f1f5f9",
        edgecolor="#64748b",
        linewidth=1.4,
        zorder=4,
    )
    ax.add_patch(nom_pill)
    ax.text(0.09, 0.445, "Live 50 Hz Ref\nx_ref(t), a_ref(t)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#334155", zorder=5)

    # Bottom Left: 50 Hz Causal Neural Control
    _box(
        ax,
        x=0.04,
        y=0.08,
        w=0.38,
        h=0.29,
        title="Bounded-Layer Adaptive MLP",
        lines=[
            "• 3-layer MLP (13 → 32 → 32 → 4), body-frame features",
            "• Pluggable layer selector (5 strategies benchmarked)",
            "• Composite sliding-surface + belief wrench deficit",
            "• L2 weight-decay damping + L2-ball + ±6 N clip",
            "• Runtime: 0.70 ms p95  (budget: 20 ms)",
        ],
        fc="#ecfdf5",
        ec="#059669",
        badge="50 Hz",
    )

    # Bottom Right: 100 Hz Plant
    _box(
        ax,
        x=0.56,
        y=0.08,
        w=0.40,
        h=0.29,
        title="3-Agent Planar Formation Plant",
        lines=[
            "• 3-DOF rigid body [x, y, ψ, vx, vy, ω] (RK4)",
            "• 4-thruster X-rig (full rank-3 even at 100% loss)",
            "• Hard inter-agent safety clearance d_min = 0.80 m",
            "• Sudden hidden single-thruster fault (30%–100%)",
            "• Noisy pose & velocity observations y(t)",
        ],
        fc="#fff7ed",
        ec="#ea580c",
        badge="100 Hz",
    )

    # ---- Connecting Arrows & Crisp Labels ----
    # 1. Belief Filter -> Active MCTS: b(k)
    _arrow(ax, (0.56, 0.72), (0.42, 0.72), color="#7c3aed", lw=2.2)
    ax.text(0.49, 0.745, "13-mode belief b(k)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#6d28d9")

    # 2. Active MCTS -> Summing Junction: [dx, dy, dpsi] offset only
    _arrow(ax, (0.23, 0.535), (0.23, 0.472), color="#2563eb", lw=2.2)
    ax.text(0.255, 0.503, "probing offset\n[Δx, Δy, Δψ] (lag-free)", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8")

    # 3. Live 50 Hz Ref -> Summing Junction
    _arrow(ax, (0.165, 0.445), (0.203, 0.445), color="#475569", lw=1.8)

    # 4. Summing Junction -> Causal Neural Controller
    _arrow(ax, (0.23, 0.418), (0.23, 0.37), color="#2563eb", lw=2.2)
    ax.text(0.255, 0.396, "live ref + offset", ha="left", va="center", fontsize=8.0, color="#1d4ed8")

    # 5. Belief Filter -> Causal Neural Controller (diagonal): E[eta|b], T*
    _arrow(ax, (0.555, 0.57), (0.432, 0.34), color="#7c3aed", lw=2.0, ls="--")
    ax.text(
        0.488,
        0.475,
        "E[η | b], conf,\nlocalized T*",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#6d28d9",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#ddd6fe"),
        zorder=7,
    )

    # 6. Causal Neural Controller -> Plant: u(t)
    _arrow(ax, (0.435, 0.22), (0.545, 0.22), color="#059669", lw=2.4)
    ax.text(0.49, 0.242, "thruster cmd u(t)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#047857")

    # 7. Causal Neural Controller -> Belief Filter (dashed diagonal): actual u(t)
    _arrow(ax, (0.435, 0.28), (0.562, 0.535), color="#059669", lw=1.6, ls=":")
    ax.text(
        0.525,
        0.365,
        "actual u(t)",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#a7f3d0"),
        zorder=7,
    )

    # 8. Plant -> Belief Filter: noisy y(t)
    _arrow(ax, (0.76, 0.37), (0.76, 0.55), color="#ea580c", lw=2.2)
    ax.text(0.775, 0.46, "noisy obs y(t)\n[x, y, ψ, vx, vy, ω]", ha="left", va="center", fontsize=8.4, fontweight="bold", color="#c2410c")

    # 9. Plant -> Causal Neural Controller (bottom feedback loop): state & residual e(t)
    ax.plot([0.76, 0.76, 0.23, 0.23], [0.08, 0.028, 0.028, 0.072], color="#475569", lw=1.8, ls="--", zorder=4)
    _arrow(ax, (0.23, 0.04), (0.23, 0.08), color="#475569", lw=1.8)
    ax.text(
        0.495,
        0.028,
        "closed-loop state feedback y(t) & tracking residual e(t)",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cbd5e1"),
        zorder=7,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def draw_mechanism_internals(out_path: Path = RESULTS_DIR / "mechanism_internals.png") -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Inside Each Module: How the Detective, Strategist, and Adaptive Pilot Work Individually",
        fontsize=13.0,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    # ================================================================
    # Panel 1: 20 Hz Detective (13-Mode Hidden-Thruster Bayes Filter)
    # ================================================================
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.89, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#faf5ff", edgecolor="#7c3aed", lw=1.8))
    ax.text(0.50, 0.875, "1. The Detective (20 Hz Bayes Filter)", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#5b21b6")

    steps_1 = [
        (0.70, "13 Hidden-Thruster Hypotheses", "Mode 0: Nominal [1, 1, 1, 1]\nModes 1–12: T0..T3 × {65%, 35%, 0%}"),
        (0.49, "Parallel RK4 Velocity Prediction", "Given prev state + ACTUAL u(t),\npredict [vx, vy, ω] for all 13 modes"),
        (0.28, "Gaussian Likelihood Update", "Compare predicted vs. observed vel.\nMarkov stay_prob=0.96 allows abrupt faults"),
        (0.08, "Outputs to Teammates", "b(k) → MCTS  |  E[η|b], T* → Causal NN"),
    ]
    for idx, (y0, hdr, txt) in enumerate(steps_1):
        ax.add_patch(FancyBboxPatch((0.08, y0), 0.84, 0.145, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="white", edgecolor="#c4b5fd", lw=1.3))
        ax.text(0.11, y0 + 0.115, hdr, ha="left", va="top", fontsize=8.8, fontweight="bold", color="#4c1d95")
        ax.text(0.11, y0 + 0.068, txt, ha="left", va="top", fontsize=7.9, color="#334155", linespacing=1.3)
        if idx < len(steps_1) - 1:
            _arrow(ax, (0.50, y0), (0.50, steps_1[idx + 1][0] + 0.148), color="#7c3aed", lw=1.8)

    # ================================================================
    # Panel 2: 10 Hz Strategist (Belief-Space MCTS + Clearance Barrier)
    # ================================================================
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.89, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#eff6ff", edgecolor="#2563eb", lw=1.8))
    ax.text(0.50, 0.875, "2. The Strategist (10 Hz Active MCTS)", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#1e40af")

    # Mini MCTS tree illustration at top
    root = (0.50, 0.77)
    children = [(0.20, 0.61, "Hold\n(0,0,0)", "#94a3b8"), (0.50, 0.61, "Yaw Probe\n(0,0,+0.52)", "#2563eb"), (0.80, 0.61, "Diag / Evade\n(±0.22, ±0.30)", "#64748b")]
    ax.add_patch(Circle(root, 0.042, facecolor="#1d4ed8", edgecolor="white", lw=1.5, zorder=5))
    ax.text(root[0], root[1], "b(k)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)
    for cx, cy, lbl, col in children:
        _arrow(ax, (root[0], root[1] - 0.042), (cx, cy + 0.042), color=col, lw=1.8)
        ax.add_patch(FancyBboxPatch((cx - 0.125, cy - 0.048), 0.25, 0.088, boxstyle="round,pad=0.005,rounding_size=0.015", facecolor="white", edgecolor=col, lw=1.5, zorder=4))
        ax.text(cx, cy - 0.004, lbl, ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0f172a", zorder=5)

    steps_2 = [
        (0.35, "48 Rollouts × Depth 3 (52.6–59.6 ms)", "Sample latent mode m ~ b(k), roll forward\nRK2 physics, marginalized thruster + mode ΔH"),
        (0.19, "0.30 s Horizon Chance Filter", "Hard-prunes root actions with P_viol(a) > 0.05\nacross all 3 steps (d_safe = 0.83 m, 3σ buf)"),
        (0.06, "Smart Gating → Lag-Free Output", "Outputs ONLY offset [Δx, Δy, Δψ];\nauto-disables probing once P(T*) ≥ 0.92"),
    ]
    _arrow(ax, (0.50, 0.56), (0.50, 0.495), color="#2563eb", lw=1.8)
    for idx, (y0, hdr, txt) in enumerate(steps_2):
        h_box = 0.125 if idx < 2 else 0.105
        ax.add_patch(FancyBboxPatch((0.08, y0), 0.84, h_box, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="white", edgecolor="#93c5fd", lw=1.3))
        ax.text(0.11, y0 + h_box - 0.018, hdr, ha="left", va="top", fontsize=8.6, fontweight="bold", color="#1e3a8a")
        ax.text(0.11, y0 + h_box - 0.056, txt, ha="left", va="top", fontsize=7.7, color="#334155", linespacing=1.28)
        if idx < len(steps_2) - 1:
            _arrow(ax, (0.50, y0), (0.50, steps_2[idx + 1][0] + (0.128 if idx == 0 else 0.108)), color="#2563eb", lw=1.6)

    # ================================================================
    # Panel 3: 50 Hz Adaptive Pilot (Interventional Causal Neural Layer)
    # ================================================================
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.03), 0.96, 0.89, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor="#ecfdf5", edgecolor="#059669", lw=1.8))
    ax.text(0.50, 0.875, "3. The Adaptive Pilot (50 Hz Causal MLP)", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#065f46")

    # Mini 3-layer MLP diagram at top
    layer_x = [0.14, 0.38, 0.62, 0.86]
    layer_lbls = ["13-D\nFeatures", "Layer 1\n(32, tanh)", "Layer 2\n(32, tanh)", "Layer 3\n(4 thrust)"]
    layer_cols = ["#64748b", "#059669", "#94a3b8", "#059669"]
    layer_fcs = ["#f1f5f9", "#d1fae5", "#f8fafc", "#d1fae5"]
    for i, (lx, ll, lc, lfc) in enumerate(zip(layer_x, layer_lbls, layer_cols, layer_fcs)):
        ax.add_patch(FancyBboxPatch((lx - 0.095, 0.635), 0.19, 0.155, boxstyle="round,pad=0.005,rounding_size=0.018", facecolor=lfc, edgecolor=lc, lw=1.8, zorder=4))
        ax.text(lx, 0.712, ll, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f172a", zorder=5)
        if i < 3:
            _arrow(ax, (lx + 0.095, 0.712), (layer_x[i + 1] - 0.095, 0.712), color="#475569", lw=1.5)
    ax.text(0.50, 0.595, "Pluggable single-layer selector (offline perturbation, grad-norm, last-layer)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#047857")

    steps_3 = [
        (0.39, "Composite Fault-Recovery Loss", "Sliding tracking residual + belief-weighted\nwrench deficit via B_eff = B · diag(E[η|b])"),
        (0.22, "L2-Damped Single-Layer Update", "dW = −lr·(∇W + σ·(W−W_nom)) on selected layer;\nL2-ball projection around nominal anchor"),
        (0.06, "Safe Real-Time Actuation (0.70 ms)", "Clipped to ±6 N; 4-thruster X-rig stays\nfull rank-3 even under 100% single loss"),
    ]
    _arrow(ax, (0.50, 0.57), (0.50, 0.525), color="#059669", lw=1.8)
    for idx, (y0, hdr, txt) in enumerate(steps_3):
        h_box = 0.13 if idx < 2 else 0.115
        ax.add_patch(FancyBboxPatch((0.08, y0), 0.84, h_box, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor="white", edgecolor="#6ee7b7", lw=1.3))
        ax.text(0.11, y0 + h_box - 0.018, hdr, ha="left", va="top", fontsize=8.6, fontweight="bold", color="#065f46")
        ax.text(0.11, y0 + h_box - 0.056, txt, ha="left", va="top", fontsize=7.7, color="#334155", linespacing=1.28)
        if idx < len(steps_3) - 1:
            _arrow(ax, (0.50, y0), (0.50, steps_3[idx + 1][0] + (0.133 if idx == 0 else 0.118)), color="#059669", lw=1.6)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p1 = draw_architecture_overview()
    p2 = draw_mechanism_internals()
    print(f"Saved architecture overview -> {p1}")
    print(f"Saved mechanism internals   -> {p2}")
