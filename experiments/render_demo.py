"""Render a 30-second side-by-side split-screen MP4 demo and README preview GIF.

Left panel:  Nominal (Fixed formation + Frozen MLP)
Right panel: Integrated (10 Hz Active Belief MCTS + 50 Hz Causal Layer Adaptation)
Both panels run the exact same seed and 100% single-thruster fault at t_f = 3.0 s.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import imageio.v2 as imageio

from env.faults import EFFECTIVENESS_BINS, FaultSpec
from experiments.runner import EpisodeTrace, run_episode


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_MP4 = RESULTS_DIR / "demo.mp4"
OUT_GIF = RESULTS_DIR / "demo_preview.gif"


def _draw_agent(ax, state: np.ndarray, color: str, label: str, is_faulted: bool = False) -> None:
    px, py, psi = float(state[0]), float(state[1]), float(state[2])
    r = 0.22
    # Heading triangle marker
    pts_body = np.array([[r * 1.2, 0.0], [-r * 0.8, r * 0.75], [-r * 0.8, -r * 0.75]])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s], [s, c]])
    pts_w = pts_body @ rot.T + np.array([px, py])
    poly = plt.Polygon(pts_w, closed=True, facecolor=color, edgecolor="white", linewidth=1.2, zorder=6)
    ax.add_patch(poly)
    if is_faulted:
        ring = Circle((px, py), 0.36, fill=False, edgecolor="#dc2626", linestyle="--", linewidth=1.5, zorder=5)
        ax.add_patch(ring)
    ax.text(px, py + 0.32, label, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=color, zorder=7)


def render_split_screen(
    seed: int = 7,
    out_mp4: Path = OUT_MP4,
    out_gif: Path = OUT_GIF,
    fps: int = 15,
    playback_speed: float = 0.6,
) -> tuple[Path, Path]:
    """Run exact same 100% fault seed for Nominal vs Integrated and render 30s MP4 + preview GIF."""
    fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=3.0, loss_fraction=1.00)
    tr_nom = run_episode("nominal", seed=seed, fault=fault, post_fault_window=15.0, record_trace=True)
    tr_int = run_episode("integrated", seed=seed, fault=fault, post_fault_window=15.0, record_trace=True)
    assert isinstance(tr_nom, EpisodeTrace) and isinstance(tr_int, EpisodeTrace)

    # 18.0 s sim at 0.6x speed -> 30.0 s video at 15 fps = 450 frames
    n_sim = len(tr_nom.times)
    sim_dt = float(tr_nom.times[1] - tr_nom.times[0])
    step_stride = max(1, int(round((playback_speed / fps) / sim_dt)))
    frame_indices = list(range(0, n_sim, step_stride))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    mp4_writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
    )
    gif_frames = []

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)  # 1280 x 720 HD (divisible by 16)
    fig.patch.set_facecolor("#0f172a")

    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[3.3, 1.0],
        hspace=0.28,
        wspace=0.14,
        left=0.05,
        right=0.97,
        top=0.88,
        bottom=0.08,
    )
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_bel_l = fig.add_subplot(gs[1, 0])
    ax_bel_r = fig.add_subplot(gs[1, 1])

    bin_labels = ["100%", "75%", "50%", "25%", "0%\n(True)"]
    agent_colors = ["#ef4444", "#38bdf8", "#a78bfa"]

    for f_i, k in enumerate(frame_indices):
        t = float(tr_nom.times[k])
        fault_on = t >= fault.onset_time

        for ax in (ax_left, ax_right, ax_bel_l, ax_bel_r):
            ax.clear()
            ax.set_facecolor("#1e293b")
            for spine in ax.spines.values():
                spine.set_color("#334155")

        # Global suptitle banner
        status = (
            f"t = {t:5.2f} s  |  FAULT ACTIVE (Agent 1, Thruster 0: 100% Loss)"
            if fault_on
            else f"t = {t:5.2f} s  |  Nominal Formation Flight (Fault at t = {fault.onset_time:.1f} s)"
        )
        fig.suptitle(
            f"Causal Fault Recovery Meets Active Planning   —   {status}",
            color="#f8fafc" if not fault_on else "#fca5a5",
            fontsize=13,
            fontweight="bold",
            y=0.955,
        )

        # Render both arena panels
        for ax, tr, title, accent in [
            (ax_left, tr_nom, "Nominal (Fixed Formation + Frozen MLP)", "#94a3b8"),
            (ax_right, tr_int, "Integrated (10 Hz Active MCTS + 50 Hz Causal MLP)", "#3b82f6"),
        ]:
            # Center camera smoothly on formation reference center
            cx = float(np.mean(tr.ref_states[k, :, 0]))
            cy = float(np.mean(tr.ref_states[k, :, 1]))
            ax.set_xlim(cx - 1.9, cx + 1.9)
            ax.set_ylim(cy - 1.5, cy + 1.5)
            ax.set_aspect("equal")
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.grid(True, color="#334155", alpha=0.45, linestyle="--")

            # Past trail (last 2.5 s)
            k0 = max(0, k - 250)
            for i in range(3):
                ax.plot(
                    tr.states[k0 : k + 1, i, 0],
                    tr.states[k0 : k + 1, i, 1],
                    color=agent_colors[i],
                    alpha=0.45,
                    linewidth=1.6,
                )
                # Reference ghost circle
                rx, ry = tr.ref_states[k, i, 0], tr.ref_states[k, i, 1]
                ax.scatter([rx], [ry], facecolors="none", edgecolors=agent_colors[i], s=55, linewidths=1.1, alpha=0.55)

            # Formation triangle edges
            pts = tr.states[k, :, 0:2]
            clr = float(tr.min_clearances[k])
            edge_col = "#ef4444" if clr < 0.85 else "#475569"
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=edge_col, linestyle=":", linewidth=1.3, zorder=3)

            # Probing target marker for Integrated when probing
            if tr.probing_active[k]:
                px_t, py_t = tr.probing_refs[k, 0], tr.probing_refs[k, 1]
                ax.scatter([px_t], [py_t], marker="*", color="#facc15", s=140, zorder=8)
                ax.text(
                    cx - 1.75,
                    cy + 1.25,
                    "ACTIVE PROBING",
                    color="#0f172a",
                    fontsize=8.5,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#facc15", edgecolor="none"),
                )

            # Draw 3 agents
            _draw_agent(ax, tr.states[k, 0], agent_colors[0], "A1*", is_faulted=fault_on)
            _draw_agent(ax, tr.states[k, 1], agent_colors[1], "A2")
            _draw_agent(ax, tr.states[k, 2], agent_colors[2], "A3")

            # Telemetry HUD box
            err0 = float(tr.tracking_errors[k, 0])
            layer = int(tr.selected_layers[k])
            layer_str = f"Layer {layer + 1}" if layer >= 0 else "Frozen"
            hud = (
                f"A1 Err: {err0:.3f} m\n"
                f"Min Clr: {clr:.2f} m (d_min=0.80)\n"
                f"Adapt: {layer_str}"
            )
            ax.text(
                0.02,
                0.03,
                hud,
                transform=ax.transAxes,
                fontsize=8.5,
                family="monospace",
                color="#f8fafc",
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor=accent, alpha=0.88),
            )
            ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)

        # Render bottom 5-bin Bayes belief bar charts
        for ax_b, tr, accent in [(ax_bel_l, tr_nom, "#94a3b8"), (ax_bel_r, tr_int, "#3b82f6")]:
            b = tr.beliefs[k]
            bar_cols = ["#475569"] * len(EFFECTIVENESS_BINS)
            bar_cols[4] = "#22c55e" if fault_on else "#475569"
            if not fault_on:
                bar_cols[0] = "#38bdf8"
            ax_b.bar(np.arange(len(EFFECTIVENESS_BINS)), b, color=bar_cols, width=0.58)
            ax_b.axhline(0.90, color="#facc15", linestyle="--", linewidth=1.0, alpha=0.8)
            ax_b.set_ylim(0.0, 1.08)
            ax_b.set_xticks(np.arange(len(EFFECTIVENESS_BINS)))
            ax_b.set_xticklabels(bin_labels, color="#cbd5e1", fontsize=8)
            ax_b.tick_params(axis="y", colors="#94a3b8", labelsize=7.5)
            ax_b.set_ylabel("P(η)", color="#cbd5e1", fontsize=8.5)
            id_txt = f"ID: {tr.metrics.time_to_id_s:.2f}s" if (fault_on and (t - fault.onset_time) >= tr.metrics.time_to_id_s and tr.metrics.identified) else "Posterior"
            ax_b.set_title(f"Thruster Effectiveness Belief ({id_txt})", color="#e2e8f0", fontsize=9, pad=4)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        mp4_writer.append_data(buf)

        # Save every 3rd frame (5 fps) resized to 50% for a lightweight README preview GIF
        if f_i % 3 == 0:
            gif_frames.append(buf[::2, ::2, :].copy())

    mp4_writer.close()
    plt.close(fig)

    imageio.mimsave(str(out_gif), gif_frames, fps=5, loop=0)
    print(f"Saved MP4 ({len(frame_indices)/fps:.1f}s, {len(frame_indices)} frames) -> {out_mp4}")
    print(f"Saved GIF ({len(gif_frames)} frames) -> {out_gif}")
    print(f"Nominal   metrics: ID={tr_nom.metrics.time_to_id_s:.2f}s, A1_RMSE={tr_nom.metrics.agent0_rmse_m:.3f}m, MinClr={tr_nom.metrics.min_clearance_m:.2f}m")
    print(f"Integrated metrics: ID={tr_int.metrics.time_to_id_s:.2f}s, A1_RMSE={tr_int.metrics.agent0_rmse_m:.3f}m, MinClr={tr_int.metrics.min_clearance_m:.2f}m")
    return out_mp4, out_gif


if __name__ == "__main__":
    render_split_screen()
