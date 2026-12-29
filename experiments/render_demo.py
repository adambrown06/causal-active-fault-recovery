"""Render a 20-second 3-panel HD highlight reel comparing all three key ablations on Seed 11.

Seed 11 is drawn directly from results/ablation_trials_50seeds.csv (90.7% loss at t_f = 3.50 s):
  - Left:   Nominal (Fixed formation + Frozen MLP)      -> 4.05 s ID, 0.174 m RMSE, 0.82 m clr
  - Center: Active Only (MCTS + Frozen MLP)             -> 0.35 s ID, 0.202 m RMSE, 0.77 m BREACH
  - Right:  Integrated (MCTS + Causal Layer Adaptation) -> 0.35 s ID, 0.049 m RMSE, 1.01 m safe
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import imageio.v2 as imageio

from env.faults import EFFECTIVENESS_BINS
from experiments.runner import EpisodeTrace, run_episode, sample_seed_fault


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_MP4 = RESULTS_DIR / "demo.mp4"
OUT_GIF = RESULTS_DIR / "demo_preview.gif"


def _draw_agent(ax, state: np.ndarray, color: str, label: str, is_faulted: bool = False) -> None:
    px, py, psi = float(state[0]), float(state[1]), float(state[2])
    r = 0.21
    pts_body = np.array([[r * 1.25, 0.0], [-r * 0.85, r * 0.78], [-r * 0.85, -r * 0.78]])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, -s], [s, c]])
    pts_w = pts_body @ rot.T + np.array([px, py])
    poly = plt.Polygon(pts_w, closed=True, facecolor=color, edgecolor="white", linewidth=1.1, zorder=6)
    ax.add_patch(poly)
    if is_faulted:
        ring = Circle((px, py), 0.34, fill=False, edgecolor="#ef4444", linestyle="--", linewidth=1.5, zorder=5)
        ax.add_patch(ring)
    ax.text(px, py + 0.30, label, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=color, zorder=7)


def render_three_panel(
    seed: int = 11,
    t_start: float = 2.0,
    t_end: float = 11.0,
    out_mp4: Path = OUT_MP4,
    out_gif: Path = OUT_GIF,
    fps: int = 15,
    playback_speed: float = 0.45,
) -> tuple[Path, Path]:
    """Render 3-panel highlight reel (Nominal | Active Only | Integrated) from the exact same CSV seed."""
    fault = sample_seed_fault(seed)
    tr_nom = run_episode("nominal", seed=seed, fault=fault, post_fault_window=15.0, record_trace=True)
    tr_act = run_episode("active_only", seed=seed, fault=fault, post_fault_window=15.0, record_trace=True)
    tr_int = run_episode("integrated", seed=seed, fault=fault, post_fault_window=15.0, record_trace=True)
    assert isinstance(tr_nom, EpisodeTrace) and isinstance(tr_act, EpisodeTrace) and isinstance(tr_int, EpisodeTrace)

    times = tr_nom.times
    sim_dt = float(times[1] - times[0])
    k_start = int(np.searchsorted(times, t_start))
    k_end = min(len(times) - 1, int(np.searchsorted(times, t_end)))
    step_stride = max(1, int(round((playback_speed / fps) / sim_dt)))
    frame_indices = list(range(k_start, k_end + 1, step_stride))

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    mp4_writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
    )
    gif_frames: list[np.ndarray] = []

    fig = plt.figure(figsize=(14.4, 7.2), dpi=100)  # 1440 x 720 HD (both divisible by 16)
    fig.patch.set_facecolor("#0f172a")

    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[3.25, 1.05],
        hspace=0.28,
        wspace=0.11,
        left=0.035,
        right=0.98,
        top=0.865,
        bottom=0.08,
    )
    ax_arenas = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax_bels = [fig.add_subplot(gs[1, i]) for i in range(3)]

    panels = [
        (tr_nom, "Nominal\n(Fixed + Frozen MLP)", "#94a3b8"),
        (tr_act, "Active Only\n(MCTS + Frozen MLP)", "#f97316"),
        (tr_int, "Integrated (Ours)\n(MCTS + Causal NN Layer)", "#3b82f6"),
    ]
    bin_labels = ["100%", "75%", "50%", "25%", "0%"]
    true_bin = fault.true_bin_index
    bin_labels[true_bin] = f"{bin_labels[true_bin]}\n(True)"
    agent_colors = ["#ef4444", "#38bdf8", "#a78bfa"]

    # Track whether a violation has occurred up to frame k for each panel
    loss_pct = fault.loss_fraction * 100.0
    breach_seen = [False, False, False]

    for f_i, k in enumerate(frame_indices):
        t = float(times[k])
        fault_on = t >= fault.onset_time

        status = (
            f"t = {t:5.2f} s  |  FAULT ACTIVE — Agent 1, Thruster 0: {loss_pct:.1f}% Loss (Seed {seed}, {playback_speed:.2f}× slow-mo)"
            if fault_on
            else f"t = {t:5.2f} s  |  Nominal Formation Flight (Fault hits at t = {fault.onset_time:.2f} s | Seed {seed})"
        )
        fig.suptitle(
            f"Causal Fault Recovery Meets Active Planning   —   {status}",
            color="#f8fafc" if not fault_on else "#fca5a5",
            fontsize=12.5,
            fontweight="bold",
            y=0.955,
        )

        for p_idx, (tr, title, accent) in enumerate(panels):
            ax = ax_arenas[p_idx]
            ax_b = ax_bels[p_idx]
            ax.clear()
            ax_b.clear()
            ax.set_facecolor("#1e293b")
            ax_b.set_facecolor("#1e293b")
            for spine in ax.spines.values():
                spine.set_color("#334155")
            for spine in ax_b.spines.values():
                spine.set_color("#334155")

            # Smooth camera centered on formation reference
            cx = float(np.mean(tr.ref_states[k, :, 0]))
            cy = float(np.mean(tr.ref_states[k, :, 1]))
            ax.set_xlim(cx - 1.55, cx + 1.55)
            ax.set_ylim(cy - 1.35, cy + 1.35)
            ax.set_aspect("equal")
            ax.tick_params(colors="#94a3b8", labelsize=7.5)
            ax.grid(True, color="#334155", alpha=0.45, linestyle="--")

            # Past trail (last 2.0 s)
            k0 = max(0, k - 200)
            for i in range(3):
                ax.plot(
                    tr.states[k0 : k + 1, i, 0],
                    tr.states[k0 : k + 1, i, 1],
                    color=agent_colors[i],
                    alpha=0.42,
                    linewidth=1.5,
                )
                rx, ry = tr.ref_states[k, i, 0], tr.ref_states[k, i, 1]
                ax.scatter([rx], [ry], facecolors="none", edgecolors=agent_colors[i], s=50, linewidths=1.0, alpha=0.55)

            # Formation triangle edges
            pts = tr.states[k, :, 0:2]
            clr = float(tr.min_clearances[k])
            is_breach = clr < 0.80
            if is_breach:
                breach_seen[p_idx] = True
            edge_col = "#ef4444" if is_breach else ("#f59e0b" if clr < 0.86 else "#475569")
            edge_lw = 2.4 if is_breach else 1.2
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                ax.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]], color=edge_col, linestyle=":" if not is_breach else "-", linewidth=edge_lw, zorder=3)

            # Active probing marker
            if tr.probing_active[k]:
                px_t, py_t = tr.probing_refs[k, 0], tr.probing_refs[k, 1]
                ax.scatter([px_t], [py_t], marker="*", color="#facc15", s=130, zorder=8)
                ax.text(
                    0.03,
                    0.95,
                    "ACTIVE PROBING",
                    transform=ax.transAxes,
                    color="#0f172a",
                    fontsize=7.8,
                    fontweight="bold",
                    va="top",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#facc15", edgecolor="none"),
                )

            # Safety breach banner
            if is_breach or breach_seen[p_idx]:
                banner_txt = f"BREACH: {clr:.2f} m < 0.80 m" if is_breach else f"VIOLATED (min {tr.metrics.min_clearance_m:.2f} m)"
                ax.text(
                    0.97,
                    0.95,
                    banner_txt,
                    transform=ax.transAxes,
                    color="white",
                    fontsize=7.8,
                    fontweight="bold",
                    va="top",
                    ha="right",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#dc2626", edgecolor="none"),
                )

            # Draw 3 agents
            _draw_agent(ax, tr.states[k, 0], agent_colors[0], "A1*", is_faulted=fault_on)
            _draw_agent(ax, tr.states[k, 1], agent_colors[1], "A2")
            _draw_agent(ax, tr.states[k, 2], agent_colors[2], "A3")

            # Telemetry HUD
            err0 = float(tr.tracking_errors[k, 0])
            layer = int(tr.selected_layers[k])
            layer_str = f"Layer {layer + 1}" if layer >= 0 else "Frozen"
            hud = (
                f"A1 Err:  {err0:.3f} m\n"
                f"Min Clr: {clr:.2f} m (d_min=0.80)\n"
                f"Adapt:   {layer_str}"
            )
            ax.text(
                0.025,
                0.03,
                hud,
                transform=ax.transAxes,
                fontsize=7.9,
                family="monospace",
                color="#f8fafc",
                va="bottom",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor=accent, alpha=0.88),
            )
            ax.set_title(title, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=6)

            # Bottom 5-bin Bayes posterior bar chart
            b = tr.beliefs[k]
            bar_cols = ["#475569"] * len(EFFECTIVENESS_BINS)
            if fault_on:
                bar_cols[true_bin] = "#22c55e"
            else:
                bar_cols[0] = "#38bdf8"
            ax_b.bar(np.arange(len(EFFECTIVENESS_BINS)), b, color=bar_cols, width=0.58)
            ax_b.axhline(0.90, color="#facc15", linestyle="--", linewidth=1.0, alpha=0.85)
            ax_b.set_ylim(0.0, 1.08)
            ax_b.set_xticks(np.arange(len(EFFECTIVENESS_BINS)))
            ax_b.set_xticklabels(bin_labels, color="#cbd5e1", fontsize=7.6)
            ax_b.tick_params(axis="y", colors="#94a3b8", labelsize=7.2)
            if p_idx == 0:
                ax_b.set_ylabel("P(η)", color="#cbd5e1", fontsize=8.5)

            id_done = fault_on and tr.metrics.identified and (t - fault.onset_time) >= tr.metrics.time_to_id_s
            id_txt = f"ID'd in {tr.metrics.time_to_id_s:.2f}s" if id_done else ("Identifying..." if fault_on else "Nominal")
            id_col = "#4ade80" if id_done else "#e2e8f0"
            ax_b.set_title(f"5-Bin Fault Belief — {id_txt}", color=id_col, fontsize=8.8, fontweight="bold", pad=4)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        mp4_writer.append_data(buf)

        # Save every 3rd frame (5 fps) at half resolution for lightweight README preview GIF
        if f_i % 3 == 0:
            gif_frames.append(buf[::2, ::2, :].copy())

    mp4_writer.close()
    plt.close(fig)

    imageio.mimsave(str(out_gif), gif_frames, fps=5, loop=0)
    print(f"Saved MP4 ({len(frame_indices)/fps:.1f}s, {len(frame_indices)} frames) -> {out_mp4}")
    print(f"Saved GIF ({len(gif_frames)} frames) -> {out_gif}")
    for name, tr in [("Nominal", tr_nom), ("Active Only", tr_act), ("Integrated", tr_int)]:
        m = tr.metrics
        print(f"{name:<12}: ID={m.time_to_id_s:.2f}s | A1_RMSE={m.agent0_rmse_m:.3f}m | MinClr={m.min_clearance_m:.2f}m | Viol={m.clearance_violation}")
    return out_mp4, out_gif


if __name__ == "__main__":
    render_three_panel()
