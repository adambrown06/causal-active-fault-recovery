"""3-agent formation geometry, smooth reference trajectories, and clearance checks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.dynamics import wrap_angle


@dataclass(frozen=True)
class FormationConfig:
    """Configuration for the 3-agent planar formation and safety clearance."""

    spacing: float = 1.08     # m (nominal inter-agent triangle side length)
    d_min: float = 0.80       # m (minimum safe inter-agent clearance)
    amp_x: float = 2.6        # m (trajectory x-amplitude)
    amp_y: float = 1.6        # m (trajectory y-amplitude)
    freq_x: float = 0.36      # rad/s
    freq_y: float = 0.72      # rad/s (figure-8 Lissajous ratio 2:1)
    track_heading: bool = False  # if False, hold yaw=0 (cleanest thrust-axis observability)

    @property
    def offsets(self) -> np.ndarray:
        """(3, 2) world-frame formation offsets forming an equilateral triangle."""
        L = self.spacing
        R = L / np.sqrt(3.0)
        # Agent 0 at front-right, Agent 1 at rear-left, Agent 2 at rear-right
        # Equilateral triangle of exact side length L
        return np.array(
            [
                [0.0, R],
                [-0.5 * L, -0.5 * R],
                [0.5 * L, -0.5 * R],
            ],
            dtype=np.float64,
        )


def center_reference(t: float, cfg: FormationConfig | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Smooth analytical Lissajous formation-center reference at time t.

    Returns:
        pos: (2,) [px, py]
        vel: (2,) [vx, vy]
        acc: (2,) [ax, ay]
        psi: float target yaw (rad)
        omega: float target yaw rate (rad/s)
        alpha: float target yaw accel (rad/s^2)
    """
    if cfg is None:
        cfg = FormationConfig()

    wx = cfg.freq_x
    wy = cfg.freq_y

    px = cfg.amp_x * np.sin(wx * t)
    py = cfg.amp_y * np.sin(wy * t)

    vx = cfg.amp_x * wx * np.cos(wx * t)
    vy = cfg.amp_y * wy * np.cos(wy * t)

    ax = -cfg.amp_x * (wx**2) * np.sin(wx * t)
    ay = -cfg.amp_y * (wy**2) * np.sin(wy * t)

    if cfg.track_heading:
        psi = float(np.arctan2(vy, vx))
        speed_sq = max(vx * vx + vy * vy, 1e-4)
        omega = float((vx * ay - vy * ax) / speed_sq)
        alpha = 0.0
    else:
        psi = 0.0
        omega = 0.0
        alpha = 0.0

    return (
        np.array([px, py], dtype=np.float64),
        np.array([vx, vy], dtype=np.float64),
        np.array([ax, ay], dtype=np.float64),
        psi,
        omega,
        alpha,
    )


def formation_reference(t: float, cfg: FormationConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (3, 6) target states and (3, 3) feedforward accelerations [ax, ay, alpha] at time t."""
    if cfg is None:
        cfg = FormationConfig()

    pos_c, vel_c, acc_c, psi_c, omega_c, alpha_c = center_reference(t, cfg)
    offsets = cfg.offsets  # (3, 2)

    ref_states = np.zeros((3, 6), dtype=np.float64)
    ref_acc = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        ref_states[i, 0:2] = pos_c + offsets[i]
        ref_states[i, 2] = wrap_angle(psi_c)
        ref_states[i, 3:5] = vel_c
        ref_states[i, 5] = omega_c
        ref_acc[i, 0:2] = acc_c
        ref_acc[i, 2] = alpha_c

    return ref_states, ref_acc


def pairwise_distances(states: np.ndarray) -> np.ndarray:
    """Return the 3 pairwise Euclidean distances [(0,1), (0,2), (1,2)] for (3, 6) states."""
    pos = states[:, 0:2]
    d01 = np.linalg.norm(pos[0] - pos[1])
    d02 = np.linalg.norm(pos[0] - pos[2])
    d12 = np.linalg.norm(pos[1] - pos[2])
    return np.array([d01, d02, d12], dtype=np.float64)


def min_clearance(states: np.ndarray) -> float:
    """Return minimum pairwise inter-agent Euclidean distance (meters)."""
    return float(np.min(pairwise_distances(states)))


def check_clearance_violation(states: np.ndarray, d_min: float = 0.80) -> bool:
    """Return True if any pair of agents is closer than d_min."""
    return min_clearance(states) < d_min
