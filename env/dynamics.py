"""Planar (2D + yaw) rigid-body dynamics for a 4-thruster free-flyer agent.

State per agent: x = [px, py, psi, vx, vy, omega] in R^6
Control per agent: u = [u0, u1, u2, u3] in [-u_max, u_max]^4

Thruster layout (X-configuration, redundant full-rank even at 100% single-thruster loss):
  T0 at (+r, +r), dir (-s, +s) -> body wrench [-s, +s, +sqrt(2)*r]
  T1 at (-r, +r), dir (+s, +s) -> body wrench [+s, +s, -sqrt(2)*r]
  T2 at (-r, -r), dir (-s, +s) -> body wrench [-s, +s, -sqrt(2)*r]
  T3 at (+r, -r), dir (+s, +s) -> body wrench [+s, +s, +sqrt(2)*r]
where s = sqrt(2) / 2. Removing any single column leaves a rank-3 matrix.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AgentParams:
    """Physical parameters for a planar 3-DOF (x, y, yaw) free-flyer."""

    mass: float = 2.0        # kg
    inertia: float = 0.08    # kg * m^2
    arm: float = 0.25        # m (half-side of square thruster mount)
    u_max: float = 6.0       # N per thruster (bidirectional)
    drag_lin: float = 0.20   # N * s / m
    drag_ang: float = 0.05   # N * m * s / rad
    disturbance_x: float = -1.25  # N steady external wind/orbital-drag force (world x)
    disturbance_y: float = 1.25   # N steady external wind/orbital-drag force (world y)

    @property
    def allocation_matrix(self) -> np.ndarray:
        """3x4 matrix mapping thruster forces u -> body wrench [Fx_b, Fy_b, tau]."""
        return thruster_allocation_matrix(self.arm)

    @property
    def allocation_pinv(self) -> np.ndarray:
        """4x3 Moore-Penrose pseudoinverse of the nominal allocation matrix."""
        return np.linalg.pinv(self.allocation_matrix)


def thruster_allocation_matrix(arm: float = 0.25) -> np.ndarray:
    """Return 3x4 body-frame thruster allocation matrix B."""
    s = np.sqrt(0.5)
    t = np.sqrt(2.0) * arm
    return np.array(
        [
            [-s, s, -s, s],
            [s, s, s, s],
            [t, -t, -t, t],
        ],
        dtype=np.float64,
    )


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) in radians to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def saturate_thrust(u: np.ndarray, u_max: float) -> np.ndarray:
    """Clip thruster commands to [-u_max, u_max]."""
    return np.clip(u, -u_max, u_max)


def body_to_world_force(fx_b: np.ndarray, fy_b: np.ndarray, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate body-frame forces into world frame given yaw psi."""
    c = np.cos(psi)
    s = np.sin(psi)
    fx_w = c * fx_b - s * fy_b
    fy_w = s * fx_b + c * fy_b
    return fx_w, fy_w


def world_to_body_vec(vx_w: np.ndarray, vy_w: np.ndarray, psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate world-frame 2D vector into body frame given yaw psi."""
    c = np.cos(psi)
    s = np.sin(psi)
    vx_b = c * vx_w + s * vy_w
    vy_b = -s * vx_w + c * vy_w
    return vx_b, vy_b


def dynamics_rhs(
    state: np.ndarray,
    u: np.ndarray,
    effectiveness: np.ndarray,
    params: AgentParams | None = None,
    alloc_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized continuous-time rigid-body RHS dx/dt = f(x, u, eta).

    Args:
        state: (..., 6) array [px, py, psi, vx, vy, omega].
        u: (..., 4) commanded thruster forces.
        effectiveness: (..., 4) multiplicative thruster effectiveness in [0, 1].
        params: AgentParams instance.
        alloc_matrix: Optional precomputed 3x4 allocation matrix.

    Returns:
        dstate: (..., 6) time derivative of state.
    """
    if params is None:
        params = AgentParams()
    B = params.allocation_matrix if alloc_matrix is None else alloc_matrix

    u_eff = saturate_thrust(u, params.u_max) * effectiveness
    # Body wrench: (..., 3)
    wrench = np.einsum("ij,...j->...i", B, u_eff)
    fx_b = wrench[..., 0]
    fy_b = wrench[..., 1]
    tau = wrench[..., 2]

    psi = state[..., 2]
    vx = state[..., 3]
    vy = state[..., 4]
    omega = state[..., 5]

    fx_w, fy_w = body_to_world_force(fx_b, fy_b, psi)

    ax = (fx_w + params.disturbance_x - params.drag_lin * vx) / params.mass
    ay = (fy_w + params.disturbance_y - params.drag_lin * vy) / params.mass
    alpha = (tau - params.drag_ang * omega) / params.inertia

    return np.stack([vx, vy, omega, ax, ay, alpha], axis=-1)


def rk4_step(
    state: np.ndarray,
    u: np.ndarray,
    effectiveness: np.ndarray,
    dt: float,
    params: AgentParams | None = None,
    alloc_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Fourth-order Runge-Kutta integration step (vectorized)."""
    if params is None:
        params = AgentParams()
    B = params.allocation_matrix if alloc_matrix is None else alloc_matrix

    k1 = dynamics_rhs(state, u, effectiveness, params, B)
    k2 = dynamics_rhs(state + 0.5 * dt * k1, u, effectiveness, params, B)
    k3 = dynamics_rhs(state + 0.5 * dt * k2, u, effectiveness, params, B)
    k4 = dynamics_rhs(state + dt * k3, u, effectiveness, params, B)

    next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    next_state = next_state.copy()
    next_state[..., 2] = wrap_angle(next_state[..., 2])
    return next_state
