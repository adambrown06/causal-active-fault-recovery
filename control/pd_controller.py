"""Analytic body-frame PD + feedforward baseline controller and feature extractor."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.dynamics import AgentParams, saturate_thrust, world_to_body_vec, wrap_angle


@dataclass(frozen=True)
class PDGains:
    """Proportional-derivative tracking gains for a single planar agent."""

    kp_pos: float = 2.2
    kd_pos: float = 2.6
    kp_yaw: float = 2.5
    kd_yaw: float = 0.9


def extract_body_features(
    state: np.ndarray,
    ref_state: np.ndarray,
    ref_acc: np.ndarray | None = None,
) -> np.ndarray:
    """Compute body-frame 13-D control features (tracking errors, body velocity/accel, heading).

    Args:
        state: (..., 6) [px, py, psi, vx, vy, omega]
        ref_state: (..., 6) reference state
        ref_acc: (..., 3) optional feedforward [ax, ay, alpha]

    Returns:
        features: (..., 13) array:
            [ep_bx, ep_by, ev_bx, ev_by, e_psi, e_omega, v_bx, v_by, a_bx, a_by, omega, cos(psi), sin(psi)]
    """
    psi = state[..., 2]
    ep_w = ref_state[..., 0:2] - state[..., 0:2]
    ev_w = ref_state[..., 3:5] - state[..., 3:5]

    ep_bx, ep_by = world_to_body_vec(ep_w[..., 0], ep_w[..., 1], psi)
    ev_bx, ev_by = world_to_body_vec(ev_w[..., 0], ev_w[..., 1], psi)
    v_bx, v_by = world_to_body_vec(state[..., 3], state[..., 4], psi)

    if ref_acc is None:
        a_bx = np.zeros_like(psi)
        a_by = np.zeros_like(psi)
    else:
        a_bx, a_by = world_to_body_vec(ref_acc[..., 0], ref_acc[..., 1], psi)

    e_psi = wrap_angle(ref_state[..., 2] - psi)
    e_omega = ref_state[..., 5] - state[..., 5]
    omega = state[..., 5]

    return np.stack(
        [ep_bx, ep_by, ev_bx, ev_by, e_psi, e_omega, v_bx, v_by, a_bx, a_by, omega, np.cos(psi), np.sin(psi)],
        axis=-1,
    )


class PDController:
    """Nominal PD + drag/accel feedforward controller with pseudoinverse thrust allocation."""

    def __init__(
        self,
        params: AgentParams | None = None,
        gains: PDGains | None = None,
    ) -> None:
        self.params = params or AgentParams()
        self.gains = gains or PDGains()
        self.B_pinv = self.params.allocation_pinv

    def desired_wrench(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute desired body-frame wrench [Fx_b, Fy_b, tau] for single or batched agents."""
        feats = extract_body_features(state, ref_state, ref_acc)
        ep_bx, ep_by = feats[..., 0], feats[..., 1]
        ev_bx, ev_by = feats[..., 2], feats[..., 3]
        e_psi, e_omega = feats[..., 4], feats[..., 5]
        v_bx, v_by = feats[..., 6], feats[..., 7]
        a_bx, a_by = feats[..., 8], feats[..., 9]
        omega = feats[..., 10]
        alpha_ref = np.zeros_like(omega) if ref_acc is None else ref_acc[..., 2]

        g = self.gains
        p = self.params

        # Include nominal external disturbance compensation in feedforward wrench
        psi = state[..., 2]
        dx_b, dy_b = world_to_body_vec(
            np.full_like(psi, p.disturbance_x),
            np.full_like(psi, p.disturbance_y),
            psi,
        )
        fx_b = p.mass * (a_bx + g.kp_pos * ep_bx + g.kd_pos * ev_bx) + p.drag_lin * v_bx - dx_b
        fy_b = p.mass * (a_by + g.kp_pos * ep_by + g.kd_pos * ev_by) + p.drag_lin * v_by - dy_b
        tau = p.inertia * (alpha_ref + g.kp_yaw * e_psi + g.kd_yaw * e_omega) + p.drag_ang * omega
        return np.stack([fx_b, fy_b, tau], axis=-1)

    def compute_action(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute thruster commands u in (..., 4) for single or batched agents."""
        wrench = self.desired_wrench(state, ref_state, ref_acc)
        u = np.einsum("ij,...j->...i", self.B_pinv, wrench)
        return saturate_thrust(u, self.params.u_max)
