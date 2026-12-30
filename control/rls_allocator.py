"""Classical baseline: Online Recursive Least Squares (RLS) + Control Allocation.

Because every single-thruster failure on the 4-thruster X-configuration leaves
rank(B * diag(theta)) == 3 and rigid-body accelerations are linear in the thruster
effectiveness vector theta in [0, 1]^4:

    w_meas = B @ diag(u) @ theta = Phi(u) @ theta

this module provides the textbook model-based adaptive baseline:
  1. 20 Hz multi-output RLS with exponential forgetting factor lambda estimating
     theta_hat in [0, 1]^4 from noisy velocity finite differences.
  2. 50 Hz damped Moore-Penrose pseudoinverse control allocation:
         B_eff = B @ diag(theta_hat)
         u = B_eff^T @ (B_eff @ B_eff^T + eps * I_3)^{-1} @ w_des
     using the exact same PD desired wrench as `PDController`.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from control.pd_controller import PDController, PDGains
from env.dynamics import AgentParams, saturate_thrust, world_to_body_vec


@dataclass(frozen=True)
class RLSAllocatorConfig:
    """Hyperparameters for online RLS thruster-effectiveness estimation + allocation."""

    dt_est: float = 0.05          # 20 Hz estimation cadence (matches Bayes filter)
    forgetting: float = 0.92      # Exponential forgetting factor lambda in (0, 1)
    init_cov: float = 0.25        # Initial P_0 = init_cov * I_4
    max_cov_diag: float = 2.0     # Covariance windup guard when excitation is low
    meas_std_force: float = 0.65  # N std on finite-differenced body force measurement
    meas_std_torque: float = 0.14 # N*m std on finite-differenced yaw torque measurement
    alloc_damping: float = 1e-4   # Tikhonov damping for pseudoinverse allocation


class RLSControlAllocator:
    """Online RLS effectiveness estimator paired with re-allocated PD control."""

    def __init__(
        self,
        params: AgentParams | None = None,
        gains: PDGains | None = None,
        cfg: RLSAllocatorConfig | None = None,
    ) -> None:
        self.params = params or AgentParams()
        self.cfg = cfg or RLSAllocatorConfig()
        self.pd = PDController(params=self.params, gains=gains)
        self.B = self.params.allocation_matrix
        self.R = np.diag(
            [
                self.cfg.meas_std_force**2,
                self.cfg.meas_std_force**2,
                self.cfg.meas_std_torque**2,
            ]
        )
        self.reset()

    def reset(self) -> None:
        self.theta_hat = np.ones(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * self.cfg.init_cov
        self._prev_obs: np.ndarray | None = None

    def update_estimate(self, obs: np.ndarray, u_avg: np.ndarray) -> np.ndarray:
        """20 Hz RLS update of thruster effectiveness theta_hat in [0, 1]^4."""
        if self._prev_obs is None:
            self._prev_obs = obs.copy()
            return self.theta_hat.copy()

        p = self.params
        dt = self.cfg.dt_est
        prev = self._prev_obs
        self._prev_obs = obs.copy()

        # Finite-difference acceleration in world frame, rotated to midpoint body frame
        ax_w = (obs[3] - prev[3]) / dt
        ay_w = (obs[4] - prev[4]) / dt
        alpha = (obs[5] - prev[5]) / dt

        # Midpoint heading and velocity
        psi_mid = float(prev[2] + 0.5 * ((obs[2] - prev[2] + np.pi) % (2.0 * np.pi) - np.pi))
        vx_mid = 0.5 * (obs[3] + prev[3])
        vy_mid = 0.5 * (obs[4] + prev[4])
        omega_mid = 0.5 * (obs[5] + prev[5])

        ax_b, ay_b = world_to_body_vec(ax_w, ay_w, psi_mid)
        vx_b, vy_b = world_to_body_vec(vx_mid, vy_mid, psi_mid)
        dx_b, dy_b = world_to_body_vec(p.disturbance_x, p.disturbance_y, psi_mid)

        # Measured body wrench attributed to thrusters: y = B @ diag(u) @ theta
        y = np.array(
            [
                p.mass * ax_b + p.drag_lin * vx_b - dx_b,
                p.mass * ay_b + p.drag_lin * vy_b - dy_b,
                p.inertia * alpha + p.drag_ang * omega_mid,
            ],
            dtype=np.float64,
        )

        # Regressor Phi = B @ diag(u_avg) in R^{3x4}
        Phi = self.B * u_avg[None, :]
        lam = self.cfg.forgetting

        # Multi-output RLS with forgetting factor
        S = lam * self.R + Phi @ self.P @ Phi.T
        K = self.P @ Phi.T @ np.linalg.inv(S)
        innovation = y - Phi @ self.theta_hat
        self.theta_hat = np.clip(self.theta_hat + K @ innovation, 0.0, 1.0)

        # Covariance update with Joseph-like symmetry + windup cap
        I4 = np.eye(4, dtype=np.float64)
        P_new = (I4 - K @ Phi) @ self.P / lam
        P_new = 0.5 * (P_new + P_new.T)
        diag = np.diag(P_new)
        if np.any(diag > self.cfg.max_cov_diag):
            scale = np.minimum(1.0, np.sqrt(self.cfg.max_cov_diag / np.maximum(diag, 1e-12)))
            P_new = (P_new * scale[:, None]) * scale[None, :]
        self.P = P_new

        return self.theta_hat.copy()

    def compute_action(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
    ) -> np.ndarray:
        """50 Hz re-allocated PD control using current RLS effectiveness estimate."""
        w_des = self.pd.desired_wrench(state, ref_state, ref_acc)
        B_eff = self.B * self.theta_hat[None, :]
        gram = B_eff @ B_eff.T + self.cfg.alloc_damping * np.eye(3, dtype=np.float64)
        u = B_eff.T @ np.linalg.solve(gram, w_des)
        return saturate_thrust(u, self.params.u_max)
