"""10 Hz s-FEAST-style chance-constrained belief-space MCTS planner & random-probing baseline.

Reference: Ragan, Riviere, Hadaegh, & Chung (2024), "Online Tree-based Planning for Active
Spacecraft Fault Estimation and Collision Avoidance" (Science Robotics, s-FEAST).

Key s-FEAST mechanisms implemented cleanly for real-time laptop execution (< 70 ms p95):
  1. Probabilistic chance-constraint filtering across all 13 hidden-thruster hypotheses:
     P_viol(a) = sum_m b_m * I(d_min(x_next^(m), neighbors) < d_safe) <= risk_budget.
     Actions violating the chance constraint are hard-pruned before UCB1 selection (with
     minimum-risk fallback if all actions violate), rather than trading safety for info gain.
  2. Marginalized thruster-localization information gain: rewards expected entropy reduction
     on the 5-way thruster posterior [Nom, T0, T1, T2, T3] plus 13-mode posterior.
  3. Lag-free output: emits ONLY probing offset [dx, dy, dpsi] added onto live 50 Hz ref.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from control.pd_controller import PDController
from env.dynamics import AgentParams, wrap_angle
from env.faults import FAULT_HYPOTHESES, N_HYPOTHESES, thruster_posteriors
from planner.belief_filter import BeliefFilterConfig, belief_entropy, build_transition_matrix


@dataclass(frozen=True)
class MCTSConfig:
    """Configuration for s-FEAST-style chance-constrained belief-space MCTS (10 Hz)."""

    dt_plan: float = 0.10             # 10 Hz planning step (s)
    depth: int = 3                    # Lookahead depth (0.30 s, keeps p95 well under 100 ms)
    n_rollouts: int = 48              # MCTS simulations per planning step (keeps p95 < 75 ms)
    ucb_c: float = 1.15               # UCB1 exploration constant
    discount: float = 0.92            # Horizon discount factor

    # Reward weights (among chance-constraint-feasible actions)
    w_info_gain: float = 10.0         # Expected thruster + mode entropy reduction weight
    w_track_pos: float = 1.8          # Penalty on deviation from nominal formation position
    w_track_yaw: float = 0.35         # Penalty on yaw deviation from nominal heading
    w_clearance: float = 40.0         # Soft clearance barrier weight inside d_margin

    # s-FEAST probabilistic safety chance constraint
    d_min: float = 0.80               # Hard safety clearance threshold (m)
    pos_uncertainty_buf: float = 0.03 # 3-sigma sensor uncertainty buffer (3 * 0.01 m)
    d_margin: float = 0.96            # Soft barrier & early-exit clearance distance (m)
    risk_budget: float = 0.05         # Max allowed belief-weighted violation probability (95% safe)

    # Dual-control gating guardrails
    wake_entropy: float = 0.35        # Wake probing when 5-way thruster entropy exceeds this
    wake_pos_err: float = 0.06        # Wake probing if tracking error indicates an unmodeled fault
    spike_pos_err: float = 0.45       # Dampen probing weight during large transient error spikes
    confident_prob: float = 0.92      # Stop probing once thruster localization reaches >= 0.92


# 9 discrete probing primitives: [dx_ref, dy_ref, dpsi_ref] covering all 4 thruster axes
PROBING_PRIMITIVES = np.array(
    [
        [0.00, 0.00, 0.00],    # 0: Nominal hold
        [0.00, 0.00, 0.52],    # 1: Positive yaw probe (separates {T0,T3} vs {T1,T2})
        [0.00, 0.00, -0.52],   # 2: Negative yaw probe
        [-0.22, 0.22, 0.30],   # 3: NW diagonal + yaw (excites T0/T2 axis)
        [0.22, -0.22, -0.30],  # 4: SE diagonal + yaw
        [0.22, 0.22, 0.30],    # 5: NE diagonal + yaw (excites T1/T3 axis)
        [-0.22, -0.22, -0.30], # 6: SW diagonal + yaw
        [0.00, 0.36, 0.00],    # 7: North clearance evasion
        [0.00, -0.36, 0.00],   # 8: South clearance evasion
    ],
    dtype=np.float64,
)


@dataclass
class _MCTSNode:
    visits: int = 0
    total_value: float = 0.0
    children: dict[int, "_MCTSNode"] = field(default_factory=dict)

    @property
    def q_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0


@dataclass
class PlanResult:
    """Output of a single 10 Hz planning step."""

    action_idx: int
    probing_offset: np.ndarray        # (3,) [dx, dy, dpsi] to add onto live 50 Hz ref
    expected_info_gain: float
    probing_active: bool
    violation_prob: float = 0.0       # Belief-weighted clearance violation probability of chosen action
    n_pruned_actions: int = 0         # Number of root actions pruned by the 0.30 s chance filter


def apply_probing_offset(nom_ref: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Apply a [dx, dy, dpsi] probing offset onto a live 6-D reference state."""
    ref = nom_ref.copy()
    ref[0] += float(offset[0])
    ref[1] += float(offset[1])
    ref[2] = wrap_angle(float(ref[2]) + float(offset[2]))
    return ref


def _should_probe(
    agent_state: np.ndarray,
    nom_ref_0: np.ndarray,
    neighbor_states: np.ndarray,
    belief: np.ndarray,
    cfg: MCTSConfig,
) -> tuple[bool, bool, float]:
    """Shared dual-control gating logic for Active MCTS and Random Probing."""
    marg = thruster_posteriors(belief)
    max_marg = float(np.max(marg))
    nom_prob = float(marg[0])
    thr_ent = float(belief_entropy(marg))

    pos_err = float(np.linalg.norm(agent_state[0:2] - nom_ref_0[0:2]))
    min_d = float(
        np.min(np.linalg.norm(neighbor_states[:, 0:2] - agent_state[None, 0:2], axis=1))
    )

    fault_localized = (max_marg >= cfg.confident_prob) and (nom_prob < 0.5)
    healthy_nominal = (nom_prob >= cfg.confident_prob) and (pos_err <= cfg.wake_pos_err)

    if (fault_localized or healthy_nominal) and min_d >= cfg.d_margin:
        return True, False, pos_err

    need_probe = (not fault_localized) and (
        (thr_ent > cfg.wake_entropy) or (pos_err > cfg.wake_pos_err)
    )
    return False, need_probe, pos_err


class RandomProbingPlanner:
    """Fair baseline: uses identical primitives and dual-control gating, but picks probes randomly."""

    def __init__(
        self,
        agent_idx: int = 0,
        mcts_cfg: MCTSConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.agent_idx = agent_idx
        self.cfg = mcts_cfg or MCTSConfig()
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def plan(
        self,
        states: np.ndarray,
        belief: np.ndarray,
        ref_states_horizon: np.ndarray,
        ref_acc_horizon: np.ndarray,
    ) -> PlanResult:
        del ref_acc_horizon
        agent_state = states[self.agent_idx]
        nom_ref_0 = ref_states_horizon[0, self.agent_idx]
        neighbor_idxs = [i for i in range(states.shape[0]) if i != self.agent_idx]

        early_exit, need_probe, _ = _should_probe(
            agent_state, nom_ref_0, states[neighbor_idxs], belief, self.cfg
        )
        if early_exit or not need_probe:
            return PlanResult(
                action_idx=0,
                probing_offset=PROBING_PRIMITIVES[0].copy(),
                expected_info_gain=0.0,
                probing_active=False,
            )

        action_idx = int(self.rng.integers(1, 7))
        return PlanResult(
            action_idx=action_idx,
            probing_offset=PROBING_PRIMITIVES[action_idx].copy(),
            expected_info_gain=0.0,
            probing_active=True,
        )


class ActiveMCTSPlanner:
    """s-FEAST-style chance-constrained belief-space MCTS planner for hidden-thruster fault ID."""

    def __init__(
        self,
        agent_idx: int = 0,
        params: AgentParams | None = None,
        mcts_cfg: MCTSConfig | None = None,
        belief_cfg: BeliefFilterConfig | None = None,
        hypotheses: np.ndarray = FAULT_HYPOTHESES,
        seed: int = 0,
    ) -> None:
        self.agent_idx = agent_idx
        self.params = params or AgentParams()
        self.alloc_matrix = self.params.allocation_matrix
        self.cfg = mcts_cfg or MCTSConfig()
        self.belief_cfg = belief_cfg or BeliefFilterConfig()
        self.hypotheses = np.asarray(hypotheses, dtype=np.float64)
        self.n_modes = len(self.hypotheses)
        self.n_actions = len(PROBING_PRIMITIVES)
        self.transition_matrix = build_transition_matrix(self.n_modes, self.belief_cfg.stay_prob)

        proxy = PDController(params=self.params)
        self._B = self.alloc_matrix
        self._B_pinv = self.params.allocation_pinv
        self._inv_mass = 1.0 / self.params.mass
        self._inv_inertia = 1.0 / self.params.inertia
        self._drag_lin = self.params.drag_lin
        self._drag_ang = self.params.drag_ang
        self._dist_x = self.params.disturbance_x
        self._dist_y = self.params.disturbance_y
        self._u_max = self.params.u_max
        self._kp_pos = proxy.gains.kp_pos
        self._kd_pos = proxy.gains.kd_pos
        self._kp_yaw = proxy.gains.kp_yaw
        self._kd_yaw = proxy.gains.kd_yaw
        self._inv_v_var = 1.0 / (self.belief_cfg.vel_sigma**2)
        self._inv_w_var = 1.0 / (self.belief_cfg.omega_sigma**2)
        self._min_prob = self.belief_cfg.min_prob
        self._d_safe = self.cfg.d_min + self.cfg.pos_uncertainty_buf
        # Precomputed (13, 5) matrix collapsing 13-mode belief -> [Nom, T0, T1, T2, T3] in 1 dot op
        m2t = np.zeros((self.n_modes, 5), dtype=np.float64)
        m2t[0, 0] = 1.0
        for t_i in range(4):
            m2t[1 + 3 * t_i : 1 + 3 * (t_i + 1), t_i + 1] = 1.0
        self._mode_to_thr = m2t
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def _predict_13_modes(
        self,
        state: np.ndarray,
        action_idx: int,
        nom_ref: np.ndarray,
        nom_acc: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized RK2 propagation across all 13 hypotheses -> (px, py, psi, vx, vy, omega)."""
        off = PROBING_PRIMITIVES[action_idx]
        px, py, psi, vx, vy, omega = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
            float(state[4]),
            float(state[5]),
        )
        rx = float(nom_ref[0]) + float(off[0])
        ry = float(nom_ref[1]) + float(off[1])
        rpsi = ((float(nom_ref[2]) + float(off[2]) + np.pi) % (2.0 * np.pi)) - np.pi
        rvx, rvy, romega = float(nom_ref[3]), float(nom_ref[4]), float(nom_ref[5])

        c_psi = np.cos(psi)
        s_psi = np.sin(psi)

        epx = rx - px
        epy = ry - py
        evx = rvx - vx
        evy = rvy - vy
        ep_bx = c_psi * epx + s_psi * epy
        ep_by = -s_psi * epx + c_psi * epy
        ev_bx = c_psi * evx + s_psi * evy
        ev_by = -s_psi * evx + c_psi * evy
        v_bx = c_psi * vx + s_psi * vy
        v_by = -s_psi * vx + c_psi * vy
        ax_r, ay_r, al_r = float(nom_acc[0]), float(nom_acc[1]), float(nom_acc[2])
        a_bx = c_psi * ax_r + s_psi * ay_r
        a_by = -s_psi * ax_r + c_psi * ay_r
        e_psi = ((rpsi - psi + np.pi) % (2.0 * np.pi)) - np.pi
        e_omega = romega - omega

        dx_b = c_psi * self._dist_x + s_psi * self._dist_y
        dy_b = -s_psi * self._dist_x + c_psi * self._dist_y
        m = self.params.mass
        iz = self.params.inertia
        fx_b_des = m * (a_bx + self._kp_pos * ep_bx + self._kd_pos * ev_bx) + self._drag_lin * v_bx - dx_b
        fy_b_des = m * (a_by + self._kp_pos * ep_by + self._kd_pos * ev_by) + self._drag_lin * v_by - dy_b
        tau_des = iz * (al_r + self._kp_yaw * e_psi + self._kd_yaw * e_omega) + self._drag_ang * omega

        bp = self._B_pinv
        um = self._u_max
        u_cmd = np.array(
            [
                max(-um, min(um, bp[0, 0] * fx_b_des + bp[0, 1] * fy_b_des + bp[0, 2] * tau_des)),
                max(-um, min(um, bp[1, 0] * fx_b_des + bp[1, 1] * fy_b_des + bp[1, 2] * tau_des)),
                max(-um, min(um, bp[2, 0] * fx_b_des + bp[2, 1] * fy_b_des + bp[2, 2] * tau_des)),
                max(-um, min(um, bp[3, 0] * fx_b_des + bp[3, 1] * fy_b_des + bp[3, 2] * tau_des)),
            ],
            dtype=np.float64,
        )

        dt = self.cfg.dt_plan
        half_dt = 0.5 * dt
        wrench = (self.hypotheses * u_cmd[None, :]) @ self._B.T  # (13, 3)
        fx_b, fy_b, tau = wrench[:, 0], wrench[:, 1], wrench[:, 2]

        ax1 = (c_psi * fx_b - s_psi * fy_b + self._dist_x - self._drag_lin * vx) * self._inv_mass
        ay1 = (s_psi * fx_b + c_psi * fy_b + self._dist_y - self._drag_lin * vy) * self._inv_mass
        al1 = (tau - self._drag_ang * omega) * self._inv_inertia

        psi_m = psi + half_dt * omega
        vx_m = vx + half_dt * ax1
        vy_m = vy + half_dt * ay1
        om_m = omega + half_dt * al1

        cm = np.cos(psi_m)
        sm = np.sin(psi_m)
        ax2 = (cm * fx_b - sm * fy_b + self._dist_x - self._drag_lin * vx_m) * self._inv_mass
        ay2 = (sm * fx_b + cm * fy_b + self._dist_y - self._drag_lin * vy_m) * self._inv_mass
        al2 = (tau - self._drag_ang * om_m) * self._inv_inertia

        px_next = px + dt * vx_m
        py_next = py + dt * vy_m
        psi_next = ((psi + dt * om_m + np.pi) % (2.0 * np.pi)) - np.pi
        vx_next = vx + dt * ax2
        vy_next = vy + dt * ay2
        om_next = omega + dt * al2
        return px_next, py_next, psi_next, vx_next, vy_next, om_next

    def _action_horizon_violation_prob(
        self,
        state: np.ndarray,
        belief: np.ndarray,
        action_idx: int,
        ref_states_horizon: np.ndarray,
        ref_acc_horizon: np.ndarray,
        neighbor_traj: np.ndarray,
    ) -> float:
        """Multi-step (full 0.30 s horizon) belief-weighted clearance-violation probability P_viol(a).

        Propagates all 13 fault hypotheses across d = 0..depth-1 under candidate root action
        `action_idx` and returns the probability mass of hypotheses that violate d_safe at ANY
        step along the lookahead horizon (fixes 0.10 s single-step myopia).
        """
        states_13 = np.repeat(state[None, :], self.n_modes, axis=0)  # (13, 6)
        violated_any = np.zeros(self.n_modes, dtype=bool)
        off = PROBING_PRIMITIVES[action_idx]
        dt = self.cfg.dt_plan
        half_dt = 0.5 * dt
        bp = self._B_pinv
        um = self._u_max
        m = self.params.mass
        iz = self.params.inertia

        for d in range(self.cfg.depth):
            nom_ref = ref_states_horizon[d, self.agent_idx]
            nom_acc = ref_acc_horizon[d, self.agent_idx]
            # Hold probing offset on step 0, then return to nominal tracking on steps 1..depth-1
            rx = float(nom_ref[0]) + (float(off[0]) if d == 0 else 0.0)
            ry = float(nom_ref[1]) + (float(off[1]) if d == 0 else 0.0)
            rpsi = ((float(nom_ref[2]) + (float(off[2]) if d == 0 else 0.0) + np.pi) % (2.0 * np.pi)) - np.pi
            rvx, rvy, romega = float(nom_ref[3]), float(nom_ref[4]), float(nom_ref[5])
            ax_r, ay_r, al_r = float(nom_acc[0]), float(nom_acc[1]), float(nom_acc[2])

            px, py, psi = states_13[:, 0], states_13[:, 1], states_13[:, 2]
            vx, vy, omega = states_13[:, 3], states_13[:, 4], states_13[:, 5]
            c_psi, s_psi = np.cos(psi), np.sin(psi)

            epx, epy = rx - px, ry - py
            evx, evy = rvx - vx, rvy - vy
            ep_bx = c_psi * epx + s_psi * epy
            ep_by = -s_psi * epx + c_psi * epy
            ev_bx = c_psi * evx + s_psi * evy
            ev_by = -s_psi * evx + c_psi * evy
            v_bx = c_psi * vx + s_psi * vy
            v_by = -s_psi * vx + c_psi * vy
            a_bx = c_psi * ax_r + s_psi * ay_r
            a_by = -s_psi * ax_r + c_psi * ay_r
            e_psi = ((rpsi - psi + np.pi) % (2.0 * np.pi)) - np.pi
            e_omega = romega - omega
            dx_b = c_psi * self._dist_x + s_psi * self._dist_y
            dy_b = -s_psi * self._dist_x + c_psi * self._dist_y

            fx_des = m * (a_bx + self._kp_pos * ep_bx + self._kd_pos * ev_bx) + self._drag_lin * v_bx - dx_b
            fy_des = m * (a_by + self._kp_pos * ep_by + self._kd_pos * ev_by) + self._drag_lin * v_by - dy_b
            tau_des = iz * (al_r + self._kp_yaw * e_psi + self._kd_yaw * e_omega) + self._drag_ang * omega

            wrench_des = np.stack([fx_des, fy_des, tau_des], axis=-1)  # (13, 3)
            u_cmd = np.clip(wrench_des @ bp.T, -um, um)                # (13, 4)
            wrench = (self.hypotheses * u_cmd) @ self._B.T             # (13, 3)
            fx_b, fy_b, tau = wrench[:, 0], wrench[:, 1], wrench[:, 2]

            ax1 = (c_psi * fx_b - s_psi * fy_b + self._dist_x - self._drag_lin * vx) * self._inv_mass
            ay1 = (s_psi * fx_b + c_psi * fy_b + self._dist_y - self._drag_lin * vy) * self._inv_mass
            al1 = (tau - self._drag_ang * omega) * self._inv_inertia

            psi_m = psi + half_dt * omega
            vx_m = vx + half_dt * ax1
            vy_m = vy + half_dt * ay1
            om_m = omega + half_dt * al1
            cm, sm = np.cos(psi_m), np.sin(psi_m)
            ax2 = (cm * fx_b - sm * fy_b + self._dist_x - self._drag_lin * vx_m) * self._inv_mass
            ay2 = (sm * fx_b + cm * fy_b + self._dist_y - self._drag_lin * vy_m) * self._inv_mass
            al2 = (tau - self._drag_ang * om_m) * self._inv_inertia

            states_13[:, 0] = px + dt * vx_m
            states_13[:, 1] = py + dt * vy_m
            states_13[:, 2] = ((psi + dt * om_m + np.pi) % (2.0 * np.pi)) - np.pi
            states_13[:, 3] = vx + dt * ax2
            states_13[:, 4] = vy + dt * ay2
            states_13[:, 5] = omega + dt * al2

            nb = neighbor_traj[d]
            dx0 = float(nb[0, 0]) - states_13[:, 0]
            dy0 = float(nb[0, 1]) - states_13[:, 1]
            dx1 = float(nb[1, 0]) - states_13[:, 0]
            dy1 = float(nb[1, 1]) - states_13[:, 1]
            min_d = np.sqrt(np.minimum(dx0 * dx0 + dy0 * dy0, dx1 * dx1 + dy1 * dy1))
            violated_any |= (min_d < self._d_safe)

        return float(np.dot(belief, violated_any.astype(np.float64)))

    def _simulate_step(
        self,
        state: np.ndarray,
        belief: np.ndarray,
        action_idx: int,
        nom_ref: np.ndarray,
        nom_acc: np.ndarray,
        neighbor_pos: np.ndarray,
        true_mode: int,
        w_ig_eff: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Fast inlined dt_plan belief-state rollout step across all 13 hypotheses."""
        px_n, py_n, psi_n, vx_next, vy_next, om_next = self._predict_13_modes(
            state, action_idx, nom_ref, nom_acc
        )

        tm = true_mode
        px_next = float(px_n[tm])
        py_next = float(py_n[tm])
        psi_next = float(psi_n[tm])
        next_state = np.array(
            [px_next, py_next, psi_next, float(vx_next[tm]), float(vy_next[tm]), float(om_next[tm])],
            dtype=np.float64,
        )

        # 13-mode Bayes update
        b_pred = belief @ self.transition_matrix
        dvx = float(vx_next[tm]) - vx_next
        dvy = float(vy_next[tm]) - vy_next
        dom = float(om_next[tm]) - om_next
        log_lik = -0.5 * ((dvx * dvx + dvy * dvy) * self._inv_v_var + (dom * dom) * self._inv_w_var)
        log_lik -= float(np.max(log_lik))
        unnorm = b_pred * np.exp(log_lik)
        s_unnorm = float(np.sum(unnorm))
        next_belief = unnorm / s_unnorm if s_unnorm > 1e-15 else b_pred
        next_belief = np.maximum(next_belief, self._min_prob)
        next_belief /= float(np.sum(next_belief))

        # Information gain: combine 5-way thruster-localization entropy drop + 13-mode entropy drop
        m_before = belief @ self._mode_to_thr
        m_after = next_belief @ self._mode_to_thr
        ht_before = -float(np.sum(m_before * np.log(np.maximum(m_before, 1e-12))))
        ht_after = -float(np.sum(m_after * np.log(np.maximum(m_after, 1e-12))))
        hm_before = -float(np.sum(belief * np.log(np.maximum(belief, 1e-12))))
        hm_after = -float(np.sum(next_belief * np.log(np.maximum(next_belief, 1e-12))))
        info_gain = max(0.0, ht_before - ht_after) + 0.5 * max(0.0, hm_before - hm_after)

        # Tracking cost
        dpx = px_next - float(nom_ref[0])
        dpy = py_next - float(nom_ref[1])
        pos_err_sq = dpx * dpx + dpy * dpy
        dyaw = ((psi_next - float(nom_ref[2]) + np.pi) % (2.0 * np.pi)) - np.pi
        yaw_err_sq = dyaw * dyaw

        # Belief-weighted chance-constraint penalty + soft clearance barrier
        dx0 = float(neighbor_pos[0, 0]) - px_n
        dy0 = float(neighbor_pos[0, 1]) - py_n
        dx1 = float(neighbor_pos[1, 0]) - px_n
        dy1 = float(neighbor_pos[1, 1]) - py_n
        min_d_all = np.sqrt(np.minimum(dx0 * dx0 + dy0 * dy0, dx1 * dx1 + dy1 * dy1))
        p_viol = float(np.dot(belief, (min_d_all < self._d_safe).astype(np.float64)))
        d = float(min_d_all[tm])

        clr_pen = 0.0
        if d < self.cfg.d_margin:
            clr_pen += self.cfg.w_clearance * ((self.cfg.d_margin - d) ** 2)
        if p_viol > self.cfg.risk_budget:
            clr_pen += 250.0 * (p_viol - self.cfg.risk_budget + 0.15)

        reward = (
            w_ig_eff * info_gain
            - self.cfg.w_track_pos * pos_err_sq
            - self.cfg.w_track_yaw * yaw_err_sq
            - clr_pen
        )
        return next_state, next_belief, reward, info_gain

    def plan(
        self,
        states: np.ndarray,
        belief: np.ndarray,
        ref_states_horizon: np.ndarray,
        ref_acc_horizon: np.ndarray,
    ) -> PlanResult:
        """Run s-FEAST chance-constrained belief-space MCTS and return probing OFFSET."""
        agent_state = states[self.agent_idx]
        nom_ref_0 = ref_states_horizon[0, self.agent_idx]
        neighbor_idxs = [i for i in range(states.shape[0]) if i != self.agent_idx]

        early_exit, need_probe, pos_err = _should_probe(
            agent_state, nom_ref_0, states[neighbor_idxs], belief, self.cfg
        )
        if early_exit:
            return PlanResult(
                action_idx=0,
                probing_offset=PROBING_PRIMITIVES[0].copy(),
                expected_info_gain=0.0,
                probing_active=False,
                violation_prob=0.0,
            )

        if not need_probe:
            w_ig_eff = 0.0
        else:
            spike_scale = float(np.clip(1.0 - max(0.0, pos_err - 0.25) / self.cfg.spike_pos_err, 0.25, 1.0))
            w_ig_eff = self.cfg.w_info_gain * spike_scale

        neighbor_traj = np.zeros((self.cfg.depth, len(neighbor_idxs), 2), dtype=np.float64)
        for d in range(self.cfg.depth):
            t_ahead = (d + 1) * self.cfg.dt_plan
            neighbor_traj[d] = states[neighbor_idxs, 0:2] + states[neighbor_idxs, 3:5] * t_ahead

        # Multi-step (0.30 s horizon) chance-constraint filter: prune actions with P_viol(a) > risk_budget
        root_p_viol = np.array(
            [
                self._action_horizon_violation_prob(
                    agent_state,
                    belief,
                    a,
                    ref_states_horizon,
                    ref_acc_horizon,
                    neighbor_traj,
                )
                for a in range(self.n_actions)
            ],
            dtype=np.float64,
        )
        safe_root_actions = [a for a in range(self.n_actions) if root_p_viol[a] <= self.cfg.risk_budget]
        n_pruned = self.n_actions - len(safe_root_actions)
        if not safe_root_actions:
            # Fallback: pick the minimum-risk action(s) if all actions exceed the risk budget
            min_r = float(np.min(root_p_viol))
            safe_root_actions = [a for a in range(self.n_actions) if root_p_viol[a] <= min_r + 1e-6]
            n_pruned = self.n_actions - len(safe_root_actions)

        root = _MCTSNode()
        root_ig_sum = np.zeros(self.n_actions, dtype=np.float64)
        root_ig_cnt = np.zeros(self.n_actions, dtype=np.int32)

        for _ in range(self.cfg.n_rollouts):
            true_mode = int(self.rng.choice(self.n_modes, p=belief))
            curr_state = agent_state.copy()
            curr_belief = belief.copy()
            node = root
            path: list[_MCTSNode] = [root]
            rewards: list[float] = []
            first_action = -1
            first_ig = 0.0

            for d in range(self.cfg.depth):
                avail = safe_root_actions if d == 0 else list(range(self.n_actions))
                untried = [a for a in avail if a not in node.children]
                if untried:
                    action = untried[0]
                    node.children[action] = _MCTSNode()
                else:
                    log_n = np.log(node.visits + 1.0)
                    best_score = -1e18
                    action = avail[0]
                    for a in avail:
                        child = node.children[a]
                        score = child.q_value + self.cfg.ucb_c * np.sqrt(log_n / (child.visits + 1e-9))
                        if score > best_score:
                            best_score = score
                            action = a

                curr_state, curr_belief, rew, ig = self._simulate_step(
                    state=curr_state,
                    belief=curr_belief,
                    action_idx=action,
                    nom_ref=ref_states_horizon[d, self.agent_idx],
                    nom_acc=ref_acc_horizon[d, self.agent_idx],
                    neighbor_pos=neighbor_traj[d],
                    true_mode=true_mode,
                    w_ig_eff=w_ig_eff,
                )
                if d == 0:
                    first_action = action
                    first_ig = ig

                rewards.append(rew)
                node = node.children[action]
                path.append(node)

            G = 0.0
            for idx in range(len(rewards) - 1, -1, -1):
                G = rewards[idx] + self.cfg.discount * G
                path[idx + 1].visits += 1
                path[idx + 1].total_value += G
            root.visits += 1
            root.total_value += G

            if first_action >= 0:
                root_ig_sum[first_action] += first_ig
                root_ig_cnt[first_action] += 1

        best_action = max(safe_root_actions, key=lambda a: root.children[a].q_value if a in root.children else -1e18)
        exp_ig = (
            float(root_ig_sum[best_action] / root_ig_cnt[best_action])
            if root_ig_cnt[best_action] > 0
            else 0.0
        )
        return PlanResult(
            action_idx=best_action,
            probing_offset=PROBING_PRIMITIVES[best_action].copy(),
            expected_info_gain=exp_ig,
            probing_active=(best_action != 0 and w_ig_eff > 0.0),
            violation_prob=float(root_p_viol[best_action]),
            n_pruned_actions=int(n_pruned),
        )
