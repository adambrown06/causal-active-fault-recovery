"""10 Hz online belief-space MCTS planner and random-probing baseline for hidden-thruster fault ID.

Both planners output a probing OFFSET [dx, dy, dpsi] relative to the nominal formation
trajectory. The 50 Hz inner loop applies this offset on top of the LIVE 50 Hz reference
so there is zero 10 Hz staircase reference lag.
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
    """Configuration for shallow belief-space MCTS (10 Hz outer loop)."""

    dt_plan: float = 0.10             # 10 Hz planning step (s)
    depth: int = 3                    # Lookahead depth (0.30 s, keeps p95 well under 100 ms)
    n_rollouts: int = 60              # MCTS simulations per planning step
    ucb_c: float = 1.15               # UCB1 exploration constant
    discount: float = 0.92            # Horizon discount factor

    # Reward weights
    w_info_gain: float = 10.0         # Expected entropy reduction (mutual information) weight
    w_track_pos: float = 1.8          # Penalty on deviation from nominal formation position
    w_track_yaw: float = 0.35         # Penalty on yaw deviation from nominal heading
    w_clearance: float = 40.0         # Clearance barrier weight
    d_min: float = 0.80               # Hard safety clearance threshold (m)
    d_margin: float = 0.96            # Soft barrier activation distance (m)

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
    """Shared dual-control gating logic for Active MCTS and Random Probing.

    Returns:
        (early_exit_nominal, need_probe, pos_err)
    """
    marg = thruster_posteriors(belief)  # [P(Nom), P(T0), P(T1), P(T2), P(T3)]
    max_marg = float(np.max(marg))
    nom_prob = float(marg[0])
    thr_ent = float(belief_entropy(marg))

    pos_err = float(np.linalg.norm(agent_state[0:2] - nom_ref_0[0:2]))
    min_d = float(
        np.min(np.linalg.norm(neighbor_states[:, 0:2] - agent_state[None, 0:2], axis=1))
    )

    # Case 1: Fault already localized to one specific thruster (>= 0.92) and clear of neighbors
    fault_localized = (max_marg >= cfg.confident_prob) and (nom_prob < 0.5)
    # Case 2: Confidently nominal, low tracking error, and clear of neighbors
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

        # Pick uniformly among non-zero probing primitives (1..6)
        action_idx = int(self.rng.integers(1, 7))
        return PlanResult(
            action_idx=action_idx,
            probing_offset=PROBING_PRIMITIVES[action_idx].copy(),
            expected_info_gain=0.0,
            probing_active=True,
        )


class ActiveMCTSPlanner:
    """Shallow belief-space MCTS planner maximizing hidden-thruster info gain subject to clearance."""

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

        # Fast internal proxy controller constants for inlined rollout physics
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
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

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

        # Inlined body-frame PD + feedforward proxy command u_cmd in R^4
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
        u0 = max(-um, min(um, bp[0, 0] * fx_b_des + bp[0, 1] * fy_b_des + bp[0, 2] * tau_des))
        u1 = max(-um, min(um, bp[1, 0] * fx_b_des + bp[1, 1] * fy_b_des + bp[1, 2] * tau_des))
        u2 = max(-um, min(um, bp[2, 0] * fx_b_des + bp[2, 1] * fy_b_des + bp[2, 2] * tau_des))
        u3 = max(-um, min(um, bp[3, 0] * fx_b_des + bp[3, 1] * fy_b_des + bp[3, 2] * tau_des))
        u_cmd = np.array([u0, u1, u2, u3], dtype=np.float64)

        # Midpoint (RK2) step across all 13 hypotheses simultaneously
        dt = self.cfg.dt_plan
        half_dt = 0.5 * dt
        u_eff = self.hypotheses * u_cmd[None, :]  # (13, 4)
        wrench = u_eff @ self._B.T                # (13, 3)
        fx_b = wrench[:, 0]
        fy_b = wrench[:, 1]
        tau = wrench[:, 2]

        fx_w1 = c_psi * fx_b - s_psi * fy_b
        fy_w1 = s_psi * fx_b + c_psi * fy_b
        ax1 = (fx_w1 + self._dist_x - self._drag_lin * vx) * self._inv_mass
        ay1 = (fy_w1 + self._dist_y - self._drag_lin * vy) * self._inv_mass
        al1 = (tau - self._drag_ang * omega) * self._inv_inertia

        psi_m = psi + half_dt * omega
        vx_m = vx + half_dt * ax1
        vy_m = vy + half_dt * ay1
        om_m = omega + half_dt * al1

        cm = np.cos(psi_m)
        sm = np.sin(psi_m)
        fx_w2 = cm * fx_b - sm * fy_b
        fy_w2 = sm * fx_b + cm * fy_b
        ax2 = (fx_w2 + self._dist_x - self._drag_lin * vx_m) * self._inv_mass
        ay2 = (fy_w2 + self._dist_y - self._drag_lin * vy_m) * self._inv_mass
        al2 = (tau - self._drag_ang * om_m) * self._inv_inertia

        vx_next = vx + dt * ax2
        vy_next = vy + dt * ay2
        om_next = omega + dt * al2

        tm = true_mode
        px_next = px + dt * float(vx_m[tm])
        py_next = py + dt * float(vy_m[tm])
        psi_next = ((psi + dt * float(om_m[tm]) + np.pi) % (2.0 * np.pi)) - np.pi
        next_state = np.array(
            [px_next, py_next, psi_next, float(vx_next[tm]), float(vy_next[tm]), float(om_next[tm])],
            dtype=np.float64,
        )

        # Fast 13-mode Bayes update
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

        # Information gain = entropy reduction on the 13-mode belief
        h_before = -float(np.sum(belief * np.log(np.maximum(belief, 1e-12))))
        h_after = -float(np.sum(next_belief * np.log(np.maximum(next_belief, 1e-12))))
        info_gain = h_before - h_after if h_before > h_after else 0.0

        # Tracking + clearance costs
        dpx = px_next - float(nom_ref[0])
        dpy = py_next - float(nom_ref[1])
        pos_err_sq = dpx * dpx + dpy * dpy
        dyaw = ((psi_next - float(nom_ref[2]) + np.pi) % (2.0 * np.pi)) - np.pi
        yaw_err_sq = dyaw * dyaw

        dx0 = float(neighbor_pos[0, 0]) - px_next
        dy0 = float(neighbor_pos[0, 1]) - py_next
        dx1 = float(neighbor_pos[1, 0]) - px_next
        dy1 = float(neighbor_pos[1, 1]) - py_next
        d = float(np.sqrt(min(dx0 * dx0 + dy0 * dy0, dx1 * dx1 + dy1 * dy1)))
        if d >= self.cfg.d_margin:
            clr_pen = 0.0
        else:
            clr_pen = self.cfg.w_clearance * ((self.cfg.d_margin - d) ** 2)
            if d < self.cfg.d_min:
                clr_pen += 200.0 * ((self.cfg.d_min - d) ** 2 + 0.25)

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
        """Run belief-space MCTS and return the optimal probing OFFSET [dx, dy, dpsi]."""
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
                if len(node.children) < self.n_actions:
                    for a in range(self.n_actions):
                        if a not in node.children:
                            action = a
                            node.children[a] = _MCTSNode()
                            break
                else:
                    log_n = np.log(node.visits + 1.0)
                    best_score = -1e18
                    action = 0
                    for a, child in node.children.items():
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

        best_action = max(root.children.items(), key=lambda kv: kv[1].q_value)[0]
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
        )
