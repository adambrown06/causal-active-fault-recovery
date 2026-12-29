"""20 Hz discrete Bayes filter for hidden-thruster fault localization and severity estimation.

Tracks a 13-mode posterior over:
  - Mode 0:      Nominal [1, 1, 1, 1]
  - Modes 1..12: Each of the 4 thrusters (T0..T3) x 3 degradation levels {0.65, 0.35, 0.00}

The filter is NEVER told which thruster failed. It conditions on the actual commanded
thrust u_cmd so inner-loop neural adaptation cannot hide fault residuals.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.dynamics import AgentParams, rk4_step
from env.faults import FAULT_HYPOTHESES, N_HYPOTHESES, thruster_posteriors


@dataclass(frozen=True)
class BeliefFilterConfig:
    """Parameters for the 13-mode hidden-thruster Bayes fault belief filter."""

    dt: float = 0.05               # 20 Hz filter update period (s)
    stay_prob: float = 0.96        # Markov self-transition probability
    vel_sigma: float = 0.045       # Effective linear velocity innovation std (m/s)
    omega_sigma: float = 0.060     # Effective yaw-rate innovation std (rad/s)
    min_prob: float = 1e-4         # Floor to keep all hypotheses alive
    rk4_substeps: int = 2          # Substeps per filter dt for accurate prediction


def build_transition_matrix(n_modes: int = N_HYPOTHESES, stay_prob: float = 0.96) -> np.ndarray:
    """Build row-stochastic Markov transition matrix over all fault hypotheses."""
    T = np.full((n_modes, n_modes), (1.0 - stay_prob) / (n_modes - 1), dtype=np.float64)
    np.fill_diagonal(T, stay_prob)
    return T


def belief_entropy(belief: np.ndarray) -> np.ndarray | float:
    """Shannon entropy H(b) = -sum b_i log(b_i) in nats (supports batched beliefs)."""
    b = np.clip(belief, 1e-12, 1.0)
    h = -np.sum(b * np.log(b), axis=-1)
    return float(h) if belief.ndim == 1 else h


def expected_effectiveness_vector(
    belief: np.ndarray,
    hypotheses: np.ndarray = FAULT_HYPOTHESES,
) -> np.ndarray:
    """Posterior mean 4-thruster effectiveness vector E[eta | b] in (..., 4)."""
    return belief @ hypotheses


def predict_velocity_hypotheses(
    prev_state: np.ndarray,
    u_cmd: np.ndarray,
    dt: float,
    params: AgentParams,
    alloc_matrix: np.ndarray,
    hypotheses: np.ndarray = FAULT_HYPOTHESES,
    rk4_substeps: int = 2,
) -> np.ndarray:
    """Predict next [vx, vy, omega] for all 13 fault hypotheses in parallel.

    Args:
        prev_state: (..., 6) state(s) at t - dt.
        u_cmd: (..., 4) commanded thrust held over [t - dt, t].
        dt: elapsed time (s).

    Returns:
        pred_vel: (..., n_modes, 3) predicted [vx, vy, omega] for each hypothesis.
    """
    n_modes = len(hypotheses)
    s_exp = np.repeat(prev_state[..., None, :], n_modes, axis=-2)
    u_exp = np.repeat(u_cmd[..., None, :], n_modes, axis=-2)
    eta = np.broadcast_to(hypotheses, u_exp.shape)

    sub_dt = dt / rk4_substeps
    curr = s_exp
    for _ in range(rk4_substeps):
        curr = rk4_step(curr, u_exp, eta, sub_dt, params=params, alloc_matrix=alloc_matrix)

    return curr[..., 3:6]


def bayes_update_from_transition(
    belief: np.ndarray,
    prev_state: np.ndarray,
    u_cmd: np.ndarray,
    curr_state: np.ndarray,
    params: AgentParams,
    alloc_matrix: np.ndarray,
    cfg: BeliefFilterConfig,
    transition_matrix: np.ndarray,
    hypotheses: np.ndarray = FAULT_HYPOTHESES,
) -> np.ndarray:
    """Stateless, vectorized 13-mode discrete Bayes update (online or inside MCTS)."""
    b_pred = belief @ transition_matrix

    pred_vel = predict_velocity_hypotheses(
        prev_state=prev_state,
        u_cmd=u_cmd,
        dt=cfg.dt,
        params=params,
        alloc_matrix=alloc_matrix,
        hypotheses=hypotheses,
        rk4_substeps=cfg.rk4_substeps,
    )

    obs_vel = curr_state[..., None, 3:6]
    err = obs_vel - pred_vel
    inv_var = np.array(
        [1.0 / (cfg.vel_sigma**2), 1.0 / (cfg.vel_sigma**2), 1.0 / (cfg.omega_sigma**2)],
        dtype=np.float64,
    )
    log_lik = -0.5 * np.sum((err**2) * inv_var, axis=-1)
    log_lik = log_lik - np.max(log_lik, axis=-1, keepdims=True)
    lik = np.exp(log_lik)

    unnorm = b_pred * lik
    total = np.sum(unnorm, axis=-1, keepdims=True)
    post = np.where(total > 1e-15, unnorm / np.maximum(total, 1e-15), b_pred)
    post = np.maximum(post, cfg.min_prob)
    post = post / np.sum(post, axis=-1, keepdims=True)
    return post


class FaultBeliefFilter:
    """Stateful 20 Hz Bayes filter estimating both WHICH thruster failed and HOW MUCH."""

    def __init__(
        self,
        agent_idx: int = 0,
        params: AgentParams | None = None,
        cfg: BeliefFilterConfig | None = None,
        hypotheses: np.ndarray = FAULT_HYPOTHESES,
    ) -> None:
        self.agent_idx = agent_idx
        self.params = params or AgentParams()
        self.alloc_matrix = self.params.allocation_matrix
        self.cfg = cfg or BeliefFilterConfig()
        self.hypotheses = np.asarray(hypotheses, dtype=np.float64)
        self.n_modes = len(self.hypotheses)
        self.transition_matrix = build_transition_matrix(self.n_modes, self.cfg.stay_prob)

        self.belief: np.ndarray = np.zeros(self.n_modes, dtype=np.float64)
        self.prev_state: np.ndarray | None = None
        self.reset()

    def reset(self, prior: np.ndarray | None = None) -> np.ndarray:
        """Reset belief to high-confidence nominal prior (0.88 nominal, 0.01 per fault mode)."""
        if prior is None:
            p = np.full(self.n_modes, 0.01, dtype=np.float64)
            p[0] = 1.0 - 0.01 * (self.n_modes - 1)
            self.belief = p
        else:
            p = np.asarray(prior, dtype=np.float64)
            self.belief = p / np.sum(p)
        self.prev_state = None
        return self.belief.copy()

    def update(self, obs_state: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        """Update 13-mode posterior from latest observed state and applied thrust command."""
        obs_state = np.asarray(obs_state, dtype=np.float64)
        u_cmd = np.asarray(u_cmd, dtype=np.float64)

        if self.prev_state is not None:
            self.belief = bayes_update_from_transition(
                belief=self.belief,
                prev_state=self.prev_state,
                u_cmd=u_cmd,
                curr_state=obs_state,
                params=self.params,
                alloc_matrix=self.alloc_matrix,
                cfg=self.cfg,
                transition_matrix=self.transition_matrix,
                hypotheses=self.hypotheses,
            )

        self.prev_state = obs_state.copy()
        return self.belief.copy()

    @property
    def entropy(self) -> float:
        """Shannon entropy of the 13-mode posterior (nats)."""
        return float(belief_entropy(self.belief))

    @property
    def thruster_marginals(self) -> np.ndarray:
        """5-element marginal posterior: [P(Nominal), P(T0), P(T1), P(T2), P(T3)]."""
        return thruster_posteriors(self.belief)

    @property
    def thruster_entropy(self) -> float:
        """Shannon entropy of the 5-way thruster localization marginal (nats)."""
        return float(belief_entropy(self.thruster_marginals))

    @property
    def localized_thruster(self) -> int:
        """MAP thruster index: -1 for nominal, or 0..3 for T0..T3."""
        return int(np.argmax(self.thruster_marginals)) - 1

    @property
    def localized_prob(self) -> float:
        """Posterior probability mass on the MAP thruster (or nominal)."""
        return float(np.max(self.thruster_marginals))

    def thruster_prob(self, thruster_idx: int) -> float:
        """Posterior probability that thruster `thruster_idx` (0..3) is the failed thruster."""
        return float(self.thruster_marginals[thruster_idx + 1])

    def effectiveness_vector(self) -> np.ndarray:
        """Return posterior-mean 4-element effectiveness vector E[eta | b]."""
        return expected_effectiveness_vector(self.belief, self.hypotheses)
