"""20 Hz discrete Bayes filter for single-thruster effectiveness estimation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.dynamics import AgentParams, rk4_step
from env.faults import EFFECTIVENESS_BINS


@dataclass(frozen=True)
class BeliefFilterConfig:
    """Parameters for the 5-bin discrete Bayes fault belief filter."""

    dt: float = 0.05               # 20 Hz filter update period (s)
    stay_prob: float = 0.96        # Markov self-transition probability
    vel_sigma: float = 0.045       # Effective linear velocity innovation std (m/s)
    omega_sigma: float = 0.060     # Effective yaw-rate innovation std (rad/s)
    min_prob: float = 1e-4         # Floor to keep all hypotheses alive
    rk4_substeps: int = 2          # Substeps per filter dt for accurate prediction


def build_transition_matrix(n_bins: int = 5, stay_prob: float = 0.96) -> np.ndarray:
    """Build row-stochastic Markov transition matrix over effectiveness bins."""
    T = np.full((n_bins, n_bins), (1.0 - stay_prob) / (n_bins - 1), dtype=np.float64)
    np.fill_diagonal(T, stay_prob)
    return T


def belief_entropy(belief: np.ndarray) -> np.ndarray | float:
    """Shannon entropy H(b) = -sum b_i log(b_i) in nats (supports batched beliefs)."""
    b = np.clip(belief, 1e-12, 1.0)
    h = -np.sum(b * np.log(b), axis=-1)
    return float(h) if belief.ndim == 1 else h


def expected_effectiveness(belief: np.ndarray, bins: np.ndarray = EFFECTIVENESS_BINS) -> np.ndarray | float:
    """Posterior mean thruster effectiveness E[eta | b]."""
    val = np.sum(belief * bins, axis=-1)
    return float(val) if belief.ndim == 1 else val


def predict_velocity_hypotheses(
    prev_state: np.ndarray,
    u_cmd: np.ndarray,
    thruster_idx: int,
    dt: float,
    params: AgentParams,
    alloc_matrix: np.ndarray,
    bins: np.ndarray = EFFECTIVENESS_BINS,
    rk4_substeps: int = 2,
) -> np.ndarray:
    """Predict next [vx, vy, omega] for all 5 effectiveness hypotheses in parallel.

    Args:
        prev_state: (..., 6) state(s) at t - dt.
        u_cmd: (..., 4) commanded thrust held over [t - dt, t].
        thruster_idx: index of the monitored thruster (0..3).
        dt: elapsed time (s).

    Returns:
        pred_vel: (..., n_bins, 3) predicted [vx, vy, omega] for each hypothesis.
    """
    n_bins = len(bins)
    # Expand states and controls along a new hypothesis axis (-2)
    s_exp = np.repeat(prev_state[..., None, :], n_bins, axis=-2)
    u_exp = np.repeat(u_cmd[..., None, :], n_bins, axis=-2)

    eta = np.ones(u_exp.shape, dtype=np.float64)
    eta[..., :, thruster_idx] = bins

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
    thruster_idx: int,
    params: AgentParams,
    alloc_matrix: np.ndarray,
    cfg: BeliefFilterConfig,
    transition_matrix: np.ndarray,
    bins: np.ndarray = EFFECTIVENESS_BINS,
) -> np.ndarray:
    """Stateless, vectorized discrete Bayes update (usable both online and inside MCTS).

    Supports single belief `(n_bins,)` or batched beliefs `(..., n_bins)`.
    """
    # 1. Markov prediction step
    b_pred = belief @ transition_matrix

    # 2. Hypothesis-conditioned velocity predictions: (..., n_bins, 3)
    pred_vel = predict_velocity_hypotheses(
        prev_state=prev_state,
        u_cmd=u_cmd,
        thruster_idx=thruster_idx,
        dt=cfg.dt,
        params=params,
        alloc_matrix=alloc_matrix,
        bins=bins,
        rk4_substeps=cfg.rk4_substeps,
    )

    # 3. Gaussian log-likelihood over [vx, vy, omega]
    obs_vel = curr_state[..., None, 3:6]
    err = obs_vel - pred_vel
    inv_var = np.array(
        [1.0 / (cfg.vel_sigma**2), 1.0 / (cfg.vel_sigma**2), 1.0 / (cfg.omega_sigma**2)],
        dtype=np.float64,
    )
    log_lik = -0.5 * np.sum((err**2) * inv_var, axis=-1)
    log_lik = log_lik - np.max(log_lik, axis=-1, keepdims=True)
    lik = np.exp(log_lik)

    # 4. Posterior normalization with floor
    unnorm = b_pred * lik
    total = np.sum(unnorm, axis=-1, keepdims=True)
    post = np.where(total > 1e-15, unnorm / np.maximum(total, 1e-15), b_pred)
    post = np.maximum(post, cfg.min_prob)
    post = post / np.sum(post, axis=-1, keepdims=True)
    return post


class FaultBeliefFilter:
    """Stateful 20 Hz discrete Bayes filter tracking one agent's thruster effectiveness."""

    def __init__(
        self,
        agent_idx: int = 0,
        thruster_idx: int = 0,
        params: AgentParams | None = None,
        cfg: BeliefFilterConfig | None = None,
        bins: np.ndarray = EFFECTIVENESS_BINS,
    ) -> None:
        self.agent_idx = agent_idx
        self.thruster_idx = thruster_idx
        self.params = params or AgentParams()
        self.alloc_matrix = self.params.allocation_matrix
        self.cfg = cfg or BeliefFilterConfig()
        self.bins = np.asarray(bins, dtype=np.float64)
        self.transition_matrix = build_transition_matrix(len(self.bins), self.cfg.stay_prob)

        self.belief: np.ndarray = np.zeros(len(self.bins), dtype=np.float64)
        self.prev_state: np.ndarray | None = None
        self.reset()

    def reset(self, prior: np.ndarray | None = None) -> np.ndarray:
        """Reset belief to high-confidence nominal prior (or custom prior)."""
        if prior is None:
            # Start confident in nominal operation (bin 0 = 1.00)
            p = np.full(len(self.bins), 0.025, dtype=np.float64)
            p[0] = 1.0 - 0.025 * (len(self.bins) - 1)
            self.belief = p
        else:
            p = np.asarray(prior, dtype=np.float64)
            self.belief = p / np.sum(p)
        self.prev_state = None
        return self.belief.copy()

    def update(self, obs_state: np.ndarray, u_cmd: np.ndarray) -> np.ndarray:
        """Update posterior using the latest state observation and thrust command.

        Args:
            obs_state: (6,) observed state of the monitored agent.
            u_cmd: (4,) average or latest commanded thrust applied since last update.
        """
        obs_state = np.asarray(obs_state, dtype=np.float64)
        u_cmd = np.asarray(u_cmd, dtype=np.float64)

        if self.prev_state is not None:
            self.belief = bayes_update_from_transition(
                belief=self.belief,
                prev_state=self.prev_state,
                u_cmd=u_cmd,
                curr_state=obs_state,
                thruster_idx=self.thruster_idx,
                params=self.params,
                alloc_matrix=self.alloc_matrix,
                cfg=self.cfg,
                transition_matrix=self.transition_matrix,
                bins=self.bins,
            )

        self.prev_state = obs_state.copy()
        return self.belief.copy()

    @property
    def entropy(self) -> float:
        return float(belief_entropy(self.belief))

    @property
    def expected_effectiveness(self) -> float:
        return float(expected_effectiveness(self.belief, self.bins))

    @property
    def map_bin(self) -> int:
        return int(np.argmax(self.belief))

    @property
    def map_effectiveness(self) -> float:
        return float(self.bins[self.map_bin])

    @property
    def map_prob(self) -> float:
        return float(self.belief[self.map_bin])

    def effectiveness_vector(self) -> np.ndarray:
        """Return 4-element expected effectiveness vector for the monitored agent."""
        eta = np.ones(4, dtype=np.float64)
        eta[self.thruster_idx] = self.expected_effectiveness
        return eta
