"""Thruster fault specification, injection, and 13-hypothesis hidden-thruster catalog.

Hypothesis catalog (13 discrete modes, hiding which thruster failed):
  Mode 0:      Nominal [1.00, 1.00, 1.00, 1.00]
  Modes 1..3:  Thruster 0 degraded -> eta_0 in {0.65, 0.35, 0.00}
  Modes 4..6:  Thruster 1 degraded -> eta_1 in {0.65, 0.35, 0.00}
  Modes 7..9:  Thruster 2 degraded -> eta_2 in {0.65, 0.35, 0.00}
  Modes 10..12: Thruster 3 degraded -> eta_3 in {0.65, 0.35, 0.00}
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# Severity levels for each faulted thruster (effectiveness = 1 - loss_fraction)
FAULT_SEVERITY_LEVELS = np.array([0.65, 0.35, 0.00], dtype=np.float64)


def _build_fault_hypotheses() -> tuple[np.ndarray, np.ndarray]:
    """Build (13, 4) effectiveness matrix and (13,) thruster-id map (-1 = nominal)."""
    hyps = [np.ones(4, dtype=np.float64)]
    thr_ids = [-1]
    for t_idx in range(4):
        for eta_val in FAULT_SEVERITY_LEVELS:
            vec = np.ones(4, dtype=np.float64)
            vec[t_idx] = eta_val
            hyps.append(vec)
            thr_ids.append(t_idx)
    return np.asarray(hyps, dtype=np.float64), np.asarray(thr_ids, dtype=np.int32)


FAULT_HYPOTHESES, HYPOTHESIS_THRUSTER_ID = _build_fault_hypotheses()
N_HYPOTHESES = len(FAULT_HYPOTHESES)  # 13


def thruster_mode_indices(thruster_idx: int) -> np.ndarray:
    """Return hypothesis indices belonging to `thruster_idx` (0..3), or [0] for -1 (nominal)."""
    return np.where(HYPOTHESIS_THRUSTER_ID == thruster_idx)[0]


def thruster_posteriors(belief: np.ndarray) -> np.ndarray:
    """Collapse a (..., 13) mode belief into (..., 5) marginal probabilities: [Nom, T0, T1, T2, T3]."""
    out_shape = belief.shape[:-1] + (5,)
    marg = np.zeros(out_shape, dtype=np.float64)
    marg[..., 0] = belief[..., 0]
    for t_idx in range(4):
        idxs = thruster_mode_indices(t_idx)
        marg[..., t_idx + 1] = np.sum(belief[..., idxs], axis=-1)
    return marg


@dataclass(frozen=True)
class FaultSpec:
    """Sudden single-thruster effectiveness drop on one agent (unknown thruster to estimator)."""

    agent_idx: int = 0           # 0-indexed (Agent 1 in 1-based reporting)
    thruster_idx: int = 0        # 0..3 (randomly sampled in 50-seed benchmark)
    onset_time: float = 3.0      # seconds
    loss_fraction: float = 0.75  # in [0.30, 1.00] -> effectiveness = 1 - loss_fraction

    @property
    def effectiveness(self) -> float:
        return float(np.clip(1.0 - self.loss_fraction, 0.0, 1.0))

    @property
    def effectiveness_vector(self) -> np.ndarray:
        vec = np.ones(4, dtype=np.float64)
        vec[self.thruster_idx] = self.effectiveness
        return vec

    @property
    def true_mode_index(self) -> int:
        """Closest discrete mode index in FAULT_HYPOTHESES (1..12 for faulted thruster)."""
        idxs = thruster_mode_indices(self.thruster_idx)
        sub_etas = FAULT_HYPOTHESES[idxs, self.thruster_idx]
        best_local = int(np.argmin(np.abs(sub_etas - self.effectiveness)))
        return int(idxs[best_local])


class FaultInjector:
    """Computes per-agent thruster effectiveness arrays at simulation time t."""

    def __init__(self, n_agents: int = 3, fault: FaultSpec | None = None) -> None:
        self.n_agents = n_agents
        self.fault = fault

    def effectiveness_at(self, t: float) -> np.ndarray:
        """Return (n_agents, 4) multiplicative thruster effectiveness in [0, 1]."""
        eta = np.ones((self.n_agents, 4), dtype=np.float64)
        if self.fault is not None and t >= self.fault.onset_time:
            eta[self.fault.agent_idx, self.fault.thruster_idx] = self.fault.effectiveness
        return eta

    def is_fault_active(self, t: float) -> bool:
        return self.fault is not None and t >= self.fault.onset_time


def sample_fault(
    rng: np.random.Generator,
    agent_idx: int = 0,
    thruster_idx: int | None = None,
    onset_range: tuple[float, float] = (2.5, 4.5),
    loss_range: tuple[float, float] = (0.30, 1.00),
) -> FaultSpec:
    """Sample a randomized single-thruster fault (random thruster 0..3 if thruster_idx is None)."""
    t_idx = int(rng.integers(0, 4)) if thruster_idx is None else int(thruster_idx)
    onset = float(rng.uniform(onset_range[0], onset_range[1]))
    loss = float(rng.uniform(loss_range[0], loss_range[1]))
    return FaultSpec(
        agent_idx=agent_idx,
        thruster_idx=t_idx,
        onset_time=onset,
        loss_fraction=loss,
    )
