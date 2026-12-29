"""Thruster fault specification, injection, and discrete effectiveness bins."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# 5 discrete thruster effectiveness bins for the Bayes belief filter:
# 1.00 = nominal, 0.75 = 25% loss, 0.50 = 50% loss, 0.25 = 75% loss, 0.00 = 100% loss
EFFECTIVENESS_BINS = np.array([1.00, 0.75, 0.50, 0.25, 0.00], dtype=np.float64)


@dataclass(frozen=True)
class FaultSpec:
    """Sudden single-thruster effectiveness drop on one agent."""

    agent_idx: int = 0          # 0-indexed (Agent 1 in 1-based reporting)
    thruster_idx: int = 0       # 0..3
    onset_time: float = 3.0     # seconds
    loss_fraction: float = 0.75 # in [0.30, 1.00] -> effectiveness = 1 - loss_fraction

    @property
    def effectiveness(self) -> float:
        return float(np.clip(1.0 - self.loss_fraction, 0.0, 1.0))

    @property
    def true_bin_index(self) -> int:
        """Index of the closest effectiveness bin in EFFECTIVENESS_BINS."""
        return int(np.argmin(np.abs(EFFECTIVENESS_BINS - self.effectiveness)))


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
    thruster_idx: int = 0,
    onset_range: tuple[float, float] = (2.5, 5.0),
    loss_range: tuple[float, float] = (0.30, 1.00),
    snap_to_bins: bool = False,
) -> FaultSpec:
    """Sample a randomized single-thruster fault across 30%-100% loss."""
    onset = float(rng.uniform(onset_range[0], onset_range[1]))
    if snap_to_bins:
        # Faulted bins only (exclude nominal 1.00): 0.75, 0.50, 0.25, 0.00 -> loss 0.25..1.00
        # Map to 30%-100% range by choosing among [0.30, 0.50, 0.75, 1.00]
        loss = float(rng.choice([0.30, 0.50, 0.75, 1.00]))
    else:
        loss = float(rng.uniform(loss_range[0], loss_range[1]))
    return FaultSpec(
        agent_idx=agent_idx,
        thruster_idx=thruster_idx,
        onset_time=onset,
        loss_fraction=loss,
    )
