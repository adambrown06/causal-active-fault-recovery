"""100 Hz 3-agent planar multi-agent simulation environment."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from env.dynamics import AgentParams, rk4_step, saturate_thrust, wrap_angle
from env.faults import FaultInjector, FaultSpec
from env.formation import (
    FormationConfig,
    check_clearance_violation,
    formation_reference,
    min_clearance,
)


@dataclass(frozen=True)
class NoiseConfig:
    """Gaussian observation noise standard deviations."""

    pos_std: float = 0.010    # m
    psi_std: float = 0.008    # rad
    vel_std: float = 0.020    # m/s
    omega_std: float = 0.015  # rad/s


@dataclass
class StepInfo:
    """Diagnostics returned at every physics step."""

    t: float
    min_clearance: float
    clearance_violation: bool
    fault_active: bool
    effectiveness: np.ndarray
    tracking_errors: np.ndarray  # (3,) position error per agent (m)


class MultiAgentEnv:
    """100 Hz RK4 simulator for a 3-agent planar formation with thruster faults."""

    def __init__(
        self,
        dt: float = 0.01,
        params: AgentParams | None = None,
        formation: FormationConfig | None = None,
        noise: NoiseConfig | None = None,
        fault: FaultSpec | None = None,
        seed: int = 0,
    ) -> None:
        self.dt = dt
        self.params = params or AgentParams()
        self.formation = formation or FormationConfig()
        self.noise = noise or NoiseConfig()
        self.alloc_matrix = self.params.allocation_matrix
        self.fault_injector = FaultInjector(n_agents=3, fault=fault)
        self.rng = np.random.default_rng(seed)

        self.t: float = 0.0
        self.states: np.ndarray = np.zeros((3, 6), dtype=np.float64)
        self.reset(seed=seed, fault=fault)

    def reset(
        self,
        seed: int | None = None,
        fault: FaultSpec | None = None,
        init_pos_jitter: float = 0.03,
        init_vel_jitter: float = 0.02,
    ) -> np.ndarray:
        """Reset all 3 agents to the formation reference at t=0 with small jitter."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if fault is not None:
            self.fault_injector = FaultInjector(n_agents=3, fault=fault)

        self.t = 0.0
        ref_states, _ = formation_reference(0.0, self.formation)
        states = ref_states.copy()
        if init_pos_jitter > 0.0:
            states[:, 0:2] += self.rng.normal(0.0, init_pos_jitter, size=(3, 2))
            states[:, 2] = wrap_angle(states[:, 2] + self.rng.normal(0.0, 0.02, size=3))
        if init_vel_jitter > 0.0:
            states[:, 3:5] += self.rng.normal(0.0, init_vel_jitter, size=(3, 2))
            states[:, 5] += self.rng.normal(0.0, 0.01, size=3)

        self.states = states
        return self.observe()

    def observe(self) -> np.ndarray:
        """Return noisy (3, 6) state observation."""
        obs = self.states.copy()
        obs[:, 0:2] += self.rng.normal(0.0, self.noise.pos_std, size=(3, 2))
        obs[:, 2] = wrap_angle(obs[:, 2] + self.rng.normal(0.0, self.noise.psi_std, size=3))
        obs[:, 3:5] += self.rng.normal(0.0, self.noise.vel_std, size=(3, 2))
        obs[:, 5] += self.rng.normal(0.0, self.noise.omega_std, size=3)
        return obs

    def get_reference(self, t: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return nominal (ref_states, ref_acc) at time t (defaults to current t)."""
        return formation_reference(self.t if t is None else t, self.formation)

    def step(self, u: np.ndarray) -> tuple[np.ndarray, StepInfo]:
        """Advance physics by one dt (0.01 s) using RK4.

        Args:
            u: (3, 4) thruster force commands.

        Returns:
            obs: (3, 6) noisy observation after the step.
            info: StepInfo diagnostics.
        """
        u_cmd = saturate_thrust(np.asarray(u, dtype=np.float64), self.params.u_max)
        eta = self.fault_injector.effectiveness_at(self.t)
        self.states = rk4_step(
            self.states,
            u_cmd,
            eta,
            self.dt,
            params=self.params,
            alloc_matrix=self.alloc_matrix,
        )
        self.t += self.dt

        ref_states, _ = formation_reference(self.t, self.formation)
        pos_err = np.linalg.norm(self.states[:, 0:2] - ref_states[:, 0:2], axis=1)
        clr = min_clearance(self.states)
        info = StepInfo(
            t=self.t,
            min_clearance=clr,
            clearance_violation=check_clearance_violation(self.states, self.formation.d_min),
            fault_active=self.fault_injector.is_fault_active(self.t),
            effectiveness=eta,
            tracking_errors=pos_err,
        )
        return self.observe(), info
