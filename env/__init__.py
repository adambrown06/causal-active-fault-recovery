"""3-agent planar rigid-body simulator, formation references, and fault injection."""

from env.dynamics import AgentParams, dynamics_rhs, rk4_step, saturate_thrust, thruster_allocation_matrix, wrap_angle
from env.faults import (
    FAULT_HYPOTHESES,
    FAULT_SEVERITY_LEVELS,
    HYPOTHESIS_THRUSTER_ID,
    N_HYPOTHESES,
    FaultInjector,
    FaultSpec,
    sample_fault,
    thruster_mode_indices,
    thruster_posteriors,
)
from env.formation import FormationConfig, check_clearance_violation, formation_reference, min_clearance, pairwise_distances
from env.simulator import MultiAgentEnv, NoiseConfig, StepInfo

__all__ = [
    "AgentParams",
    "FAULT_HYPOTHESES",
    "FAULT_SEVERITY_LEVELS",
    "FaultInjector",
    "FaultSpec",
    "FormationConfig",
    "HYPOTHESIS_THRUSTER_ID",
    "MultiAgentEnv",
    "N_HYPOTHESES",
    "NoiseConfig",
    "StepInfo",
    "check_clearance_violation",
    "dynamics_rhs",
    "formation_reference",
    "min_clearance",
    "pairwise_distances",
    "rk4_step",
    "sample_fault",
    "saturate_thrust",
    "thruster_allocation_matrix",
    "thruster_mode_indices",
    "thruster_posteriors",
    "wrap_angle",
]
