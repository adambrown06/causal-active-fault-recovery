"""3-agent planar rigid-body simulator, formation references, and fault injection."""

from env.dynamics import AgentParams, dynamics_rhs, rk4_step, saturate_thrust, thruster_allocation_matrix, wrap_angle
from env.faults import EFFECTIVENESS_BINS, FaultInjector, FaultSpec, sample_fault
from env.formation import FormationConfig, check_clearance_violation, formation_reference, min_clearance, pairwise_distances
from env.simulator import MultiAgentEnv, NoiseConfig, StepInfo

__all__ = [
    "AgentParams",
    "EFFECTIVENESS_BINS",
    "FaultInjector",
    "FaultSpec",
    "FormationConfig",
    "MultiAgentEnv",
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
    "wrap_angle",
]
