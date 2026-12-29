"""Phase 1 verification tests: dynamics, controllability, formation, faults, and nominal controllers."""

from __future__ import annotations

import time
import numpy as np
import pytest

from control.mlp_controller import MLPController
from control.pd_controller import PDController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH, train_nominal_mlp
from env.dynamics import AgentParams, rk4_step, thruster_allocation_matrix
from env.faults import FaultInjector, FaultSpec, sample_fault
from env.formation import FormationConfig, check_clearance_violation, formation_reference, min_clearance, pairwise_distances
from env.simulator import MultiAgentEnv, NoiseConfig


def test_allocation_full_rank_under_100pct_single_thruster_loss() -> None:
    B = thruster_allocation_matrix(arm=0.25)
    assert np.linalg.matrix_rank(B) == 3
    for lost_idx in range(4):
        B_fault = B.copy()
        B_fault[:, lost_idx] = 0.0
        assert np.linalg.matrix_rank(B_fault) == 3, f"Lost controllability when thruster {lost_idx} fails"


def test_rk4_vectorized_shapes_and_yaw_wrapping() -> None:
    params = AgentParams()
    # Batch shape mimicking 80 MCTS rollouts x 5 fault hypotheses
    states = np.zeros((80, 5, 6), dtype=np.float64)
    states[..., 2] = np.pi - 0.01
    states[..., 5] = 5.0  # pushes yaw past +pi
    u = np.ones((80, 5, 4), dtype=np.float64) * 1.5
    eta = np.ones((80, 5, 4), dtype=np.float64)

    nxt = rk4_step(states, u, eta, dt=0.01, params=params)
    assert nxt.shape == (80, 5, 6)
    assert np.all(nxt[..., 2] >= -np.pi) and np.all(nxt[..., 2] <= np.pi)


def test_formation_geometry_and_clearance_checker() -> None:
    cfg = FormationConfig(spacing=1.35, d_min=0.80)
    ref_states, _ = formation_reference(0.0, cfg)
    dists = pairwise_distances(ref_states)
    assert np.allclose(dists, 1.35, atol=1e-6)
    assert not check_clearance_violation(ref_states, d_min=0.80)

    # Move agent 0 too close to agent 1
    bad_states = ref_states.copy()
    bad_states[0, 0:2] = bad_states[1, 0:2] + np.array([0.5, 0.0])
    assert min_clearance(bad_states) == pytest.approx(0.5, abs=1e-6)
    assert check_clearance_violation(bad_states, d_min=0.80)


def test_fault_injector_timing_and_sampling() -> None:
    fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=3.0, loss_fraction=0.75)
    inj = FaultInjector(n_agents=3, fault=fault)

    eta_before = inj.effectiveness_at(2.99)
    assert np.allclose(eta_before, 1.0)
    assert not inj.is_fault_active(2.99)

    eta_after = inj.effectiveness_at(3.00)
    assert eta_after[0, 0] == pytest.approx(0.25)
    assert np.allclose(eta_after[0, 1:], 1.0)
    assert np.allclose(eta_after[1:, :], 1.0)
    assert inj.is_fault_active(3.00)

    rng = np.random.default_rng(123)
    for _ in range(20):
        sf = sample_fault(rng)
        assert 0.30 <= sf.loss_fraction <= 1.00
        assert 0.0 <= sf.effectiveness <= 0.70


def _run_closed_loop(controller, fault: FaultSpec | None, duration: float = 10.0, seed: int = 0):
    env = MultiAgentEnv(
        dt=0.01,
        noise=NoiseConfig(),
        fault=fault,
        seed=seed,
    )
    obs = env.reset(seed=seed, fault=fault, init_pos_jitter=0.02, init_vel_jitter=0.01)
    n_steps = int(duration / env.dt)
    u = np.zeros((3, 4), dtype=np.float64)
    errors = []
    clearances = []
    latencies_ms = []

    for step_idx in range(n_steps):
        # 50 Hz control update (every 2 physics steps at 100 Hz)
        if step_idx % 2 == 0:
            ref_states, ref_acc = env.get_reference()
            t0 = time.perf_counter()
            u = controller.compute_action(obs, ref_states, ref_acc)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        obs, info = env.step(u)
        errors.append(info.tracking_errors)
        clearances.append(info.min_clearance)

    errors_arr = np.asarray(errors)
    rmse = float(np.sqrt(np.mean(errors_arr**2)))
    agent0_rmse = float(np.sqrt(np.mean(errors_arr[:, 0] ** 2)))
    return rmse, agent0_rmse, float(np.min(clearances)), float(np.percentile(latencies_ms, 95))


def test_nominal_pd_and_mlp_tracking_and_fault_degradation() -> None:
    if not DEFAULT_WEIGHTS_PATH.exists():
        train_nominal_mlp(save_path=DEFAULT_WEIGHTS_PATH, verbose=False)

    pd = PDController()
    mlp = MLPController.load(DEFAULT_WEIGHTS_PATH)

    # Healthy formation tracking
    pd_rmse, _, pd_clr, _ = _run_closed_loop(pd, fault=None, duration=8.0, seed=1)
    mlp_rmse, _, mlp_clr, mlp_p95_ms = _run_closed_loop(mlp, fault=None, duration=8.0, seed=1)

    assert pd_rmse < 0.06, f"PD healthy RMSE too high: {pd_rmse:.4f}"
    assert mlp_rmse < 0.10, f"MLP healthy RMSE too high: {mlp_rmse:.4f}"
    assert pd_clr > 0.90 and mlp_clr > 0.90
    assert mlp_p95_ms < 5.0, f"MLP control step p95 latency too high: {mlp_p95_ms:.3f} ms"

    # Severe fault (100% loss on Agent 0, Thruster 0 at t=2.0 s) causes clear degradation on frozen MLP
    severe_fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=2.0, loss_fraction=1.0)
    _, fault_a0_rmse, _, _ = _run_closed_loop(mlp, fault=severe_fault, duration=10.0, seed=1)
    _, healthy_a0_rmse, _, _ = _run_closed_loop(mlp, fault=None, duration=10.0, seed=1)
    assert fault_a0_rmse > healthy_a0_rmse * 1.5, (
        f"Expected clear fault degradation on frozen MLP: healthy={healthy_a0_rmse:.4f}, fault={fault_a0_rmse:.4f}"
    )
