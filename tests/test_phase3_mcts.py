"""Phase 3 & v2 integrity tests: 13-mode MCTS latency, clearance, hidden-thruster ID, and zero 10 Hz lag."""

from __future__ import annotations

import time
import numpy as np

from env.faults import N_HYPOTHESES, FaultSpec
from env.formation import FormationConfig, formation_reference
from experiments.runner import EpisodeMetrics, run_episode
from planner.active_mcts import ActiveMCTSPlanner, MCTSConfig, PROBING_PRIMITIVES


def _horizon_refs(t: float, depth: int, dt_plan: float, cfg: FormationConfig):
    ref_s = np.zeros((depth, 3, 6), dtype=np.float64)
    ref_a = np.zeros((depth, 3, 3), dtype=np.float64)
    for d in range(depth):
        rs, ra = formation_reference(t + d * dt_plan, cfg)
        ref_s[d] = rs
        ref_a[d] = ra
    return ref_s, ref_a


def test_mcts_probes_under_uncertainty_and_meets_latency_budget() -> None:
    cfg = FormationConfig()
    mcts_cfg = MCTSConfig(depth=3, n_rollouts=60)
    planner = ActiveMCTSPlanner(agent_idx=0, mcts_cfg=mcts_cfg, seed=42)

    states, _ = formation_reference(1.0, cfg)
    ref_s, ref_a = _horizon_refs(1.0, mcts_cfg.depth, mcts_cfg.dt_plan, cfg)
    uncertain_belief = np.full(N_HYPOTHESES, 1.0 / N_HYPOTHESES, dtype=np.float64)

    latencies_ms = []
    probing_count = 0
    for _ in range(15):
        t0 = time.perf_counter()
        res = planner.plan(states, uncertain_belief, ref_s, ref_a)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.action_idx != 0 and res.expected_info_gain > 0.0:
            probing_count += 1

    p95_ms = float(np.percentile(latencies_ms, 95))
    print(f"\n[MCTS 13-mode] p95 latency (depth=3, 60 rollouts): {p95_ms:.2f} ms")
    assert p95_ms < 100.0, f"MCTS exceeded 100 ms budget: {p95_ms:.2f} ms"
    assert probing_count >= 12


def test_mcts_respects_clearance_barrier() -> None:
    cfg = FormationConfig()
    mcts_cfg = MCTSConfig(depth=3, n_rollouts=60)
    planner = ActiveMCTSPlanner(agent_idx=0, mcts_cfg=mcts_cfg, seed=7)

    states, _ = formation_reference(0.0, cfg)
    states[1, 0:2] = states[0, 0:2] + np.array([0.0, -0.72])
    ref_s, ref_a = _horizon_refs(0.0, mcts_cfg.depth, mcts_cfg.dt_plan, cfg)

    confident_belief = np.full(N_HYPOTHESES, 0.005, dtype=np.float64)
    confident_belief[0] = 1.0 - 0.005 * (N_HYPOTHESES - 1)
    res = planner.plan(states, confident_belief, ref_s, ref_a)
    assert PROBING_PRIMITIVES[res.action_idx, 1] >= 0.0
    # Verify the 0.30 s chance filter actually detects high violation risk on the inward south primitive (idx 8)
    neighbor_traj = np.zeros((mcts_cfg.depth, 2, 2), dtype=np.float64)
    for d in range(mcts_cfg.depth):
        t_ahead = (d + 1) * mcts_cfg.dt_plan
        neighbor_traj[d] = states[[1, 2], 0:2] + states[[1, 2], 3:5] * t_ahead
    p_south = planner._action_horizon_violation_prob(
        states[0], confident_belief, 8, ref_s, ref_a, neighbor_traj
    )
    assert p_south > 0.5, f"Expected high violation prob driving into south neighbor, got {p_south:.3f}"
    assert res.violation_prob <= p_south


def test_rls_control_allocation_baseline_recovers_hidden_fault() -> None:
    """Classical RLS + control allocation baseline must recover cleanly on full-rank single-thruster loss."""
    fault = FaultSpec(agent_idx=0, thruster_idx=2, onset_time=3.0, loss_fraction=0.75)
    m_rls = run_episode("rls_alloc", seed=5, fault=fault, post_fault_window=10.0)
    assert isinstance(m_rls, EpisodeMetrics)
    assert not m_rls.clearance_violation
    assert m_rls.recovered
    assert m_rls.formation_rmse_m < 0.03, f"RLS baseline RMSE unexpectedly high: {m_rls.formation_rmse_m:.4f} m"


def test_zero_10hz_reference_lag_confound() -> None:
    """Regression test: with zero probing (w_info_gain=0), active_only must match nominal closely."""
    fault = FaultSpec(agent_idx=0, thruster_idx=1, onset_time=3.0, loss_fraction=0.60)
    m_nom = run_episode("nominal", seed=4, fault=fault, post_fault_window=8.0)
    # Disable probing & clearance evasion completely (confident_prob=0 forces zero offset)
    no_probe_cfg = MCTSConfig(confident_prob=0.0, d_margin=0.0)
    m_act_zero = run_episode("active_only", seed=4, fault=fault, post_fault_window=8.0, mcts_cfg=no_probe_cfg)
    assert isinstance(m_nom, EpisodeMetrics) and isinstance(m_act_zero, EpisodeMetrics)

    assert abs(m_nom.formation_rmse_m - m_act_zero.formation_rmse_m) < 1e-9, (
        f"Reference lag confound detected! nom={m_nom.formation_rmse_m}, active_zero={m_act_zero.formation_rmse_m}"
    )
    assert abs(m_nom.min_clearance_m - m_act_zero.min_clearance_m) < 1e-9


def test_integrated_localizes_hidden_thruster_faster_than_passive() -> None:
    fault = FaultSpec(agent_idx=0, thruster_idx=1, onset_time=3.0, loss_fraction=0.55)
    m_pas = run_episode("passive_adaptive", seed=3, fault=fault, post_fault_window=10.0)
    m_int = run_episode("integrated", seed=3, fault=fault, post_fault_window=10.0)
    assert isinstance(m_pas, EpisodeMetrics) and isinstance(m_int, EpisodeMetrics)
    print(f"\n[Hidden T1 55%] passive_adaptive ID={m_pas.time_to_id_s:.2f}s vs integrated ID={m_int.time_to_id_s:.2f}s")
    assert m_int.time_to_id_s < m_pas.time_to_id_s
