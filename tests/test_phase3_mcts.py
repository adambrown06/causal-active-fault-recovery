"""Phase 3 verification tests: active belief-space MCTS probing, clearance, and latency."""

from __future__ import annotations

import time
import numpy as np

from control.mlp_controller import MLPController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.faults import FaultSpec
from env.formation import FormationConfig, formation_reference
from env.simulator import MultiAgentEnv, NoiseConfig
from planner.active_mcts import ActiveMCTSPlanner, MCTSConfig, PROBING_PRIMITIVES
from planner.belief_filter import FaultBeliefFilter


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
    mcts_cfg = MCTSConfig(depth=4, n_rollouts=80)
    planner = ActiveMCTSPlanner(agent_idx=0, thruster_idx=0, mcts_cfg=mcts_cfg, seed=42)

    states, _ = formation_reference(1.0, cfg)
    ref_s, ref_a = _horizon_refs(1.0, mcts_cfg.depth, mcts_cfg.dt_plan, cfg)
    uncertain_belief = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)

    latencies_ms = []
    probing_count = 0
    for _ in range(15):
        t0 = time.perf_counter()
        res = planner.plan(states, uncertain_belief, ref_s, ref_a)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.action_idx != 0 and res.expected_info_gain > 0.0:
            probing_count += 1

    p95_ms = float(np.percentile(latencies_ms, 95))
    print(f"\n[MCTS] p95 latency (depth=4, 80 rollouts): {p95_ms:.2f} ms")
    assert p95_ms < 100.0, f"MCTS exceeded 100 ms budget: {p95_ms:.2f} ms"
    assert probing_count >= 12, f"Expected MCTS to actively probe under uncertainty, got {probing_count}/15"


def test_mcts_respects_clearance_barrier() -> None:
    cfg = FormationConfig()
    mcts_cfg = MCTSConfig(depth=4, n_rollouts=80)
    planner = ActiveMCTSPlanner(agent_idx=0, thruster_idx=0, mcts_cfg=mcts_cfg, seed=7)

    states, _ = formation_reference(0.0, cfg)
    # Place Agent 1 dangerously close directly south of Agent 0 (distance 0.72 m < 0.80 m)
    states[1, 0:2] = states[0, 0:2] + np.array([0.0, -0.72])
    ref_s, ref_a = _horizon_refs(0.0, mcts_cfg.depth, mcts_cfg.dt_plan, cfg)

    confident_belief = np.array([0.96, 0.01, 0.01, 0.01, 0.01], dtype=np.float64)
    res = planner.plan(states, confident_belief, ref_s, ref_a)
    # Planner must NOT choose a south-moving offset (dy < 0) toward Agent 1
    assert PROBING_PRIMITIVES[res.action_idx, 1] >= 0.0, (
        f"MCTS chose southward move toward close neighbor: offset={res.probing_offset}"
    )


def test_active_mcts_identifies_fault_faster_than_passive() -> None:
    fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=2.0, loss_fraction=0.50)  # eta=0.50 (bin 2)
    mlp = MLPController.load(DEFAULT_WEIGHTS_PATH)
    cfg = FormationConfig()
    mcts_cfg = MCTSConfig(depth=4, n_rollouts=80)

    def run_id_time(use_mcts: bool) -> float:
        env = MultiAgentEnv(dt=0.01, formation=cfg, noise=NoiseConfig(), fault=fault, seed=5)
        obs = env.reset(seed=5, fault=fault)
        bf = FaultBeliefFilter(agent_idx=0, thruster_idx=0)
        bf.reset()
        planner = ActiveMCTSPlanner(agent_idx=0, thruster_idx=0, mcts_cfg=mcts_cfg, seed=5)

        u = np.zeros((3, 4), dtype=np.float64)
        u_accum = np.zeros(4, dtype=np.float64)
        u_count = 0
        active_ref_0 = None
        id_time = 10.0

        for step_idx in range(int(10.0 / env.dt)):
            if step_idx % 5 == 0:
                bf.update(obs[0], u_accum / max(u_count, 1))
                u_accum[:] = 0.0
                u_count = 0
                if env.t >= fault.onset_time and bf.belief[fault.true_bin_index] > 0.90 and id_time == 10.0:
                    id_time = env.t - fault.onset_time

            if use_mcts and step_idx % 10 == 0:
                ref_s, ref_a = _horizon_refs(env.t, mcts_cfg.depth, mcts_cfg.dt_plan, cfg)
                plan_res = planner.plan(obs, bf.belief, ref_s, ref_a)
                active_ref_0 = plan_res.ref_state

            if step_idx % 2 == 0:
                ref_states, ref_acc = env.get_reference()
                if use_mcts and active_ref_0 is not None:
                    ref_states = ref_states.copy()
                    ref_states[0] = active_ref_0
                u = mlp.compute_action(obs, ref_states, ref_acc)

            u_accum += u[0]
            u_count += 1
            obs, _ = env.step(u)

        return id_time

    t_passive = run_id_time(use_mcts=False)
    t_active = run_id_time(use_mcts=True)
    print(f"\n[Fault ID] 50% fault time-to-ID: passive={t_passive:.2f}s vs active_mcts={t_active:.2f}s")
    assert t_active < t_passive, f"Expected active MCTS to ID faster: active={t_active:.2f}s, passive={t_passive:.2f}s"
