"""Phase 2 verification tests: discrete Bayes fault filter and causal layer adaptation."""

from __future__ import annotations

import time
import numpy as np
import pytest

from control.causal_adapter import CausalAdapterConfig, CausalLayerAdapter
from control.mlp_controller import MLPController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams, rk4_step
from env.faults import EFFECTIVENESS_BINS, FaultSpec
from env.simulator import MultiAgentEnv, NoiseConfig
from planner.belief_filter import (
    BeliefFilterConfig,
    FaultBeliefFilter,
    bayes_update_from_transition,
    belief_entropy,
    build_transition_matrix,
)


def test_belief_filter_identifies_fault_faster_under_excitation() -> None:
    params = AgentParams()
    fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=0.0, loss_fraction=0.75)  # eta=0.25 (bin 3)
    rng = np.random.default_rng(7)

    def run_excitation(u_amp: float, steps: int = 25) -> tuple[float, float]:
        bf = FaultBeliefFilter(agent_idx=0, thruster_idx=0, params=params)
        state = np.zeros(6, dtype=np.float64)
        eta = np.array([fault.effectiveness, 1.0, 1.0, 1.0], dtype=np.float64)
        bf.update(state, np.zeros(4))
        for _ in range(steps):
            u = np.array([u_amp, 0.2, -0.2, 0.2], dtype=np.float64)
            # 5 physics steps at 100 Hz = 0.05 s (20 Hz filter)
            for _ in range(5):
                state = rk4_step(state, u, eta, 0.01, params=params)
            obs = state.copy()
            obs[3:5] += rng.normal(0.0, 0.015, size=2)
            obs[5] += rng.normal(0.0, 0.012)
            bf.update(obs, u)
        return float(bf.belief[fault.true_bin_index]), bf.entropy

    prob_passive, ent_passive = run_excitation(u_amp=0.15)
    prob_probed, ent_probed = run_excitation(u_amp=3.5)

    assert prob_probed > 0.90, f"Expected >0.90 posterior under excitation, got {prob_probed:.3f}"
    assert ent_probed < ent_passive, (
        f"Expected probing to lower entropy: probed={ent_probed:.3f} vs passive={ent_passive:.3f}"
    )


def test_belief_filter_batch_update_shape_for_mcts() -> None:
    params = AgentParams()
    cfg = BeliefFilterConfig()
    T = build_transition_matrix(len(EFFECTIVENESS_BINS), cfg.stay_prob)

    batch = 80
    beliefs = np.full((batch, 5), 0.2, dtype=np.float64)
    prev_states = np.zeros((batch, 6), dtype=np.float64)
    u_cmds = np.ones((batch, 4), dtype=np.float64) * 2.0
    curr_states = rk4_step(prev_states, u_cmds, np.ones((batch, 4)), cfg.dt, params=params)

    post = bayes_update_from_transition(
        belief=beliefs,
        prev_state=prev_states,
        u_cmd=u_cmds,
        curr_state=curr_states,
        thruster_idx=0,
        params=params,
        alloc_matrix=params.allocation_matrix,
        cfg=cfg,
        transition_matrix=T,
    )
    assert post.shape == (batch, 5)
    assert np.allclose(np.sum(post, axis=-1), 1.0, atol=1e-6)
    # Nominal bin (0) should gain the most posterior mass
    assert np.all(np.argmax(post, axis=-1) == 0)


def _eval_single_fault_episode(
    loss_fraction: float,
    enable_adaptation: bool,
    use_belief: bool,
    seed: int = 10,
) -> tuple[float, float, float]:
    fault = FaultSpec(agent_idx=0, thruster_idx=0, onset_time=2.0, loss_fraction=loss_fraction)
    env = MultiAgentEnv(dt=0.01, noise=NoiseConfig(), fault=fault, seed=seed)
    obs = env.reset(seed=seed, fault=fault)

    mlp_nom = MLPController.load(DEFAULT_WEIGHTS_PATH)
    mlp_adapt = MLPController.load(DEFAULT_WEIGHTS_PATH)
    adapter = CausalLayerAdapter(mlp_adapt, cfg=CausalAdapterConfig())
    bf = FaultBeliefFilter(agent_idx=0, thruster_idx=0)
    bf.reset()

    n_steps = int(12.0 / env.dt)
    u = np.zeros((3, 4), dtype=np.float64)
    u_accum = np.zeros(4, dtype=np.float64)
    u_count = 0
    post_fault_err = []
    clearances = []
    latencies_ms = []
    max_ent = float(np.log(len(EFFECTIVENESS_BINS)))

    for step_idx in range(n_steps):
        # 20 Hz belief filter update (every 5 physics steps)
        if step_idx % 5 == 0:
            u_avg = u_accum / max(u_count, 1)
            bf.update(obs[0], u_avg)
            u_accum[:] = 0.0
            u_count = 0

        # 50 Hz control update (every 2 physics steps)
        if step_idx % 2 == 0:
            ref_states, ref_acc = env.get_reference()
            # Healthy agents 1 & 2 run frozen nominal MLP
            u[1:] = mlp_nom.compute_action(obs[1:], ref_states[1:], ref_acc[1:])

            eta_est = bf.effectiveness_vector() if use_belief else None
            conf = float(np.clip(1.0 - bf.entropy / max_ent, 0.0, 1.0)) if use_belief else 0.0

            t0 = time.perf_counter()
            u[0], _ = adapter.compute_action_and_adapt(
                state=obs[0],
                ref_state=ref_states[0],
                ref_acc=ref_acc[0],
                eta_est=eta_est,
                belief_confidence=conf,
                enable_adaptation=enable_adaptation,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        u_accum += u[0]
        u_count += 1
        obs, info = env.step(u)
        clearances.append(info.min_clearance)
        if info.t >= fault.onset_time:
            post_fault_err.append(info.tracking_errors[0])

    # Verify weight L2 ball guardrail was never breached
    for l in range(3):
        dw = np.linalg.norm(mlp_adapt.weights[l] - mlp_adapt.nominal_weights[l])
        assert dw <= adapter.cfg.max_weight_delta + 1e-6

    rmse = float(np.sqrt(np.mean(np.asarray(post_fault_err) ** 2)))
    return rmse, float(np.min(clearances)), float(np.percentile(latencies_ms, 95))


@pytest.mark.parametrize("loss_fraction", [0.50, 0.75, 1.00])
def test_causal_adapter_recovers_better_than_nominal(loss_fraction: float) -> None:
    nom_rmse, _, _ = _eval_single_fault_episode(
        loss_fraction=loss_fraction, enable_adaptation=False, use_belief=False, seed=11
    )
    adapt_rmse, adapt_clr, adapt_p95_ms = _eval_single_fault_episode(
        loss_fraction=loss_fraction, enable_adaptation=True, use_belief=True, seed=11
    )

    assert adapt_rmse < nom_rmse * 0.75, (
        f"Expected causal adapter to significantly beat nominal at {int(loss_fraction*100)}% loss: "
        f"nom={nom_rmse:.4f} m, adapt={adapt_rmse:.4f} m"
    )
    assert adapt_clr > 0.80, f"Clearance breached during adapted recovery: {adapt_clr:.3f} m"
    assert adapt_p95_ms < 5.0, f"50 Hz causal controller exceeded latency budget: {adapt_p95_ms:.3f} ms"
