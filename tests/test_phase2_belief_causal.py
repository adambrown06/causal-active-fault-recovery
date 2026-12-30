"""Phase 2 verification tests: 13-mode hidden-thruster Bayes filter & interventional causal adapter."""

from __future__ import annotations

import time
import numpy as np
import pytest

from control.causal_adapter import LAYER_SELECTION_MODES, CausalAdapterConfig, CausalLayerAdapter
from control.causal_attribution import DEFAULT_ATTRIBUTION_PATH, load_causal_attribution
from control.mlp_controller import MLPController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams, rk4_step
from env.faults import FAULT_HYPOTHESES, N_HYPOTHESES, FaultSpec
from env.simulator import MultiAgentEnv, NoiseConfig
from planner.belief_filter import (
    BeliefFilterConfig,
    FaultBeliefFilter,
    bayes_update_from_transition,
    build_transition_matrix,
)


@pytest.mark.parametrize("hidden_thruster", [0, 1, 2, 3])
def test_hidden_thruster_belief_filter_localizes_each_thruster(hidden_thruster: int) -> None:
    params = AgentParams()
    fault = FaultSpec(agent_idx=0, thruster_idx=hidden_thruster, onset_time=0.0, loss_fraction=0.80)
    rng = np.random.default_rng(7 + hidden_thruster)

    bf = FaultBeliefFilter(agent_idx=0, params=params)
    state = np.zeros(6, dtype=np.float64)
    eta = fault.effectiveness_vector
    bf.update(state, np.zeros(4))

    # Multi-axis excitation across all 4 thrusters
    for k in range(25):
        u = np.array([2.5 * np.sin(0.5 * k + 0.3), 2.5 * np.cos(0.4 * k), -2.2 * np.sin(0.7 * k), 2.0], dtype=np.float64)
        for _ in range(5):
            state = rk4_step(state, u, eta, 0.01, params=params)
        obs = state.copy()
        obs[3:5] += rng.normal(0.0, 0.015, size=2)
        obs[5] += rng.normal(0.0, 0.012)
        bf.update(obs, u)

    assert bf.localized_thruster == hidden_thruster, (
        f"Failed to localize hidden thruster T{hidden_thruster}: got T{bf.localized_thruster}, margs={bf.thruster_marginals}"
    )
    assert bf.thruster_prob(hidden_thruster) > 0.90


def test_belief_filter_batch_update_shape_13_modes() -> None:
    params = AgentParams()
    cfg = BeliefFilterConfig()
    T = build_transition_matrix(N_HYPOTHESES, cfg.stay_prob)

    batch = 60
    beliefs = np.full((batch, N_HYPOTHESES), 1.0 / N_HYPOTHESES, dtype=np.float64)
    prev_states = np.zeros((batch, 6), dtype=np.float64)
    u_cmds = np.ones((batch, 4), dtype=np.float64) * 2.0
    curr_states = rk4_step(prev_states, u_cmds, np.ones((batch, 4)), cfg.dt, params=params)

    post = bayes_update_from_transition(
        belief=beliefs,
        prev_state=prev_states,
        u_cmd=u_cmds,
        curr_state=curr_states,
        params=params,
        alloc_matrix=params.allocation_matrix,
        cfg=cfg,
        transition_matrix=T,
        hypotheses=FAULT_HYPOTHESES,
    )
    assert post.shape == (batch, N_HYPOTHESES)
    assert np.allclose(np.sum(post, axis=-1), 1.0, atol=1e-6)
    assert np.all(np.argmax(post, axis=-1) == 0)


def test_interventional_causal_attribution_profile_valid() -> None:
    prof = load_causal_attribution(DEFAULT_ATTRIBUTION_PATH)
    assert prof["method"] == "offline_interventional_weight_perturbation"
    assert len(prof["overall_causal_scores"]) == 3
    assert prof["selected_layer"] in (0, 1, 2)
    assert len(prof["selected_layer_per_thruster"]) == 4


@pytest.mark.parametrize("loss_fraction", [0.50, 0.75, 1.00])
def test_interventional_causal_adapter_beats_nominal(loss_fraction: float) -> None:
    fault = FaultSpec(agent_idx=0, thruster_idx=2, onset_time=2.0, loss_fraction=loss_fraction)

    def eval_ep(enable_adapt: bool) -> tuple[float, float, float]:
        env = MultiAgentEnv(dt=0.01, noise=NoiseConfig(), fault=fault, seed=11)
        obs = env.reset(seed=11, fault=fault)
        mlp_nom = MLPController.load(DEFAULT_WEIGHTS_PATH)
        mlp_a0 = MLPController.load(DEFAULT_WEIGHTS_PATH)
        adapter = CausalLayerAdapter(mlp_a0, cfg=CausalAdapterConfig(selection_mode="interventional_causal"))
        bf = FaultBeliefFilter(agent_idx=0)
        bf.reset()

        u = np.zeros((3, 4), dtype=np.float64)
        u_acc = np.zeros(4, dtype=np.float64)
        u_cnt = 0
        errs, clrs, lats = [], [], []
        max_ent = float(np.log(5.0))

        for k in range(int(12.0 / env.dt)):
            if k % 5 == 0:
                bf.update(obs[0], u_acc / max(u_cnt, 1))
                u_acc[:] = 0.0
                u_cnt = 0
            if k % 2 == 0:
                rs, ra = env.get_reference()
                u[1:] = mlp_nom.compute_action(obs[1:], rs[1:], ra[1:])
                conf = float(np.clip(1.0 - bf.thruster_entropy / max_ent, 0.0, 1.0))
                t0 = time.perf_counter()
                u[0], _ = adapter.compute_action_and_adapt(
                    obs[0],
                    rs[0],
                    ra[0],
                    eta_est=bf.effectiveness_vector(),
                    belief_confidence=conf,
                    localized_thruster=bf.localized_thruster,
                    enable_adaptation=enable_adapt,
                )
                lats.append((time.perf_counter() - t0) * 1000.0)
            u_acc += u[0]
            u_cnt += 1
            obs, info = env.step(u)
            clrs.append(info.min_clearance)
            if info.t >= fault.onset_time:
                errs.append(info.tracking_errors[0])

        for l in range(3):
            dw = np.linalg.norm(mlp_a0.weights[l] - mlp_a0.nominal_weights[l])
            assert dw <= adapter.cfg.max_weight_delta + 1e-6

        return float(np.sqrt(np.mean(np.asarray(errs) ** 2))), float(np.min(clrs)), float(np.percentile(lats, 95))

    nom_rmse, _, _ = eval_ep(False)
    adapt_rmse, adapt_clr, adapt_p95 = eval_ep(True)
    assert adapt_rmse < nom_rmse * 0.65
    assert adapt_clr > 0.80
    assert adapt_p95 < 5.0


def test_all_layer_selection_modes_execute_cleanly() -> None:
    mlp = MLPController.load(DEFAULT_WEIGHTS_PATH)
    s = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    r = np.array([0.4, -0.3, 0.1, 0.0, 0.0, 0.0])
    for mode in LAYER_SELECTION_MODES:
        mlp.reset_to_nominal()
        ad = CausalLayerAdapter(mlp, cfg=CausalAdapterConfig(selection_mode=mode))
        u, diag = ad.compute_action_and_adapt(s, r, localized_thruster=1, enable_adaptation=True)
        assert u.shape == (4,)
        assert diag.adapted


def test_run_episode_honors_custom_attribution_path() -> None:
    """Regression test: orbital runs must never silently fall back to the windy attribution JSON."""
    from experiments.run_orbital_stress import ORBITAL_ATTRIB, ORBITAL_FORMATION, ORBITAL_MCTS, ORBITAL_PARAMS, ORBITAL_WEIGHTS
    from experiments.runner import EpisodeTrace, run_episode

    fault = FaultSpec(agent_idx=0, thruster_idx=1, onset_time=2.0, loss_fraction=0.80)
    tr = run_episode(
        ablation="passive_adaptive",
        seed=0,
        fault=fault,
        post_fault_window=3.0,
        record_trace=True,
        params=ORBITAL_PARAMS,
        formation=ORBITAL_FORMATION,
        mcts_cfg=ORBITAL_MCTS,
        weights_path=ORBITAL_WEIGHTS,
        attribution_path=ORBITAL_ATTRIB,
        init_pos_jitter=0.015,
    )
    assert isinstance(tr, EpisodeTrace)
    # In orbital_causal_attribution.json, T1 winner is Layer 0 (Layer 1 in 1-based naming),
    # whereas in the windy profile T1 winner is Layer 2 (Layer 3 in 1-based naming).
    post_layers = tr.selected_layers[tr.times >= 2.5]
    adapted_layers = post_layers[post_layers >= 0]
    assert len(adapted_layers) > 0
    assert np.any(adapted_layers == 0), (
        f"Expected Layer 0 from orbital_causal_attribution.json for T1, got {np.unique(adapted_layers)}"
    )
