"""Export detailed step-by-step backend telemetry for the interactive slow-motion HTML inspector.

Runs our actual v2 Integrated closed-loop system (100 Hz Plant, 50 Hz Interventional Causal MLP,
20 Hz 13-Mode Hidden-Thruster Bayes Filter, 10 Hz Active Belief-Space MCTS) and captures every
intermediate calculation (all 9 MCTS action Q-values, all 13 Bayes mode probabilities, all 13 MLP
features, sliding residual, belief deficit, gradient norms, L2 weight deltas, and per-thruster
applied forces) at 20 Hz (dt = 0.05 s) over the key window around fault onset.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from control.causal_adapter import CausalAdapterConfig, CausalLayerAdapter
from control.causal_attribution import DEFAULT_ATTRIBUTION_PATH, load_causal_attribution
from control.mlp_controller import MLPController
from control.pd_controller import extract_body_features
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams, saturate_thrust
from env.faults import FAULT_HYPOTHESES, FaultSpec
from env.formation import FormationConfig, formation_reference, pairwise_distances
from env.simulator import MultiAgentEnv, NoiseConfig
from experiments.run_orbital_stress import (
    ORBITAL_ATTRIB,
    ORBITAL_FORMATION,
    ORBITAL_MCTS,
    ORBITAL_PARAMS,
    ORBITAL_WEIGHTS,
    ensure_orbital_models,
)
from experiments.runner import sample_seed_fault
from planner.active_mcts import (
    ActiveMCTSPlanner,
    MCTSConfig,
    PROBING_PRIMITIVES,
    _MCTSNode,
    _should_probe,
    apply_probing_offset,
)
from planner.belief_filter import BeliefFilterConfig, FaultBeliefFilter, predict_velocity_hypotheses


ACTION_NAMES = [
    "Nominal Hold",
    "Yaw Probe (+0.52)",
    "Yaw Probe (-0.52)",
    "NW Diag + Yaw",
    "SE Diag + Yaw",
    "NE Diag + Yaw",
    "SW Diag + Yaw",
    "North Evade",
    "South Evade",
]


def _plan_with_diagnostics(
    planner: ActiveMCTSPlanner,
    states: np.ndarray,
    belief: np.ndarray,
    ref_s_h: np.ndarray,
    ref_a_h: np.ndarray,
) -> tuple[np.ndarray, bool, dict]:
    """Run identical MCTS logic while also returning per-action Q-values, visits, and gate state."""
    t0 = time.perf_counter()
    agent_state = states[planner.agent_idx]
    nom_ref_0 = ref_s_h[0, planner.agent_idx]
    neighbor_idxs = [i for i in range(states.shape[0]) if i != planner.agent_idx]

    early_exit, need_probe, pos_err = _should_probe(
        agent_state, nom_ref_0, states[neighbor_idxs], belief, planner.cfg
    )

    if early_exit:
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return (
            PROBING_PRIMITIVES[0].copy(),
            False,
            {
                "status": "GATED_OFF",
                "action_idx": 0,
                "action_name": ACTION_NAMES[0],
                "offset": [0.0, 0.0, 0.0],
                "expected_ig": 0.0,
                "w_ig_eff": 0.0,
                "pos_err": round(pos_err, 4),
                "latency_ms": round(lat_ms, 2),
                "actions": [],
            },
        )

    if not need_probe:
        w_ig_eff = 0.0
    else:
        spike_scale = float(np.clip(1.0 - max(0.0, pos_err - 0.25) / planner.cfg.spike_pos_err, 0.25, 1.0))
        w_ig_eff = planner.cfg.w_info_gain * spike_scale

    neighbor_traj = np.zeros((planner.cfg.depth, len(neighbor_idxs), 2), dtype=np.float64)
    for d in range(planner.cfg.depth):
        t_ahead = (d + 1) * planner.cfg.dt_plan
        neighbor_traj[d] = states[neighbor_idxs, 0:2] + states[neighbor_idxs, 3:5] * t_ahead

    root = _MCTSNode()
    root_ig_sum = np.zeros(planner.n_actions, dtype=np.float64)
    root_ig_cnt = np.zeros(planner.n_actions, dtype=np.int32)

    for _ in range(planner.cfg.n_rollouts):
        true_mode = int(planner.rng.choice(planner.n_modes, p=belief))
        curr_state = agent_state.copy()
        curr_belief = belief.copy()
        node = root
        path = [root]
        rewards = []
        first_action = -1
        first_ig = 0.0

        for d in range(planner.cfg.depth):
            if len(node.children) < planner.n_actions:
                for a in range(planner.n_actions):
                    if a not in node.children:
                        action = a
                        node.children[a] = _MCTSNode()
                        break
            else:
                log_n = np.log(node.visits + 1.0)
                best_score = -1e18
                action = 0
                for a, child in node.children.items():
                    score = child.q_value + planner.cfg.ucb_c * np.sqrt(log_n / (child.visits + 1e-9))
                    if score > best_score:
                        best_score = score
                        action = a

            curr_state, curr_belief, rew, ig = planner._simulate_step(
                state=curr_state,
                belief=curr_belief,
                action_idx=action,
                nom_ref=ref_s_h[d, planner.agent_idx],
                nom_acc=ref_a_h[d, planner.agent_idx],
                neighbor_pos=neighbor_traj[d],
                true_mode=true_mode,
                w_ig_eff=w_ig_eff,
            )
            if d == 0:
                first_action = action
                first_ig = ig
            rewards.append(rew)
            node = node.children[action]
            path.append(node)

        G = 0.0
        for idx in range(len(rewards) - 1, -1, -1):
            G = rewards[idx] + planner.cfg.discount * G
            path[idx + 1].visits += 1
            path[idx + 1].total_value += G
        root.visits += 1
        root.total_value += G
        if first_action >= 0:
            root_ig_sum[first_action] += first_ig
            root_ig_cnt[first_action] += 1

    best_action = max(root.children.items(), key=lambda kv: kv[1].q_value)[0]
    exp_ig = float(root_ig_sum[best_action] / max(root_ig_cnt[best_action], 1))
    lat_ms = (time.perf_counter() - t0) * 1000.0

    actions_summary = []
    for a in range(planner.n_actions):
        ch = root.children.get(a)
        vis = ch.visits if ch else 0
        qv = ch.q_value if ch else 0.0
        ig_a = float(root_ig_sum[a] / max(root_ig_cnt[a], 1))
        actions_summary.append(
            {
                "idx": a,
                "name": ACTION_NAMES[a],
                "offset": [round(float(v), 2) for v in PROBING_PRIMITIVES[a]],
                "visits": int(vis),
                "q": round(float(qv), 3),
                "ig": round(ig_a, 3),
            }
        )

    probing_active = (best_action != 0) and (w_ig_eff > 0.0)
    return (
        PROBING_PRIMITIVES[best_action].copy(),
        probing_active,
        {
            "status": "PROBING" if probing_active else ("EVADING" if best_action != 0 else "HOLD"),
            "action_idx": int(best_action),
            "action_name": ACTION_NAMES[best_action],
            "offset": [round(float(v), 2) for v in PROBING_PRIMITIVES[best_action]],
            "expected_ig": round(exp_ig, 3),
            "w_ig_eff": round(w_ig_eff, 2),
            "pos_err": round(pos_err, 4),
            "latency_ms": round(lat_ms, 2),
            "actions": actions_summary,
        },
    )


def record_scenario(
    name: str,
    label: str,
    seed: int,
    params: AgentParams,
    formation: FormationConfig,
    mcts_cfg: MCTSConfig,
    weights_path: Path,
    attrib_path: Path,
    fault: FaultSpec | None = None,
    window_before: float = 1.5,
    window_after: float = 6.0,
) -> dict:
    """Record full multi-layer telemetry at 20 Hz around fault onset."""
    fault = fault if fault is not None else sample_seed_fault(seed)
    t_min = max(0.0, fault.onset_time - window_before)
    t_max = fault.onset_time + window_after
    dt = 0.01
    n_steps = int(np.ceil(t_max / dt))

    env = MultiAgentEnv(dt=dt, params=params, formation=formation, noise=NoiseConfig(), fault=fault, seed=seed)
    obs = env.reset(seed=seed, fault=fault)

    attrib_profile = load_causal_attribution(attrib_path)
    mlp_nom = MLPController.load(weights_path, params=params)
    mlp_a0 = MLPController.load(weights_path, params=params)
    adapter = CausalLayerAdapter(
        mlp_a0,
        cfg=CausalAdapterConfig(selection_mode="interventional_causal"),
        params=params,
        attribution_profile=attrib_profile,
    )
    bf = FaultBeliefFilter(agent_idx=0, params=params, cfg=BeliefFilterConfig())
    bf.reset()
    planner = ActiveMCTSPlanner(agent_idx=0, params=params, mcts_cfg=mcts_cfg, seed=seed + 500)

    B = params.allocation_matrix
    u = np.zeros((3, 4), dtype=np.float64)
    u_accum = np.zeros(4, dtype=np.float64)
    u_count = 0
    active_offset = np.zeros(3, dtype=np.float64)
    probing_flag = False
    last_mcts_diag = {
        "status": "GATED_OFF",
        "action_idx": 0,
        "action_name": ACTION_NAMES[0],
        "offset": [0.0, 0.0, 0.0],
        "expected_ig": 0.0,
        "w_ig_eff": 0.0,
        "pos_err": 0.0,
        "latency_ms": 0.0,
        "actions": [],
    }
    last_ctrl_diag = {}
    last_bf_diag = {}

    max_thr_ent = float(np.log(5.0))
    id_time = None
    frames = []

    for step_idx in range(n_steps):
        # 20 Hz Bayes filter
        if step_idx % 5 == 0:
            u_avg = u_accum / max(u_count, 1)
            prev_s = bf.prev_state.copy() if bf.prev_state is not None else obs[0].copy()
            pred_vels = predict_velocity_hypotheses(
                prev_s, u_avg, bf.cfg.dt, params, B, FAULT_HYPOTHESES, bf.cfg.rk4_substeps
            )
            bf.update(obs[0], u_avg)
            u_accum[:] = 0.0
            u_count = 0

            if id_time is None and env.t >= fault.onset_time and bf.thruster_prob(fault.thruster_idx) > 0.90:
                id_time = round(float(env.t - fault.onset_time), 2)

            top_modes = np.argsort(bf.belief)[::-1][:4]
            last_bf_diag = {
                "marginals": [round(float(x), 4) for x in bf.thruster_marginals],
                "modes_13": [round(float(x), 4) for x in bf.belief],
                "entropy": round(float(bf.thruster_entropy), 3),
                "eta_est": [round(float(x), 3) for x in bf.effectiveness_vector()],
                "localized": int(bf.localized_thruster),
                "localized_prob": round(float(bf.localized_prob), 4),
                "u_used": [round(float(x), 2) for x in u_avg],
                "obs_vel": [round(float(x), 3) for x in obs[0, 3:6]],
                "pred_vel_nom": [round(float(x), 3) for x in pred_vels[0]],
                "pred_vel_map": [round(float(x), 3) for x in pred_vels[int(top_modes[0])]],
                "map_mode": int(top_modes[0]),
            }

        # 10 Hz Active MCTS
        if step_idx % 10 == 0:
            ref_s_h = np.zeros((mcts_cfg.depth, 3, 6), dtype=np.float64)
            ref_a_h = np.zeros((mcts_cfg.depth, 3, 3), dtype=np.float64)
            for d in range(mcts_cfg.depth):
                rs, ra = formation_reference(env.t + d * mcts_cfg.dt_plan, formation)
                ref_s_h[d], ref_a_h[d] = rs, ra
            active_offset, probing_flag, last_mcts_diag = _plan_with_diagnostics(
                planner, obs, bf.belief, ref_s_h, ref_a_h
            )

        # 50 Hz Causal Neural Control
        if step_idx % 2 == 0:
            ref_states, ref_acc = env.get_reference()
            u[1:] = mlp_nom.compute_action(obs[1:], ref_states[1:], ref_acc[1:])
            ref_0 = apply_probing_offset(ref_states[0], active_offset)

            feats = extract_body_features(obs[0], ref_0, ref_acc[0])
            raw_before, cache = mlp_a0.forward(feats, return_cache=True)
            eta_est = bf.effectiveness_vector()
            conf = float(np.clip(1.0 - bf.thruster_entropy / max_thr_ent, 0.0, 1.0))

            # Compute breakdown terms for transparent UI inspection
            sx = float(feats[2]) + adapter.cfg.lambda_pos * float(feats[0])
            sy = float(feats[3]) + adapter.cfg.lambda_pos * float(feats[1])
            s_psi = float(feats[5]) + adapter.cfg.lambda_yaw * float(feats[4])
            dw_track = [adapter.cfg.k_force * sx, adapter.cfg.k_force * sy, adapter.cfg.k_torque * s_psi]

            # Nominal anchor wrench vs estimated actual wrench
            xn = cache["x_norm"]
            h1_n = np.tanh(xn @ mlp_a0.nominal_weights[0] + mlp_a0.nominal_biases[0])
            h2_n = np.tanh(h1_n @ mlp_a0.nominal_weights[1] + mlp_a0.nominal_biases[1])
            u_nom = saturate_thrust(h2_n @ mlp_a0.nominal_weights[2] + mlp_a0.nominal_biases[2], params.u_max)
            B_eff = B * eta_est[None, :]
            dw_def = ((B @ u_nom) - (B_eff @ saturate_thrust(raw_before, params.u_max))) * (
                adapter.cfg.belief_deficit_gain * conf
            )

            t0_c = time.perf_counter()
            u[0], diag = adapter.compute_action_and_adapt(
                state=obs[0],
                ref_state=ref_0,
                ref_acc=ref_acc[0],
                eta_est=eta_est,
                belief_confidence=conf,
                localized_thruster=bf.localized_thruster,
                enable_adaptation=True,
            )
            c_ms = (time.perf_counter() - t0_c) * 1000.0

            layer_deltas = [
                round(float(np.hypot(
                    np.linalg.norm(mlp_a0.weights[l] - mlp_a0.nominal_weights[l]),
                    np.linalg.norm(mlp_a0.biases[l] - mlp_a0.nominal_biases[l]),
                )), 4)
                for l in range(3)
            ]

            last_ctrl_diag = {
                "selected_layer": int(diag.selected_layer),
                "adapted": bool(diag.adapted),
                "causal_scores": [round(float(x), 4) for x in adapter.static_causal_scores],
                "per_thr_winners": adapter.per_thruster_layers,
                "sliding": [round(sx, 3), round(sy, 3), round(s_psi, 3)],
                "sliding_norm": round(float(diag.sliding_norm), 3),
                "dw_track": [round(float(x), 3) for x in dw_track],
                "dw_deficit": [round(float(x), 3) for x in dw_def],
                "layer_deltas": layer_deltas,
                "max_delta_cap": float(adapter.cfg.max_weight_delta),
                "u_nom": [round(float(x), 2) for x in u_nom],
                "u_cmd": [round(float(x), 2) for x in u[0]],
                "h1_norm": round(float(np.linalg.norm(cache["h1"])), 2),
                "h2_norm": round(float(np.linalg.norm(cache["h2"])), 2),
                "feats_ep_ev": [round(float(x), 3) for x in feats[0:6]],
                "latency_ms": round(c_ms, 3),
            }

        u_accum += u[0]
        u_count += 1
        obs, info = env.step(u)

        # Record a snapshot at 20 Hz inside [t_min, t_max]
        if step_idx % 5 == 0 and info.t >= t_min:
            ref_now, _ = env.get_reference()
            probe_now = apply_probing_offset(ref_now[0], active_offset)
            eta_true = info.effectiveness[0]
            u_eff = u[0] * eta_true
            wrench_true = B @ u_eff
            pw = pairwise_distances(env.states)

            frames.append(
                {
                    "t": round(float(info.t), 2),
                    "fault_on": bool(info.fault_active),
                    "states": [[round(float(v), 4) for v in env.states[i]] for i in range(3)],
                    "obs_a1": [round(float(v), 4) for v in obs[0]],
                    "refs": [[round(float(v), 4) for v in ref_now[i, 0:3]] for i in range(3)],
                    "probe_ref": [round(float(v), 4) for v in probe_now[0:3]],
                    "probing": bool(probing_flag),
                    "errors": [round(float(x), 4) for x in info.tracking_errors],
                    "pairwise": [round(float(x), 3) for x in pw],
                    "min_clr": round(float(info.min_clearance), 3),
                    "plant": {
                        "eta_true": [round(float(x), 3) for x in eta_true],
                        "u_cmd": [round(float(x), 2) for x in u[0]],
                        "u_actual": [round(float(x), 2) for x in u_eff],
                        "wrench": [round(float(x), 3) for x in wrench_true],
                        "disturbance": [params.disturbance_x, params.disturbance_y],
                    },
                    "bayes": last_bf_diag,
                    "mcts": last_mcts_diag,
                    "ctrl": last_ctrl_diag,
                }
            )

    return {
        "id": name,
        "label": label,
        "seed": seed,
        "fault": {
            "thruster_idx": int(fault.thruster_idx),
            "onset_time": round(float(fault.onset_time), 2),
            "loss_pct": round(float(fault.loss_fraction * 100.0), 1),
            "true_eta": round(float(fault.effectiveness), 3),
        },
        "d_min": float(formation.d_min),
        "spacing": float(formation.spacing),
        "id_time_s": id_time,
        "frames": frames,
    }


def main() -> None:
    ensure_orbital_models()
    out_dir = Path(r"C:\Users\adamm\.gemini\antigravity\brain\e3e59fed-64e2-4844-b375-b1b2b67d6977\scratch")
    out_dir.mkdir(parents=True, exist_ok=True)

    sc_orbital = record_scenario(
        name="orbital",
        label="Orbital Station-Keeping (Zero Wind, Tight 0.92 m, Seed 12)",
        seed=12,
        params=ORBITAL_PARAMS,
        formation=ORBITAL_FORMATION,
        mcts_cfg=ORBITAL_MCTS,
        weights_path=ORBITAL_WEIGHTS,
        attrib_path=ORBITAL_ATTRIB,
    )
    sc_windy = record_scenario(
        name="agile_wind",
        label="Agile Cross-Flow Flight (1.77 N Wind, Seed 49 — Hidden T0 89.4% Loss)",
        seed=49,
        params=AgentParams(),
        formation=FormationConfig(),
        mcts_cfg=MCTSConfig(),
        weights_path=DEFAULT_WEIGHTS_PATH,
        attrib_path=DEFAULT_ATTRIBUTION_PATH,
    )

    payload = {"scenarios": [sc_orbital, sc_windy]}
    out_path = out_dir / "inspector_data.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported {len(sc_orbital['frames'])} orbital frames + {len(sc_windy['frames'])} windy frames -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Orbital: T{sc_orbital['fault']['thruster_idx']} {sc_orbital['fault']['loss_pct']}% loss @ {sc_orbital['fault']['onset_time']}s -> ID in {sc_orbital['id_time_s']}s")
    print(f"  Windy:   T{sc_windy['fault']['thruster_idx']} {sc_windy['fault']['loss_pct']}% loss @ {sc_windy['fault']['onset_time']}s -> ID in {sc_windy['id_time_s']}s")


if __name__ == "__main__":
    main()
