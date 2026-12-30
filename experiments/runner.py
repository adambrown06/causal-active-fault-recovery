"""Closed-loop multi-rate episode runner (lag-free 50 Hz ref + hidden-thruster localization).

Architecture & rates:
  - 100 Hz Plant:   3-agent planar rigid-body RK4 dynamics (`env/simulator.py`)
  -  50 Hz Control: Causal MLP layer adapter (`control/causal_adapter.py`) receiving LIVE 50 Hz ref
  -  20 Hz Filter:  13-mode hidden-thruster Bayes filter (`planner/belief_filter.py`)
  -  10 Hz Planner: Belief-space MCTS or Random Probing outputting ONLY a [dx, dy, dpsi] offset
                    applied on top of the LIVE 50 Hz reference (zero 10 Hz staircase lag).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from control.causal_adapter import CausalAdapterConfig, CausalLayerAdapter
from control.causal_attribution import DEFAULT_ATTRIBUTION_PATH, load_causal_attribution
from control.mlp_controller import MLPController
from control.rls_allocator import RLSAllocatorConfig, RLSControlAllocator
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams
from env.faults import FaultSpec, sample_fault
from env.formation import FormationConfig, formation_reference
from env.simulator import MultiAgentEnv, NoiseConfig
from planner.active_mcts import (
    ActiveMCTSPlanner,
    MCTSConfig,
    RandomProbingPlanner,
    apply_probing_offset,
)
from planner.belief_filter import BeliefFilterConfig, FaultBeliefFilter


ABLATION_MODES = (
    "nominal",
    "rls_alloc",
    "passive_adaptive",
    "random_probing",
    "active_only",
    "integrated",
)


@dataclass
class EpisodeMetrics:
    """Quantitative metrics for a single randomized hidden-thruster trial."""

    seed: int
    ablation: str
    fault_thruster_idx: int
    fault_onset_s: float
    fault_loss_fraction: float
    time_to_id_s: float           # Time until true thruster marginal P(T_true) > 0.90
    identified: bool              # Whether P(T_true) > 0.90 within post-fault window
    formation_rmse_m: float       # 3-agent RMSE over 15 s post-fault window
    agent0_rmse_m: float          # Faulted agent RMSE over 15 s post-fault window
    final_3s_err_m: float         # Faulted agent RMSE over final 3 s
    min_clearance_m: float        # Worst inter-agent clearance across episode
    clearance_violation: bool     # Any step < d_min (0.80 m)
    recovered: bool               # final_3s_err <= 0.25 m AND zero clearance violations
    planner_p95_ms: float
    controller_p95_ms: float
    filter_pruned_steps: int = 0  # Count of 10 Hz MCTS calls where >=1 root action was pruned
    total_plan_steps: int = 0     # Total 10 Hz planner calls in episode


@dataclass
class EpisodeTrace:
    """Full time-series trace for plotting and video rendering."""

    metrics: EpisodeMetrics
    times: np.ndarray               # (T,)
    states: np.ndarray              # (T, 3, 6) true states
    ref_states: np.ndarray          # (T, 3, 6) live nominal references
    probing_refs: np.ndarray        # (T, 6) live ref + probing offset for Agent 0
    thruster_marginals: np.ndarray  # (T, 5) [P(Nom), P(T0), P(T1), P(T2), P(T3)]
    min_clearances: np.ndarray      # (T,)
    tracking_errors: np.ndarray     # (T, 3)
    selected_layers: np.ndarray     # (T,)
    probing_active: np.ndarray      # (T,) bool


def _horizon_refs(t: float, depth: int, dt_plan: float, cfg: FormationConfig) -> tuple[np.ndarray, np.ndarray]:
    ref_s = np.zeros((depth, 3, 6), dtype=np.float64)
    ref_a = np.zeros((depth, 3, 3), dtype=np.float64)
    for d in range(depth):
        rs, ra = formation_reference(t + d * dt_plan, cfg)
        ref_s[d] = rs
        ref_a[d] = ra
    return ref_s, ref_a


def sample_seed_fault(seed: int) -> FaultSpec:
    """Deterministic hidden-thruster fault draw so all 5 arms face identical faults."""
    rng = np.random.default_rng(10000 + seed)
    return sample_fault(
        rng,
        agent_idx=0,
        thruster_idx=None,  # Randomly sample T0..T3 (hidden from filter and planner)
        onset_range=(2.5, 4.5),
        loss_range=(0.30, 1.00),
    )


def run_episode(
    ablation: str,
    seed: int = 0,
    fault: FaultSpec | None = None,
    post_fault_window: float = 15.0,
    record_trace: bool = False,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
    mcts_cfg: MCTSConfig | None = None,
    adapter_cfg: CausalAdapterConfig | None = None,
    belief_cfg: BeliefFilterConfig | None = None,
    weights_path=DEFAULT_WEIGHTS_PATH,
    attribution_path=DEFAULT_ATTRIBUTION_PATH,
    init_pos_jitter: float = 0.03,
) -> EpisodeMetrics | EpisodeTrace:
    """Execute one closed-loop episode under one of the 5 ablation arms."""
    if ablation not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation '{ablation}'. Must be one of {ABLATION_MODES}.")

    use_rls = ablation == "rls_alloc"
    use_mcts = ablation in ("active_only", "integrated")
    use_random_probe = ablation == "random_probing"
    use_adapt = ablation in ("passive_adaptive", "random_probing", "integrated")

    params = params or AgentParams()
    formation = formation or FormationConfig()
    mcts_cfg = mcts_cfg or MCTSConfig()
    adapter_cfg = adapter_cfg or CausalAdapterConfig()
    belief_cfg = belief_cfg or BeliefFilterConfig()
    fault = fault if fault is not None else sample_seed_fault(seed)

    total_duration = fault.onset_time + post_fault_window
    dt = 0.01
    n_steps = int(np.ceil(total_duration / dt))

    env = MultiAgentEnv(
        dt=dt,
        params=params,
        formation=formation,
        noise=NoiseConfig(),
        fault=fault,
        seed=seed,
    )
    obs = env.reset(seed=seed, fault=fault, init_pos_jitter=init_pos_jitter)

    mlp_nom = MLPController.load(weights_path, params=params)
    mlp_a0 = MLPController.load(weights_path, params=params)
    attrib_profile = load_causal_attribution(attribution_path)
    adapter = CausalLayerAdapter(
        mlp_a0,
        cfg=adapter_cfg,
        params=params,
        attribution_profile=attrib_profile,
    )

    # Hidden-thruster 13-mode Bayes filter (never receives fault.thruster_idx)
    bf = FaultBeliefFilter(agent_idx=0, params=params, cfg=belief_cfg)
    bf.reset()

    rls_ctrl = RLSControlAllocator(params=params, cfg=RLSAllocatorConfig()) if use_rls else None

    mcts_planner = ActiveMCTSPlanner(
        agent_idx=0,
        params=params,
        mcts_cfg=mcts_cfg,
        belief_cfg=belief_cfg,
        seed=seed + 500,
    )
    rand_planner = RandomProbingPlanner(agent_idx=0, mcts_cfg=mcts_cfg, seed=seed + 700)

    u = np.zeros((3, 4), dtype=np.float64)
    u_accum = np.zeros(4, dtype=np.float64)
    u_count = 0

    # Key fix: store ONLY the [dx, dy, dpsi] probing offset at 10 Hz, applied to LIVE 50 Hz ref
    active_offset = np.zeros(3, dtype=np.float64)
    probing_flag = False
    last_selected_layer = -1

    max_thr_ent = float(np.log(5.0))
    time_to_id = post_fault_window
    identified = False

    planner_lat_ms: list[float] = []
    ctrl_lat_ms: list[float] = []
    filter_pruned_steps = 0
    total_plan_steps = 0
    post_fault_sq_err: list[np.ndarray] = []
    final_3s_err: list[float] = []
    min_clr = float("inf")
    any_violation = False

    if record_trace:
        tr_times = np.zeros(n_steps, dtype=np.float64)
        tr_states = np.zeros((n_steps, 3, 6), dtype=np.float64)
        tr_refs = np.zeros((n_steps, 3, 6), dtype=np.float64)
        tr_probes = np.zeros((n_steps, 6), dtype=np.float64)
        tr_margs = np.zeros((n_steps, 5), dtype=np.float64)
        tr_clrs = np.zeros(n_steps, dtype=np.float64)
        tr_errs = np.zeros((n_steps, 3), dtype=np.float64)
        tr_layers = np.full(n_steps, -1, dtype=np.int32)
        tr_probing = np.zeros(n_steps, dtype=bool)

    for step_idx in range(n_steps):
        # 20 Hz Bayes fault belief filter (every 5 physics steps)
        if step_idx % 5 == 0:
            u_avg = u_accum / max(u_count, 1)
            bf.update(obs[0], u_avg)
            if rls_ctrl is not None:
                rls_ctrl.update_estimate(obs[0], u_avg)
            u_accum[:] = 0.0
            u_count = 0
            if (not identified) and env.t >= fault.onset_time:
                if bf.thruster_prob(fault.thruster_idx) > 0.90:
                    time_to_id = float(env.t - fault.onset_time)
                    identified = True

        # 10 Hz Outer Planner (every 10 physics steps) -> outputs probing OFFSET only
        if (use_mcts or use_random_probe) and step_idx % 10 == 0:
            ref_s_h, ref_a_h = _horizon_refs(env.t, mcts_cfg.depth, mcts_cfg.dt_plan, formation)
            t0 = time.perf_counter()
            if use_mcts:
                plan_res = mcts_planner.plan(obs, bf.belief, ref_s_h, ref_a_h)
            else:
                plan_res = rand_planner.plan(obs, bf.belief, ref_s_h, ref_a_h)
            planner_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            active_offset = plan_res.probing_offset
            probing_flag = plan_res.probing_active
            total_plan_steps += 1
            if plan_res.n_pruned_actions > 0:
                filter_pruned_steps += 1

        # 50 Hz Inner Control Loop (every 2 physics steps) -> ALWAYS uses LIVE 50 Hz reference
        if step_idx % 2 == 0:
            ref_states, ref_acc = env.get_reference()
            u[1:] = mlp_nom.compute_action(obs[1:], ref_states[1:], ref_acc[1:])

            ref_0 = (
                apply_probing_offset(ref_states[0], active_offset)
                if (use_mcts or use_random_probe)
                else ref_states[0]
            )
            eta_est = bf.effectiveness_vector()
            conf = float(np.clip(1.0 - bf.thruster_entropy / max_thr_ent, 0.0, 1.0))

            t0 = time.perf_counter()
            if rls_ctrl is not None:
                u[0] = rls_ctrl.compute_action(obs[0], ref_0, ref_acc[0])
                last_selected_layer = -1
            else:
                u[0], diag = adapter.compute_action_and_adapt(
                    state=obs[0],
                    ref_state=ref_0,
                    ref_acc=ref_acc[0],
                    eta_est=eta_est,
                    belief_confidence=conf,
                    localized_thruster=bf.localized_thruster,
                    enable_adaptation=use_adapt,
                )
                last_selected_layer = diag.selected_layer
            ctrl_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        u_accum += u[0]
        u_count += 1
        obs, info = env.step(u)

        if info.min_clearance < min_clr:
            min_clr = info.min_clearance
        if info.clearance_violation:
            any_violation = True

        if info.t >= fault.onset_time:
            post_fault_sq_err.append(info.tracking_errors**2)
            if info.t >= total_duration - 3.0:
                final_3s_err.append(float(info.tracking_errors[0]))

        if record_trace:
            ref_now, _ = env.get_reference()
            tr_times[step_idx] = info.t
            tr_states[step_idx] = env.states
            tr_refs[step_idx] = ref_now
            tr_probes[step_idx] = (
                apply_probing_offset(ref_now[0], active_offset)
                if (use_mcts or use_random_probe)
                else ref_now[0]
            )
            tr_margs[step_idx] = bf.thruster_marginals
            tr_clrs[step_idx] = info.min_clearance
            tr_errs[step_idx] = info.tracking_errors
            tr_layers[step_idx] = last_selected_layer
            tr_probing[step_idx] = probing_flag

    sq_arr = np.asarray(post_fault_sq_err, dtype=np.float64)
    formation_rmse = float(np.sqrt(np.mean(sq_arr)))
    agent0_rmse = float(np.sqrt(np.mean(sq_arr[:, 0])))
    final_err = float(np.sqrt(np.mean(np.asarray(final_3s_err, dtype=np.float64) ** 2)))
    recovered = (final_err <= 0.25) and (not any_violation)

    metrics = EpisodeMetrics(
        seed=seed,
        ablation=ablation,
        fault_thruster_idx=fault.thruster_idx,
        fault_onset_s=fault.onset_time,
        fault_loss_fraction=fault.loss_fraction,
        time_to_id_s=time_to_id,
        identified=identified,
        formation_rmse_m=formation_rmse,
        agent0_rmse_m=agent0_rmse,
        final_3s_err_m=final_err,
        min_clearance_m=min_clr,
        clearance_violation=any_violation,
        recovered=recovered,
        planner_p95_ms=float(np.percentile(planner_lat_ms, 95)) if planner_lat_ms else 0.0,
        controller_p95_ms=float(np.percentile(ctrl_lat_ms, 95)) if ctrl_lat_ms else 0.0,
        filter_pruned_steps=filter_pruned_steps,
        total_plan_steps=total_plan_steps,
    )

    if not record_trace:
        return metrics

    return EpisodeTrace(
        metrics=metrics,
        times=tr_times,
        states=tr_states,
        ref_states=tr_refs,
        probing_refs=tr_probes,
        thruster_marginals=tr_margs,
        min_clearances=tr_clrs,
        tracking_errors=tr_errs,
        selected_layers=tr_layers,
        probing_active=tr_probing,
    )
