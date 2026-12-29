"""Closed-loop multi-rate episode runner coupling 10 Hz MCTS, 20 Hz Bayes filter, 50 Hz causal MLP, and 100 Hz plant."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np

from control.causal_adapter import CausalAdapterConfig, CausalLayerAdapter
from control.mlp_controller import MLPController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams
from env.faults import EFFECTIVENESS_BINS, FaultSpec, sample_fault
from env.formation import FormationConfig, formation_reference
from env.simulator import MultiAgentEnv, NoiseConfig
from planner.active_mcts import ActiveMCTSPlanner, MCTSConfig
from planner.belief_filter import BeliefFilterConfig, FaultBeliefFilter


ABLATION_MODES = ("nominal", "passive_adaptive", "active_only", "integrated")


@dataclass
class EpisodeMetrics:
    """Quantitative metrics for a single randomized trial."""

    seed: int
    ablation: str
    fault_onset_s: float
    fault_loss_fraction: float
    true_bin_idx: int
    time_to_id_s: float
    identified: bool
    formation_rmse_m: float
    agent0_rmse_m: float
    final_3s_err_m: float
    min_clearance_m: float
    clearance_violation: bool
    recovered: bool
    planner_p95_ms: float
    controller_p95_ms: float


@dataclass
class EpisodeTrace:
    """Full time-series trace for plotting and side-by-side MP4 video rendering."""

    metrics: EpisodeMetrics
    times: np.ndarray               # (T,)
    states: np.ndarray              # (T, 3, 6) true states
    ref_states: np.ndarray          # (T, 3, 6) nominal formation references
    probing_refs: np.ndarray        # (T, 6) planner reference for Agent 0
    beliefs: np.ndarray             # (T, 5) posterior over effectiveness bins
    min_clearances: np.ndarray      # (T,)
    tracking_errors: np.ndarray     # (T, 3)
    selected_layers: np.ndarray     # (T,) -1 if not adapted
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
    """Deterministic fault draw for a given trial seed so all 4 ablations face identical faults."""
    rng = np.random.default_rng(10000 + seed)
    return sample_fault(
        rng,
        agent_idx=0,
        thruster_idx=0,
        onset_range=(2.5, 4.5),
        loss_range=(0.30, 1.00),
        snap_to_bins=False,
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
) -> EpisodeMetrics | EpisodeTrace:
    """Execute one closed-loop episode under the specified ablation mode."""
    if ablation not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation '{ablation}'. Must be one of {ABLATION_MODES}.")

    use_mcts = ablation in ("active_only", "integrated")
    use_adapt = ablation in ("passive_adaptive", "integrated")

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
    obs = env.reset(seed=seed, fault=fault)

    mlp_nom = MLPController.load(weights_path, params=params)
    mlp_a0 = MLPController.load(weights_path, params=params)
    adapter = CausalLayerAdapter(mlp_a0, cfg=adapter_cfg, params=params)
    bf = FaultBeliefFilter(agent_idx=0, thruster_idx=fault.thruster_idx, params=params, cfg=belief_cfg)
    bf.reset()
    planner = ActiveMCTSPlanner(
        agent_idx=0,
        thruster_idx=fault.thruster_idx,
        params=params,
        mcts_cfg=mcts_cfg,
        belief_cfg=belief_cfg,
        seed=seed + 500,
    )

    u = np.zeros((3, 4), dtype=np.float64)
    u_accum = np.zeros(4, dtype=np.float64)
    u_count = 0
    active_ref_0: np.ndarray | None = None
    probing_flag = False
    last_selected_layer = -1

    max_ent = float(np.log(len(EFFECTIVENESS_BINS)))
    time_to_id = post_fault_window
    identified = False

    planner_lat_ms: list[float] = []
    ctrl_lat_ms: list[float] = []
    post_fault_sq_err: list[np.ndarray] = []
    final_3s_err: list[float] = []
    min_clr = float("inf")
    any_violation = False

    if record_trace:
        tr_times = np.zeros(n_steps, dtype=np.float64)
        tr_states = np.zeros((n_steps, 3, 6), dtype=np.float64)
        tr_refs = np.zeros((n_steps, 3, 6), dtype=np.float64)
        tr_probes = np.zeros((n_steps, 6), dtype=np.float64)
        tr_beliefs = np.zeros((n_steps, len(EFFECTIVENESS_BINS)), dtype=np.float64)
        tr_clrs = np.zeros(n_steps, dtype=np.float64)
        tr_errs = np.zeros((n_steps, 3), dtype=np.float64)
        tr_layers = np.full(n_steps, -1, dtype=np.int32)
        tr_probing = np.zeros(n_steps, dtype=bool)

    for step_idx in range(n_steps):
        # 20 Hz Bayes fault belief filter (every 5 physics steps)
        if step_idx % 5 == 0:
            u_avg = u_accum / max(u_count, 1)
            bf.update(obs[0], u_avg)
            u_accum[:] = 0.0
            u_count = 0
            if (not identified) and env.t >= fault.onset_time:
                if bf.belief[fault.true_bin_idx if hasattr(fault, "true_bin_idx") else fault.true_bin_index] > 0.90:
                    time_to_id = float(env.t - fault.onset_time)
                    identified = True

        # 10 Hz Active Belief-Space MCTS outer planner (every 10 physics steps)
        if use_mcts and step_idx % 10 == 0:
            ref_s_h, ref_a_h = _horizon_refs(env.t, mcts_cfg.depth, mcts_cfg.dt_plan, formation)
            t0 = time.perf_counter()
            plan_res = planner.plan(obs, bf.belief, ref_s_h, ref_a_h)
            planner_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            active_ref_0 = plan_res.ref_state
            probing_flag = plan_res.probing_active

        # 50 Hz Inner Control Loop (every 2 physics steps)
        if step_idx % 2 == 0:
            ref_states, ref_acc = env.get_reference()
            # Healthy agents 1 & 2 track nominal formation with frozen MLP
            u[1:] = mlp_nom.compute_action(obs[1:], ref_states[1:], ref_acc[1:])

            ref_0 = active_ref_0 if (use_mcts and active_ref_0 is not None) else ref_states[0]
            eta_est = bf.effectiveness_vector()
            conf = float(np.clip(1.0 - bf.entropy / max_ent, 0.0, 1.0))

            t0 = time.perf_counter()
            u[0], diag = adapter.compute_action_and_adapt(
                state=obs[0],
                ref_state=ref_0,
                ref_acc=ref_acc[0],
                eta_est=eta_est,
                belief_confidence=conf,
                enable_adaptation=use_adapt,
            )
            ctrl_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            last_selected_layer = diag.selected_layer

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
            tr_probes[step_idx] = active_ref_0 if (use_mcts and active_ref_0 is not None) else ref_now[0]
            tr_beliefs[step_idx] = bf.belief
            tr_clrs[step_idx] = info.min_clearance
            tr_errs[step_idx] = info.tracking_errors
            tr_layers[step_idx] = last_selected_layer
            tr_probing[step_idx] = probing_flag

    sq_arr = np.asarray(post_fault_sq_err, dtype=np.float64)  # (T_post, 3)
    formation_rmse = float(np.sqrt(np.mean(sq_arr)))
    agent0_rmse = float(np.sqrt(np.mean(sq_arr[:, 0])))
    final_err = float(np.sqrt(np.mean(np.asarray(final_3s_err, dtype=np.float64) ** 2)))
    recovered = (final_err <= 0.25) and (not any_violation)

    metrics = EpisodeMetrics(
        seed=seed,
        ablation=ablation,
        fault_onset_s=fault.onset_time,
        fault_loss_fraction=fault.loss_fraction,
        true_bin_idx=fault.true_bin_index,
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
    )

    if not record_trace:
        return metrics

    return EpisodeTrace(
        metrics=metrics,
        times=tr_times,
        states=tr_states,
        ref_states=tr_refs,
        probing_refs=tr_probes,
        beliefs=tr_beliefs,
        min_clearances=tr_clrs,
        tracking_errors=tr_errs,
        selected_layers=tr_layers,
        probing_active=tr_probing,
    )
