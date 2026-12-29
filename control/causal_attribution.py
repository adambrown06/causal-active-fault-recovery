"""Offline interventional perturbation-based causal layer attribution (Taheri et al., 2026 style).

Unlike first-order gradient magnitude (which only measures local instantaneous sensitivity),
interventional causal attribution directly perturbs each layer's weights offline
`do(W_l <- W_l + delta)` at matched L2 perturbation norm and measures the actual
closed-loop effect on faulted vehicle trajectories across all 4 thrusters.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from control.mlp_controller import MLPController
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams, rk4_step
from env.faults import FaultSpec
from env.formation import FormationConfig, formation_reference


DEFAULT_ATTRIBUTION_PATH = Path(__file__).resolve().parent / "weights" / "causal_attribution.json"


def _rollout_faulted_agent(
    mlp: MLPController,
    fault: FaultSpec,
    duration: float = 4.0,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
) -> tuple[np.ndarray, float]:
    """Run a deterministic noiseless closed-loop rollout of Agent 0 under a thruster fault."""
    params = params or AgentParams()
    formation = formation or FormationConfig()
    B = params.allocation_matrix
    dt = 0.01
    n_steps = int(duration / dt)

    ref0, _ = formation_reference(0.0, formation)
    state = ref0[0].copy()
    eta = fault.effectiveness_vector
    u = np.zeros(4, dtype=np.float64)

    traj = np.zeros((n_steps, 3), dtype=np.float64)  # [px, py, psi]
    sq_err = 0.0
    for k in range(n_steps):
        t = k * dt
        if k % 2 == 0:
            rs, ra = formation_reference(t, formation)
            u = mlp.compute_action(state, rs[0], ra[0])
        state = rk4_step(state, u, eta, dt, params=params, alloc_matrix=B)
        rs_next, _ = formation_reference(t + dt, formation)
        traj[k] = state[0:3]
        sq_err += float(np.sum((state[0:2] - rs_next[0, 0:2]) ** 2))

    rmse = float(np.sqrt(sq_err / n_steps))
    return traj, rmse


def compute_interventional_attribution(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    save_path: str | Path = DEFAULT_ATTRIBUTION_PATH,
    n_perturbations: int = 16,
    perturbation_norm: float = 0.25,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Measure closed-loop Average Causal Effect (ACE) of perturbing each MLP layer offline.

    For each thruster fault (T0..T3 x {50%, 100%} loss) and each layer l in {0, 1, 2}:
      1. Run baseline unperturbed closed-loop rollout -> traj_0, rmse_0.
      2. Sample `n_perturbations` unit-norm random perturbations (dW_l, db_l) scaled to
         exact L2 norm `perturbation_norm` (matched across all 3 layers).
      3. Apply intervention do(theta_l <- theta_l + delta) and run closed-loop rollout.
      4. Record:
         - ace_traj: mean L2 trajectory shift ||traj_do - traj_0|| (causal controllability)
         - best_rmse_gain: max positive RMSE reduction (rmse_0 - rmse_do) (recovery leverage)
         - composite_score: ace_traj + 2.0 * best_rmse_gain

    Saves the calibrated ranking to `save_path`.
    """
    rng = np.random.default_rng(seed)
    mlp = MLPController.load(weights_path)
    params = AgentParams()
    formation = FormationConfig()

    test_faults = [
        FaultSpec(agent_idx=0, thruster_idx=t_idx, onset_time=0.0, loss_fraction=loss)
        for t_idx in range(4)
        for loss in (0.50, 1.00)
    ]

    ace_traj_per_thr = np.zeros((4, 3), dtype=np.float64)
    rmse_gain_per_thr = np.zeros((4, 3), dtype=np.float64)
    counts = np.zeros(4, dtype=np.int32)

    for fault in test_faults:
        mlp.reset_to_nominal()
        base_traj, base_rmse = _rollout_faulted_agent(mlp, fault, duration=3.5, params=params, formation=formation)
        t_idx = fault.thruster_idx
        counts[t_idx] += 1

        for l in range(3):
            w_shape = mlp.weights[l].shape
            b_shape = mlp.biases[l].shape
            w_size = mlp.weights[l].size
            total_size = w_size + mlp.biases[l].size

            shifts = []
            gains = []
            for _ in range(n_perturbations):
                vec = rng.normal(0.0, 1.0, size=total_size)
                vec = vec * (perturbation_norm / (np.linalg.norm(vec) + 1e-12))
                dw = vec[:w_size].reshape(w_shape)
                db = vec[w_size:].reshape(b_shape)

                mlp.reset_to_nominal()
                mlp.weights[l] = mlp.nominal_weights[l] + dw
                mlp.biases[l] = mlp.nominal_biases[l] + db

                pert_traj, pert_rmse = _rollout_faulted_agent(
                    mlp, fault, duration=3.5, params=params, formation=formation
                )
                shift = float(np.sqrt(np.mean(np.sum((pert_traj[:, 0:2] - base_traj[:, 0:2]) ** 2, axis=1))))
                shifts.append(shift)
                gains.append(max(0.0, base_rmse - pert_rmse))

            ace_traj_per_thr[t_idx, l] += float(np.mean(shifts))
            rmse_gain_per_thr[t_idx, l] += float(np.max(gains))

    ace_traj_per_thr /= counts[:, None]
    rmse_gain_per_thr /= counts[:, None]
    composite_per_thr = ace_traj_per_thr + 2.0 * rmse_gain_per_thr

    overall_ace = np.mean(ace_traj_per_thr, axis=0)
    overall_gain = np.mean(rmse_gain_per_thr, axis=0)
    overall_score = np.mean(composite_per_thr, axis=0)
    selected_layer = int(np.argmax(overall_score))
    selected_per_thr = [int(np.argmax(composite_per_thr[t])) for t in range(4)]

    result = {
        "method": "offline_interventional_weight_perturbation",
        "perturbation_norm": perturbation_norm,
        "n_perturbations_per_fault": n_perturbations,
        "overall_ace_traj": [round(float(x), 5) for x in overall_ace],
        "overall_best_rmse_gain": [round(float(x), 5) for x in overall_gain],
        "overall_causal_scores": [round(float(x), 5) for x in overall_score],
        "selected_layer": selected_layer,
        "selected_layer_per_thruster": selected_per_thr,
        "per_thruster_scores": {
            f"T{t}": [round(float(x), 5) for x in composite_per_thr[t]] for t in range(4)
        },
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if verbose:
        print("\nOffline Interventional Causal Attribution (matched L2 perturbation eps =", perturbation_norm, "):")
        for l in range(3):
            mark = " <-- SELECTED" if l == selected_layer else ""
            print(
                f"  Layer {l + 1}: ACE_traj={overall_ace[l]:.4f} m | "
                f"Max_RMSE_Gain={overall_gain[l]:.4f} m | Score={overall_score[l]:.4f}{mark}"
            )
        print(f"  Per-thruster winners: {selected_per_thr}")
        print(f"Saved causal attribution profile -> {save_path}")

    return result


def load_causal_attribution(path: str | Path = DEFAULT_ATTRIBUTION_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return compute_interventional_attribution(save_path=path, verbose=False)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    compute_interventional_attribution()
