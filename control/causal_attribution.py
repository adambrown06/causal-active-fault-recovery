"""Offline Average Causal Effect (ACE) layer attribution following Taheri, Chung, & Hadaegh (2026).

Reference: arXiv:2509.16837v2, "Closing the Loop Inside Neural Networks: Causality-Guided
Layer Adaptation for Fault Recovery Control" (IEEE Control Systems Letters, 2026).

Exact counterfactual ACE formulation on integrated closed-loop tracking cost Y:
    Y(W) = (1 / T) * integral_0^T ||e_pos(t)||^2 dt   (closed-loop tracking MSE under fault)
    ACE^l = | E[ Y | do(W^l = W^l_0 + delta^l) ] - E[ Y | do(W^l = W^l_0) ] |

where delta^l is a Monte Carlo weight intervention on layer l at matched perturbation norm,
holding all other layers fixed. The layer with the highest |ACE^l| has the strongest causal
leverage over closed-loop fault recovery and is selected for online adaptation.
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


def _rollout_tracking_cost(
    mlp: MLPController,
    fault: FaultSpec,
    duration: float = 3.5,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
) -> float:
    """Compute integrated closed-loop tracking MSE Y = (1/T) sum ||p(t) - p_ref(t)||^2."""
    params = params or AgentParams()
    formation = formation or FormationConfig()
    B = params.allocation_matrix
    dt = 0.01
    n_steps = int(duration / dt)

    ref0, _ = formation_reference(0.0, formation)
    state = ref0[0].copy()
    eta = fault.effectiveness_vector
    u = np.zeros(4, dtype=np.float64)

    sq_err = 0.0
    for k in range(n_steps):
        t = k * dt
        if k % 2 == 0:
            rs, ra = formation_reference(t, formation)
            u = mlp.compute_action(state, rs[0], ra[0])
        state = rk4_step(state, u, eta, dt, params=params, alloc_matrix=B)
        rs_next, _ = formation_reference(t + dt, formation)
        sq_err += float(np.sum((state[0:2] - rs_next[0, 0:2]) ** 2))

    return sq_err / n_steps


def compute_interventional_attribution(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    save_path: str | Path = DEFAULT_ATTRIBUTION_PATH,
    n_perturbations: int = 20,
    perturbation_norm: float = 0.25,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Compute Monte Carlo Average Causal Effect (ACE^l) on closed-loop tracking cost Y.

    For each thruster fault (T0..T3 x {50%, 100%} loss) and each layer l in {0, 1, 2}:
      1. Compute baseline cost Y_0 = E[Y | do(W^l = W^l_0)].
      2. Sample `n_perturbations` unit-norm weight interventions delta^l scaled to
         matched L2 norm `perturbation_norm`.
      3. Compute intervened cost Y_1 = E[Y | do(W^l = W^l_0 + delta^l)].
      4. ACE^l = |Y_1 - Y_0|.
    """
    rng = np.random.default_rng(seed)
    params = params or AgentParams()
    formation = formation or FormationConfig()
    mlp = MLPController.load(weights_path, params=params)

    test_faults = [
        FaultSpec(agent_idx=0, thruster_idx=t_idx, onset_time=0.0, loss_fraction=loss)
        for t_idx in range(4)
        for loss in (0.50, 1.00)
    ]

    ace_per_thr = np.zeros((4, 3), dtype=np.float64)
    counts = np.zeros(4, dtype=np.int32)

    for fault in test_faults:
        mlp.reset_to_nominal()
        y_base = _rollout_tracking_cost(mlp, fault, duration=3.5, params=params, formation=formation)
        t_idx = fault.thruster_idx
        counts[t_idx] += 1

        for l in range(3):
            w_shape = mlp.weights[l].shape
            b_shape = mlp.biases[l].shape
            w_size = mlp.weights[l].size
            total_size = w_size + mlp.biases[l].size

            y_do = []
            for _ in range(n_perturbations):
                vec = rng.normal(0.0, 1.0, size=total_size)
                vec = vec * (perturbation_norm / (np.linalg.norm(vec) + 1e-12))
                dw = vec[:w_size].reshape(w_shape)
                db = vec[w_size:].reshape(b_shape)

                mlp.reset_to_nominal()
                mlp.weights[l] = mlp.nominal_weights[l] + dw
                mlp.biases[l] = mlp.nominal_biases[l] + db

                y_do.append(_rollout_tracking_cost(mlp, fault, duration=3.5, params=params, formation=formation))

            # Exact counterfactual ACE^l = | E[Y | do(W^l + delta)] - Y_base |
            ace_per_thr[t_idx, l] += abs(float(np.mean(y_do)) - y_base)

    ace_per_thr /= counts[:, None]
    overall_ace = np.mean(ace_per_thr, axis=0)
    selected_layer = int(np.argmax(overall_ace))
    selected_per_thr = [int(np.argmax(ace_per_thr[t])) for t in range(4)]

    result = {
        "method": "monte_carlo_average_causal_effect_tracking_cost",
        "reference": "Taheri, Chung, & Hadaegh (2026), arXiv:2509.16837v2",
        "perturbation_norm": perturbation_norm,
        "n_perturbations_per_fault": n_perturbations,
        "overall_causal_scores": [round(float(x), 6) for x in overall_ace],
        "selected_layer": selected_layer,
        "selected_layer_per_thruster": selected_per_thr,
        "per_thruster_scores": {
            f"T{t}": [round(float(x), 6) for x in ace_per_thr[t]] for t in range(4)
        },
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if verbose:
        print(f"\nOffline Counterfactual ACE^l on Closed-Loop Tracking Cost Y (eps={perturbation_norm}, N={n_perturbations}):")
        for l in range(3):
            mark = " <-- SELECTED" if l == selected_layer else ""
            print(f"  Layer {l + 1}: |ACE^{l + 1}| = {overall_ace[l]:.6f} m^2{mark}")
        print(f"  Per-thruster ACE winners: {selected_per_thr}")
        print(f"Saved ACE attribution profile -> {save_path}")

    return result


def load_causal_attribution(path: str | Path = DEFAULT_ATTRIBUTION_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return compute_interventional_attribution(save_path=path, verbose=False)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    compute_interventional_attribution()
