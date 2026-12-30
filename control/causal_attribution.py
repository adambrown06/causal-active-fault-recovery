"""Exact offline Average Causal Effect (ACE) layer attribution from arXiv:2509.16837v2 (Section III-B).

Reference:
    Taheri, M., Chung, S.-J., & Hadaegh, F. Y. (2026).
    "Closing the Loop Inside Neural Networks: Causality-Guided Layer Adaptation for Fault Recovery Control."
    IEEE Control Systems Letters, vol. 9, pp. 3137-3142 (arXiv:2509.16837v2).

Exact Eq. (4) & Monte Carlo estimator from Section III-B:
    ACE_l := E[ ||e_check|| | do(W_l + Delta_l) ] - E[ ||e_check|| | W_l ]
    ACE_hat_l = (1 / N) * sum_{j=1}^N ( ||e_j(W_l + Delta_l^(j))|| - ||e_j(W_l)|| )

where:
    - Delta_l^(j) ~ N(0, rho_l^2 * I) is an i.i.d. Gaussian intervention on weight matrix W_l only
    - ||e_j|| is the closed-loop tracking error L2 norm under OOD fault/disturbance scenarios
      (Lambda_check, d_check, x_d_check) not used during nominal supervised training
    - l* = argmin_l ACE_hat_l selects the layer with minimum ACE_hat_l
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


def _rollout_error_norm(
    mlp: MLPController,
    fault: FaultSpec,
    duration: float = 3.5,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
) -> float:
    """Compute time-averaged closed-loop tracking error L2 norm ||e|| = mean_t ||x(t) - x_d(t)||_2."""
    params = params or AgentParams()
    formation = formation or FormationConfig()
    B = params.allocation_matrix
    dt = 0.01
    n_steps = int(duration / dt)

    ref0, _ = formation_reference(0.0, formation)
    state = ref0[0].copy()
    eta = fault.effectiveness_vector
    u = np.zeros(4, dtype=np.float64)

    err_norms = np.zeros(n_steps, dtype=np.float64)
    for k in range(n_steps):
        t = k * dt
        if k % 2 == 0:
            rs, ra = formation_reference(t, formation)
            u = mlp.compute_action(state, rs[0], ra[0])
        state = rk4_step(state, u, eta, dt, params=params, alloc_matrix=B)
        rs_next, _ = formation_reference(t + dt, formation)
        # Full state tracking error vector e = x - x_d (position, yaw, velocity, yaw rate)
        e_vec = state - rs_next[0]
        e_vec[2] = ((e_vec[2] + np.pi) % (2.0 * np.pi)) - np.pi
        err_norms[k] = float(np.linalg.norm(e_vec))

    return float(np.mean(err_norms))


def compute_interventional_attribution(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    save_path: str | Path = DEFAULT_ATTRIBUTION_PATH,
    n_perturbations: int = 30,
    rho: float = 0.03,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Compute exact Monte Carlo ACE_hat_l from Eq. (4) of arXiv:2509.16837v2.

    Evaluates across OOD fault + disturbance scenarios (Lambda_check, d_check, x_d_check)
    using Delta_l^(j) ~ N(0, rho^2 * I) applied to weight matrix W_l only, and selects
    l* = argmin_l ACE_hat_l.
    """
    rng = np.random.default_rng(seed)
    base_params = params or AgentParams()
    formation = formation or FormationConfig()
    mlp = MLPController.load(weights_path, params=base_params)

    # OOD evaluation scenarios: actuator loss Lambda_check + unseen disturbance shift d_check
    ood_params = AgentParams(
        mass=base_params.mass,
        inertia=base_params.inertia,
        arm=base_params.arm,
        u_max=base_params.u_max,
        drag_lin=base_params.drag_lin,
        drag_ang=base_params.drag_ang,
        disturbance_x=base_params.disturbance_x - 0.50,
        disturbance_y=base_params.disturbance_y + 0.50,
    )

    test_faults = [
        FaultSpec(agent_idx=0, thruster_idx=t_idx, onset_time=0.0, loss_fraction=loss)
        for t_idx in range(4)
        for loss in (0.50, 1.00)
    ]

    ace_per_thr = np.zeros((4, 3), dtype=np.float64)
    counts = np.zeros(4, dtype=np.int32)

    for fault in test_faults:
        mlp.reset_to_nominal()
        e_base = _rollout_error_norm(mlp, fault, duration=3.5, params=ood_params, formation=formation)
        t_idx = fault.thruster_idx
        counts[t_idx] += 1

        for l in range(3):
            diffs = np.zeros(n_perturbations, dtype=np.float64)
            w_shape = mlp.weights[l].shape
            for j in range(n_perturbations):
                # Exact Eq. (4) intervention: Delta_l^(j) ~ N(0, rho_l^2 * I) on W_l only
                delta_w = rng.normal(0.0, rho, size=w_shape)
                mlp.reset_to_nominal()
                mlp.weights[l] = mlp.nominal_weights[l] + delta_w
                e_do = _rollout_error_norm(mlp, fault, duration=3.5, params=ood_params, formation=formation)
                diffs[j] = e_do - e_base

            ace_per_thr[t_idx, l] += float(np.mean(diffs))

    ace_per_thr /= counts[:, None]
    overall_ace = np.mean(ace_per_thr, axis=0)
    selected_layer = int(np.argmin(overall_ace))
    selected_per_thr = [int(np.argmin(ace_per_thr[t])) for t in range(4)]

    result = {
        "method": "exact_eq4_arxiv_2509_16837v2_mc_ace",
        "reference": "Taheri, Chung, & Hadaegh (2026), arXiv:2509.16837v2 Eq. (4)",
        "rho": rho,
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
        print(f"\nExact Eq. (4) arXiv:2509.16837v2 Monte Carlo ACE_hat_l (Delta_l ~ N(0, {rho}^2 I), N={n_perturbations}):")
        for l in range(3):
            mark = " <-- SELECTED (argmin)" if l == selected_layer else ""
            print(f"  Layer {l + 1}: ACE_hat_{l + 1} = {overall_ace[l]:+.6f}{mark}")
        print(f"  Per-thruster argmin winners: {selected_per_thr}")
        print(f"Saved Eq. (4) ACE attribution profile -> {save_path}")

    return result


def load_causal_attribution(path: str | Path = DEFAULT_ATTRIBUTION_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return compute_interventional_attribution(save_path=path, verbose=False)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    compute_interventional_attribution()
