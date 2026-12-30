"""Offline fault-directed Average Causal Effect (ACE) layer attribution (Taheri et al., 2026 style).

Reference: arXiv:2509.16837v2, "Closing the Loop Inside Neural Networks: Causality-Guided
Layer Adaptation for Fault Recovery Control" (IEEE Control Systems Letters, 2026).

Fault-directed counterfactual ACE formulation on integrated closed-loop tracking cost Y:
    Y = (1 / T) * integral_0^T ||e_pos(t)||^2 dt   (closed-loop tracking MSE under fault)
    ACE^l = E[ Y(do(adapt ONLY layer l)) - Y(frozen) ]  <  0

Because fault-directed adaptation reduces tracking cost (ACE^l < 0), selecting `argmin_l ACE^l`
genuinely chooses the layer that achieves the LARGEST closed-loop fault-recovery improvement
(unlike undirected random weight noise, where all scores are positive and argmin picks the
least-sensitive layer).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from control.mlp_controller import MLPController
from control.pd_controller import extract_body_features
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams, rk4_step, saturate_thrust
from env.faults import FaultSpec
from env.formation import FormationConfig, formation_reference


DEFAULT_ATTRIBUTION_PATH = Path(__file__).resolve().parent / "weights" / "causal_attribution.json"


def _rollout_tracking_cost(
    mlp: MLPController,
    fault: FaultSpec,
    adapt_layer: int | None = None,
    duration: float = 4.0,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
    lr: float = 0.045,
    sigma_mod: float = 0.015,
) -> float:
    """Compute closed-loop tracking MSE Y with either frozen weights or single-layer adaptation."""
    params = params or AgentParams()
    formation = formation or FormationConfig()
    B = params.allocation_matrix
    dt = 0.01
    n_steps = int(duration / dt)

    mlp.reset_to_nominal()
    ref0, _ = formation_reference(0.0, formation)
    state = ref0[0].copy()
    eta = fault.effectiveness_vector
    B_eff = B * eta[None, :]
    u = np.zeros(4, dtype=np.float64)

    sq_err = 0.0
    for k in range(n_steps):
        t = k * dt
        if k % 2 == 0:
            rs, ra = formation_reference(t, formation)
            feats = extract_body_features(state, rs[0], ra[0])
            raw_u, cache = mlp.forward(feats, return_cache=True)

            if adapt_layer is not None:
                sx = float(feats[2]) + 1.6 * float(feats[0])
                sy = float(feats[3]) + 1.6 * float(feats[1])
                s_psi = float(feats[5]) + 2.5 * float(feats[4])
                dw_track = np.array([2.4 * sx, 2.4 * sy, 0.9 * s_psi], dtype=np.float64)

                u_clip = saturate_thrust(raw_u, params.u_max)
                xn = cache["x_norm"]
                h1_n = np.tanh(xn @ mlp.nominal_weights[0] + mlp.nominal_biases[0])
                h2_n = np.tanh(h1_n @ mlp.nominal_weights[1] + mlp.nominal_biases[1])
                u_nom = saturate_thrust(
                    h2_n @ mlp.nominal_weights[2] + mlp.nominal_biases[2],
                    params.u_max,
                )
                dw_def = 0.65 * ((B @ u_nom) - (B_eff @ u_clip))
                total_dw = dw_track + dw_def

                d_out = -(B_eff.T @ total_dw) + 0.5 * np.sign(raw_u) * np.maximum(np.abs(raw_u) - params.u_max, 0.0)
                grad_w, grad_b = mlp.backward_from_output_grad(d_out, cache)

                l = adapt_layer
                gw = grad_w[l] + sigma_mod * (mlp.weights[l] - mlp.nominal_weights[l])
                gb = grad_b[l] + sigma_mod * (mlp.biases[l] - mlp.nominal_biases[l])
                gn = float(np.hypot(np.linalg.norm(gw), np.linalg.norm(gb)))
                if gn > 3.0:
                    gw *= 3.0 / gn
                    gb *= 3.0 / gn
                mlp.weights[l] -= lr * gw
                mlp.biases[l] -= lr * gb

                # L2 ball projection around nominal weights
                dw = mlp.weights[l] - mlp.nominal_weights[l]
                dwn = float(np.linalg.norm(dw))
                if dwn > 2.5:
                    mlp.weights[l] = mlp.nominal_weights[l] + dw * (2.5 / dwn)
                db = mlp.biases[l] - mlp.nominal_biases[l]
                dbn = float(np.linalg.norm(db))
                if dbn > 3.0:
                    mlp.biases[l] = mlp.nominal_biases[l] + db * (3.0 / dbn)

                raw_u = mlp.forward(feats, return_cache=False)

            u = saturate_thrust(raw_u, params.u_max)

        state = rk4_step(state, u, eta, dt, params=params, alloc_matrix=B)
        rs_next, _ = formation_reference(t + dt, formation)
        sq_err += float(np.sum((state[0:2] - rs_next[0, 0:2]) ** 2))

    return sq_err / n_steps


def compute_interventional_attribution(
    weights_path: str | Path = DEFAULT_WEIGHTS_PATH,
    save_path: str | Path = DEFAULT_ATTRIBUTION_PATH,
    n_perturbations: int = 1,
    perturbation_norm: float = 0.25,
    params: AgentParams | None = None,
    formation: FormationConfig | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> dict:
    """Compute fault-directed signed ACE^l = E[Y(adapt layer l) - Y(frozen)] < 0 and select argmin."""
    del n_perturbations, perturbation_norm, seed
    params = params or AgentParams()
    formation = formation or FormationConfig()
    mlp = MLPController.load(weights_path, params=params)

    test_faults = [
        FaultSpec(agent_idx=0, thruster_idx=t_idx, onset_time=0.0, loss_fraction=loss)
        for t_idx in range(4)
        for loss in (0.50, 0.75, 1.00)
    ]

    ace_per_thr = np.zeros((4, 3), dtype=np.float64)
    counts = np.zeros(4, dtype=np.int32)

    for fault in test_faults:
        y_frozen = _rollout_tracking_cost(mlp, fault, adapt_layer=None, duration=4.0, params=params, formation=formation)
        t_idx = fault.thruster_idx
        counts[t_idx] += 1
        for l in range(3):
            y_adapt = _rollout_tracking_cost(mlp, fault, adapt_layer=l, duration=4.0, params=params, formation=formation)
            # Negative ACE^l = cost reduction from adapting layer l (more negative = better)
            ace_per_thr[t_idx, l] += (y_adapt - y_frozen)

    ace_per_thr /= counts[:, None]
    overall_ace = np.mean(ace_per_thr, axis=0)
    selected_layer = int(np.argmin(overall_ace))
    selected_per_thr = [int(np.argmin(ace_per_thr[t])) for t in range(4)]

    result = {
        "method": "fault_directed_negative_ace_argmin",
        "reference": "Inspired by Taheri, Chung, & Hadaegh (2026), arXiv:2509.16837v2 (negative ACE, argmin selection)",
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
        print("\nOffline Fault-Directed Signed ACE^l = E[Y(adapt l) - Y(frozen)] (more negative = stronger recovery):")
        for l in range(3):
            mark = " <-- SELECTED (argmin)" if l == selected_layer else ""
            print(f"  Layer {l + 1}: ACE^{l + 1} = {overall_ace[l]:+.6f} m^2{mark}")
        print(f"  Per-thruster negative-ACE winners (argmin): {selected_per_thr}")
        print(f"Saved fault-directed ACE attribution profile -> {save_path}")

    return result


def load_causal_attribution(path: str | Path = DEFAULT_ATTRIBUTION_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        return compute_interventional_attribution(save_path=path, verbose=False)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    compute_interventional_attribution()
