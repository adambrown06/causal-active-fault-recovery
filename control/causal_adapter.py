"""50 Hz online neural layer adaptation supporting interventional causal selection & baselines.

Layer selection modes (honestly named for transparent ablation):
  - "interventional_causal" (default): Uses offline perturbation-calibrated causal attribution
      (Taheri et al., 2026 style) loaded from `control/weights/causal_attribution.json`.
  - "gradient_norm": Local online gradient-magnitude heuristic (||grad_l|| / sqrt(|theta_l|)).
  - "last_layer": Output-layer-only adaptation (Layer 3 / Neural-Fly style baseline).
  - "all_layers": Adapts all 3 layers simultaneously.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from control.causal_attribution import DEFAULT_ATTRIBUTION_PATH, load_causal_attribution
from control.mlp_controller import MLPController
from control.pd_controller import extract_body_features
from env.dynamics import AgentParams, saturate_thrust


LAYER_SELECTION_MODES = (
    "interventional_causal",   # per-thruster winner from offline perturbation attribution
    "global_causal",           # single global winner ignoring thruster ID (isolates conditioning value)
    "gradient_norm",           # online first-order gradient-magnitude heuristic
    "last_layer",              # output-layer-only adaptation (Layer 3)
    "all_layers",              # adapts all 3 layers simultaneously
)


@dataclass(frozen=True)
class CausalAdapterConfig:
    """Hyperparameters and stability guardrails for online layer adaptation."""

    selection_mode: str = "interventional_causal"
    lr: float = 0.045              # Online step size for adapted layer(s)
    lambda_pos: float = 1.6        # Sliding surface position-to-velocity weight (1/s)
    lambda_yaw: float = 2.5        # Sliding surface yaw-to-rate weight (1/s)
    k_force: float = 2.4           # Force residual gain
    k_torque: float = 0.9          # Torque residual gain
    belief_deficit_gain: float = 0.65  # Composite model-deficit weight when belief is confident
    deadzone: float = 0.035        # Residual deadzone to ignore nominal sensor noise
    leak_rate: float = 0.002       # Gentle pull toward nominal weights inside deadzone
    sigma_mod: float = 0.015       # L2 weight-decay damping toward nominal weights (no formal stability proof)
    max_grad_norm: float = 3.0     # Per-step gradient norm clip
    max_weight_delta: float = 2.5  # L2 ball radius around nominal layer weights
    max_bias_delta: float = 3.0    # L2 ball radius around nominal layer biases
    attribution_ema: float = 0.25  # EMA smoothing (used only in gradient_norm mode)


@dataclass
class AdaptationDiagnostics:
    """Per-step diagnostics for analysis and plotting."""

    selected_layer: int            # 0, 1, 2 for single layer; 99 for all_layers; -1 if frozen/deadzone
    attribution_scores: np.ndarray # (3,)
    sliding_norm: float
    weight_delta_norm: float
    adapted: bool


class CausalLayerAdapter:
    """50 Hz online neural layer adapter with pluggable layer-selection strategies."""

    def __init__(
        self,
        mlp: MLPController,
        cfg: CausalAdapterConfig | None = None,
        params: AgentParams | None = None,
        attribution_profile: dict | None = None,
    ) -> None:
        self.mlp = mlp
        self.cfg = cfg or CausalAdapterConfig()
        if self.cfg.selection_mode not in LAYER_SELECTION_MODES:
            raise ValueError(
                f"Unknown selection_mode '{self.cfg.selection_mode}'. Expected one of {LAYER_SELECTION_MODES}."
            )
        self.params = params or mlp.params
        self.B = self.params.allocation_matrix

        # Load offline perturbation-based attribution profile (inspired by Taheri et al., 2026)
        if attribution_profile is not None:
            self.attribution_profile = attribution_profile
        elif self.cfg.selection_mode in ("interventional_causal", "global_causal"):
            self.attribution_profile = load_causal_attribution(DEFAULT_ATTRIBUTION_PATH)
        else:
            self.attribution_profile = {
                "overall_causal_scores": [0.0, 0.0, 1.0],
                "selected_layer": 2,
                "selected_layer_per_thruster": [2, 2, 2, 2],
            }

        self.static_causal_scores = np.asarray(
            self.attribution_profile["overall_causal_scores"], dtype=np.float64
        )
        self.default_causal_layer = int(self.attribution_profile["selected_layer"])
        self.per_thruster_layers = [
            int(x) for x in self.attribution_profile.get("selected_layer_per_thruster", [self.default_causal_layer] * 4)
        ]

        self.ema_scores = self.static_causal_scores.copy()
        self.last_diag: AdaptationDiagnostics | None = None

    def reset(self) -> None:
        """Reset MLP weights back to nominal anchor and reset diagnostics."""
        self.mlp.reset_to_nominal()
        self.ema_scores = (
            self.static_causal_scores.copy()
            if self.cfg.selection_mode in ("interventional_causal", "global_causal")
            else np.zeros(3, dtype=np.float64)
        )
        self.last_diag = None

    def _project_layer(self, layer_idx: int) -> float:
        """Project layer weights and biases onto L2 balls around nominal anchor."""
        dw = self.mlp.weights[layer_idx] - self.mlp.nominal_weights[layer_idx]
        dw_norm = float(np.linalg.norm(dw))
        if dw_norm > self.cfg.max_weight_delta:
            self.mlp.weights[layer_idx] = (
                self.mlp.nominal_weights[layer_idx]
                + dw * (self.cfg.max_weight_delta / dw_norm)
            )
            dw_norm = self.cfg.max_weight_delta

        db = self.mlp.biases[layer_idx] - self.mlp.nominal_biases[layer_idx]
        db_norm = float(np.linalg.norm(db))
        if db_norm > self.cfg.max_bias_delta:
            self.mlp.biases[layer_idx] = (
                self.mlp.nominal_biases[layer_idx]
                + db * (self.cfg.max_bias_delta / db_norm)
            )
            db_norm = self.cfg.max_bias_delta

        return float(np.hypot(dw_norm, db_norm))

    def _select_layers_to_update(
        self,
        grad_w: list[np.ndarray],
        grad_b: list[np.ndarray],
        localized_thruster: int = -1,
    ) -> tuple[list[int], int, np.ndarray]:
        """Return (layer_indices, diag_layer_id, scores_3) according to selection_mode."""
        mode = self.cfg.selection_mode

        if mode == "interventional_causal":
            if 0 <= localized_thruster < 4:
                l_star = self.per_thruster_layers[localized_thruster]
            else:
                l_star = self.default_causal_layer
            return [l_star], l_star, self.static_causal_scores.copy()

        if mode == "global_causal":
            l_star = self.default_causal_layer
            return [l_star], l_star, self.static_causal_scores.copy()

        if mode == "last_layer":
            return [2], 2, np.array([0.0, 0.0, 1.0], dtype=np.float64)

        if mode == "all_layers":
            return [0, 1, 2], 99, np.array([1.0, 1.0, 1.0], dtype=np.float64)

        # mode == "gradient_norm" (online first-order sensitivity heuristic baseline)
        inst_scores = np.zeros(3, dtype=np.float64)
        for l in range(3):
            g_norm = float(np.hypot(np.linalg.norm(grad_w[l]), np.linalg.norm(grad_b[l])))
            n_params = self.mlp.weights[l].size + self.mlp.biases[l].size
            inst_scores[l] = g_norm / np.sqrt(n_params)
        a = self.cfg.attribution_ema
        self.ema_scores = (1.0 - a) * self.ema_scores + a * inst_scores
        l_star = int(np.argmax(self.ema_scores))
        return [l_star], l_star, self.ema_scores.copy()

    def compute_action_and_adapt(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
        eta_est: np.ndarray | None = None,
        belief_confidence: float = 0.0,
        localized_thruster: int = -1,
        enable_adaptation: bool = True,
    ) -> tuple[np.ndarray, AdaptationDiagnostics]:
        """Compute saturated thruster command for a single agent and adapt online."""
        feats = extract_body_features(state, ref_state, ref_acc)
        raw_u, cache = self.mlp.forward(feats, return_cache=True)

        if not enable_adaptation:
            u_sat = saturate_thrust(raw_u, self.params.u_max)
            diag = AdaptationDiagnostics(
                selected_layer=-1,
                attribution_scores=self.ema_scores.copy(),
                sliding_norm=0.0,
                weight_delta_norm=0.0,
                adapted=False,
            )
            self.last_diag = diag
            return u_sat, diag

        ep_bx, ep_by = float(feats[0]), float(feats[1])
        ev_bx, ev_by = float(feats[2]), float(feats[3])
        e_psi, e_omega = float(feats[4]), float(feats[5])

        sx = ev_bx + self.cfg.lambda_pos * ep_bx
        sy = ev_by + self.cfg.lambda_pos * ep_by
        s_psi = e_omega + self.cfg.lambda_yaw * e_psi
        sliding_norm = float(np.sqrt(sx * sx + sy * sy + 0.5 * s_psi * s_psi))

        if eta_est is None:
            eta = np.ones(4, dtype=np.float64)
        else:
            eta = np.clip(np.asarray(eta_est, dtype=np.float64), 0.0, 1.0)
        B_eff = self.B * eta[None, :]

        dw_track = np.array(
            [self.cfg.k_force * sx, self.cfg.k_force * sy, self.cfg.k_torque * s_psi],
            dtype=np.float64,
        )

        dw_deficit = np.zeros(3, dtype=np.float64)
        if eta_est is not None and belief_confidence > 0.05:
            u_clipped = saturate_thrust(raw_u, self.params.u_max)
            x_norm = cache["x_norm"]
            h1_n = np.tanh(x_norm @ self.mlp.nominal_weights[0] + self.mlp.nominal_biases[0])
            h2_n = np.tanh(h1_n @ self.mlp.nominal_weights[1] + self.mlp.nominal_biases[1])
            u_nom = saturate_thrust(
                h2_n @ self.mlp.nominal_weights[2] + self.mlp.nominal_biases[2],
                self.params.u_max,
            )
            w_des = self.B @ u_nom
            w_act = B_eff @ u_clipped
            dw_deficit = (w_des - w_act) * (self.cfg.belief_deficit_gain * belief_confidence)

        total_dw = dw_track + dw_deficit
        total_signal = float(np.linalg.norm(total_dw))

        if sliding_norm < self.cfg.deadzone and total_signal < self.cfg.deadzone:
            for l in range(3):
                self.mlp.weights[l] += self.cfg.leak_rate * (
                    self.mlp.nominal_weights[l] - self.mlp.weights[l]
                )
                self.mlp.biases[l] += self.cfg.leak_rate * (
                    self.mlp.nominal_biases[l] - self.mlp.biases[l]
                )
            u_sat = saturate_thrust(raw_u, self.params.u_max)
            diag = AdaptationDiagnostics(
                selected_layer=-1,
                attribution_scores=self.ema_scores.copy(),
                sliding_norm=sliding_norm,
                weight_delta_norm=0.0,
                adapted=False,
            )
            self.last_diag = diag
            return u_sat, diag

        d_out = -(B_eff.T @ total_dw)
        over = np.maximum(np.abs(raw_u) - self.params.u_max, 0.0)
        d_out += 0.5 * np.sign(raw_u) * over

        grad_w, grad_b = self.mlp.backward_from_output_grad(d_out, cache)
        layers, diag_layer_id, scores = self._select_layers_to_update(
            grad_w, grad_b, localized_thruster=localized_thruster
        )

        # Scale per-layer lr slightly when updating all 3 layers to keep step budget comparable
        # Apply L2 weight-decay damping toward nominal anchor: dW = -lr * (grad + sigma_mod * (W - W_nom))
        lr_eff = self.cfg.lr / np.sqrt(len(layers))
        sig = self.cfg.sigma_mod
        max_delta = 0.0
        for l in layers:
            gw = grad_w[l] + sig * (self.mlp.weights[l] - self.mlp.nominal_weights[l])
            gb = grad_b[l] + sig * (self.mlp.biases[l] - self.mlp.nominal_biases[l])
            gnorm = float(np.hypot(np.linalg.norm(gw), np.linalg.norm(gb)))
            if gnorm > self.cfg.max_grad_norm:
                scale = self.cfg.max_grad_norm / gnorm
                gw = gw * scale
                gb = gb * scale
            self.mlp.weights[l] -= lr_eff * gw
            self.mlp.biases[l] -= lr_eff * gb
            max_delta = max(max_delta, self._project_layer(l))

        u_new = self.mlp.forward(feats, return_cache=False)
        u_sat = saturate_thrust(u_new, self.params.u_max)

        diag = AdaptationDiagnostics(
            selected_layer=diag_layer_id,
            attribution_scores=scores,
            sliding_norm=sliding_norm,
            weight_delta_norm=max_delta,
            adapted=True,
        )
        self.last_diag = diag
        return u_sat, diag
