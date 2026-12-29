"""50 Hz causality-guided online neural layer adaptation for fault recovery."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from control.mlp_controller import MLPController
from control.pd_controller import extract_body_features
from env.dynamics import AgentParams, saturate_thrust


@dataclass(frozen=True)
class CausalAdapterConfig:
    """Hyperparameters and stability guardrails for online causal layer adaptation."""

    lr: float = 0.045              # Online step size for the selected layer
    lambda_pos: float = 1.6        # Sliding surface position-to-velocity weight (1/s)
    lambda_yaw: float = 2.5        # Sliding surface yaw-to-rate weight (1/s)
    k_force: float = 2.4           # Force residual gain
    k_torque: float = 0.9          # Torque residual gain
    belief_deficit_gain: float = 0.65  # Composite model-deficit weight when belief is confident
    deadzone: float = 0.035        # Residual deadzone to ignore nominal sensor noise
    leak_rate: float = 0.002       # Gentle pull toward nominal weights inside deadzone
    max_grad_norm: float = 3.0     # Per-step gradient norm clip
    max_weight_delta: float = 2.5  # L2 ball radius around nominal layer weights
    max_bias_delta: float = 3.0    # L2 ball radius around nominal layer biases
    attribution_ema: float = 0.25  # EMA smoothing for causal attribution scores


@dataclass
class AdaptationDiagnostics:
    """Per-step diagnostics for analysis and plotting."""

    selected_layer: int
    attribution_scores: np.ndarray  # (3,)
    sliding_norm: float
    weight_delta_norm: float
    adapted: bool


class CausalLayerAdapter:
    """Online causality-guided single-layer adapter wrapping a 3-layer MLPController.

    At each 50 Hz control step:
      1. Evaluates the closed-loop body-frame sliding tracking residual and optional
         belief-weighted wrench deficit.
      2. Backpropagates the loss gradient through the 3-layer MLP.
      3. Computes per-layer causal attribution (size-normalized intervention sensitivity).
      4. Updates ONLY the highest-attribution layer (exact rank-1 weight update for
         single-step gradient), with gradient clipping and L2-ball projection around
         the frozen nominal weights to prevent divergence even under 100% thrust loss.
    """

    def __init__(
        self,
        mlp: MLPController,
        cfg: CausalAdapterConfig | None = None,
        params: AgentParams | None = None,
    ) -> None:
        self.mlp = mlp
        self.cfg = cfg or CausalAdapterConfig()
        self.params = params or mlp.params
        self.B = self.params.allocation_matrix
        self.ema_scores = np.zeros(3, dtype=np.float64)
        self.last_diag: AdaptationDiagnostics | None = None

    def reset(self) -> None:
        """Reset MLP weights back to nominal anchor and clear attribution EMA."""
        self.mlp.reset_to_nominal()
        self.ema_scores = np.zeros(3, dtype=np.float64)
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

    def compute_action_and_adapt(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
        eta_est: np.ndarray | None = None,
        belief_confidence: float = 0.0,
        enable_adaptation: bool = True,
    ) -> tuple[np.ndarray, AdaptationDiagnostics]:
        """Compute saturated thruster command for a single agent and adapt online.

        Args:
            state: (6,) observed state [px, py, psi, vx, vy, omega].
            ref_state: (6,) target reference state.
            ref_acc: (3,) optional feedforward acceleration [ax, ay, alpha].
            eta_est: (4,) optional estimated thruster effectiveness in [0, 1].
            belief_confidence: scalar in [0, 1] (e.g., 1 - H(b)/log(5)).
            enable_adaptation: if False, behaves as frozen nominal MLP.

        Returns:
            u: (4,) saturated thruster command.
            diag: AdaptationDiagnostics.
        """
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

        # Body-frame sliding surface residual
        ep_bx, ep_by = float(feats[0]), float(feats[1])
        ev_bx, ev_by = float(feats[2]), float(feats[3])
        e_psi, e_omega = float(feats[4]), float(feats[5])

        sx = ev_bx + self.cfg.lambda_pos * ep_bx
        sy = ev_by + self.cfg.lambda_pos * ep_by
        s_psi = e_omega + self.cfg.lambda_yaw * e_psi
        sliding_norm = float(np.sqrt(sx * sx + sy * sy + 0.5 * s_psi * s_psi))

        # Effective allocation matrix B_eff = B * diag(eta_est)
        if eta_est is None:
            eta = np.ones(4, dtype=np.float64)
        else:
            eta = np.clip(np.asarray(eta_est, dtype=np.float64), 0.0, 1.0)
        B_eff = self.B * eta[None, :]

        # Desired corrective body wrench from tracking residual
        dw_track = np.array(
            [self.cfg.k_force * sx, self.cfg.k_force * sy, self.cfg.k_torque * s_psi],
            dtype=np.float64,
        )

        # Optional belief-informed wrench deficit (helps redistribute thrust off dead actuator)
        dw_deficit = np.zeros(3, dtype=np.float64)
        if eta_est is not None and belief_confidence > 0.05:
            u_clipped = saturate_thrust(raw_u, self.params.u_max)
            # Compute nominal reference thrust from frozen anchor at current features
            x_norm = cache["x_norm"]
            h1_n = np.tanh(x_norm @ self.mlp.nominal_weights[0] + self.mlp.nominal_biases[0])
            h2_n = np.tanh(h1_n @ self.mlp.nominal_weights[1] + self.mlp.nominal_biases[1])
            u_nom = saturate_thrust(
                h2_n @ self.mlp.nominal_weights[2] + self.mlp.nominal_biases[2],
                self.params.u_max,
            )
            # Deficit = desired nominal wrench - actual wrench achieved by current command
            w_des = self.B @ u_nom
            w_act = B_eff @ u_clipped
            dw_deficit = (w_des - w_act) * (self.cfg.belief_deficit_gain * belief_confidence)

        total_dw = dw_track + dw_deficit
        total_signal = float(np.linalg.norm(total_dw))

        if sliding_norm < self.cfg.deadzone and total_signal < self.cfg.deadzone:
            # Gentle leakage back toward nominal when tracking cleanly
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

        # Loss gradient w.r.t. raw MLP thruster output: dL/du = -B_eff^T * total_dw
        # Plus mild saturation penalty if raw_u exceeds u_max
        d_out = -(B_eff.T @ total_dw)
        over = np.maximum(np.abs(raw_u) - self.params.u_max, 0.0)
        d_out += 0.5 * np.sign(raw_u) * over

        grad_w, grad_b = self.mlp.backward_from_output_grad(d_out, cache)

        # Compute per-layer causal attribution scores (size-normalized intervention sensitivity)
        inst_scores = np.zeros(3, dtype=np.float64)
        for l in range(3):
            g_norm = float(np.hypot(np.linalg.norm(grad_w[l]), np.linalg.norm(grad_b[l])))
            n_params = self.mlp.weights[l].size + self.mlp.biases[l].size
            inst_scores[l] = g_norm / np.sqrt(n_params)

        a = self.cfg.attribution_ema
        self.ema_scores = (1.0 - a) * self.ema_scores + a * inst_scores
        selected_layer = int(np.argmax(self.ema_scores))

        # Clip gradient norm for selected layer and apply bounded rank-1 gradient update
        gw = grad_w[selected_layer]
        gb = grad_b[selected_layer]
        layer_gnorm = float(np.hypot(np.linalg.norm(gw), np.linalg.norm(gb)))
        if layer_gnorm > self.cfg.max_grad_norm:
            scale = self.cfg.max_grad_norm / layer_gnorm
            gw = gw * scale
            gb = gb * scale

        self.mlp.weights[selected_layer] -= self.cfg.lr * gw
        self.mlp.biases[selected_layer] -= self.cfg.lr * gb
        delta_norm = self._project_layer(selected_layer)

        # Re-evaluate control immediately with updated layer so adaptation acts this step
        u_new = self.mlp.forward(feats, return_cache=False)
        u_sat = saturate_thrust(u_new, self.params.u_max)

        diag = AdaptationDiagnostics(
            selected_layer=selected_layer,
            attribution_scores=self.ema_scores.copy(),
            sliding_norm=sliding_norm,
            weight_delta_norm=delta_norm,
            adapted=True,
        )
        self.last_diag = diag
        return u_sat, diag
