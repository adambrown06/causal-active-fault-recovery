"""Pure-NumPy 3-layer MLP controller structured for online causal layer adaptation."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from control.pd_controller import extract_body_features
from env.dynamics import AgentParams, saturate_thrust


class MLPController:
    """3-layer MLP mapping 13-D body-frame tracking features to 4 thruster commands.

    Architecture: 13 -> hidden_dim (tanh) -> hidden_dim (tanh) -> 4 (linear, clipped).
    Layer parameters are exposed explicitly as lists `weights` and `biases` so Phase 2's
    causality-guided online layer adapter can inspect per-layer sensitivities and apply
    bounded rank-1 / gradient updates directly with sub-millisecond latency.
    """

    def __init__(
        self,
        input_dim: int = 13,
        hidden_dim: int = 32,
        output_dim: int = 4,
        params: AgentParams | None = None,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.params = params or AgentParams()

        rng = np.random.default_rng(seed)
        dims = [input_dim, hidden_dim, hidden_dim, output_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            # Xavier / Glorot uniform initialization
            limit = np.sqrt(6.0 / (d_in + d_out))
            self.weights.append(rng.uniform(-limit, limit, size=(d_in, d_out)))
            self.biases.append(np.zeros(d_out, dtype=np.float64))

        self.input_mean = np.zeros(input_dim, dtype=np.float64)
        self.input_std = np.ones(input_dim, dtype=np.float64)

        # Snapshot of frozen nominal weights for L2 ball projection during online adaptation
        self.nominal_weights = [w.copy() for w in self.weights]
        self.nominal_biases = [b.copy() for b in self.biases]

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.input_mean = np.asarray(mean, dtype=np.float64)
        self.input_std = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)

    def snapshot_nominal(self) -> None:
        """Store current weights/biases as the frozen nominal anchor."""
        self.nominal_weights = [w.copy() for w in self.weights]
        self.nominal_biases = [b.copy() for b in self.biases]

    def reset_to_nominal(self) -> None:
        """Restore weights/biases back to the nominal snapshot."""
        self.weights = [w.copy() for w in self.nominal_weights]
        self.biases = [b.copy() for b in self.nominal_biases]

    def forward(
        self,
        x: np.ndarray,
        return_cache: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward pass for (input_dim,) or (N, input_dim) feature array."""
        x_norm = (x - self.input_mean) / self.input_std

        z1 = x_norm @ self.weights[0] + self.biases[0]
        h1 = np.tanh(z1)

        z2 = h1 @ self.weights[1] + self.biases[1]
        h2 = np.tanh(z2)

        out = h2 @ self.weights[2] + self.biases[2]

        if not return_cache:
            return out

        cache = {
            "x_norm": x_norm,
            "z1": z1,
            "h1": h1,
            "z2": z2,
            "h2": h2,
            "out": out,
        }
        return out, cache

    def backward_from_output_grad(
        self,
        d_out: np.ndarray,
        cache: dict[str, np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Backpropagate gradient dL/d(out) through all 3 layers.

        Args:
            d_out: (N, 4) or (4,) gradient of loss with respect to raw MLP output.
            cache: Forward cache from `forward(x, return_cache=True)`.

        Returns:
            grad_w: [dW1, dW2, dW3]
            grad_b: [db1, db2, db3]
        """
        single = d_out.ndim == 1
        if single:
            d_out_2d = d_out[None, :]
            x_norm = cache["x_norm"][None, :]
            h1 = cache["h1"][None, :]
            h2 = cache["h2"][None, :]
        else:
            d_out_2d = d_out
            x_norm = cache["x_norm"]
            h1 = cache["h1"]
            h2 = cache["h2"]

        # Layer 3 (linear)
        dW3 = h2.T @ d_out_2d
        db3 = np.sum(d_out_2d, axis=0)
        dh2 = d_out_2d @ self.weights[2].T

        # Layer 2 (tanh)
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.weights[1].T

        # Layer 1 (tanh)
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = x_norm.T @ dz1
        db1 = np.sum(dz1, axis=0)

        return [dW1, dW2, dW3], [db1, db2, db3]

    def compute_action(
        self,
        state: np.ndarray,
        ref_state: np.ndarray,
        ref_acc: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute saturated thruster commands (..., 4) from raw states."""
        feats = extract_body_features(state, ref_state, ref_acc)
        raw_u = self.forward(feats, return_cache=False)
        return saturate_thrust(raw_u, self.params.u_max)

    def save(self, path: str | Path) -> None:
        """Save weights, biases, and normalization statistics to an .npz file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            W1=self.weights[0],
            b1=self.biases[0],
            W2=self.weights[1],
            b2=self.biases[1],
            W3=self.weights[2],
            b3=self.biases[2],
            input_mean=self.input_mean,
            input_std=self.input_std,
            input_dim=np.array(self.input_dim),
            hidden_dim=np.array(self.hidden_dim),
            output_dim=np.array(self.output_dim),
        )

    @classmethod
    def load(cls, path: str | Path, params: AgentParams | None = None) -> "MLPController":
        """Load a trained MLPController from an .npz checkpoint."""
        data = np.load(path)
        ctrl = cls(
            input_dim=int(data["input_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            output_dim=int(data["output_dim"]),
            params=params,
        )
        ctrl.weights = [data["W1"].copy(), data["W2"].copy(), data["W3"].copy()]
        ctrl.biases = [data["b1"].copy(), data["b2"].copy(), data["b3"].copy()]
        ctrl.set_normalization(data["input_mean"], data["input_std"])
        ctrl.snapshot_nominal()
        return ctrl
