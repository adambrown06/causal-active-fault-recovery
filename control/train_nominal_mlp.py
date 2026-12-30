"""Train the nominal 3-layer MLP controller via imitation of the analytic PD expert."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from control.mlp_controller import MLPController
from control.pd_controller import PDController, extract_body_features
from env.dynamics import AgentParams, wrap_angle


DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "nominal_mlp.npz"
ZERO_WIND_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "orbital_mlp.npz"


def generate_training_dataset(
    n_samples: int = 24000,
    seed: int = 0,
    params: AgentParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample diverse tracking states/references and label with the nominal PD expert."""
    rng = np.random.default_rng(seed)
    pd = PDController(params=params)

    # Sample reference states and accelerations
    ref_pos = rng.uniform(-3.0, 3.0, size=(n_samples, 2))
    ref_psi = rng.uniform(-np.pi, np.pi, size=(n_samples, 1))
    ref_vel = rng.uniform(-1.5, 1.5, size=(n_samples, 2))
    ref_omega = rng.uniform(-0.8, 0.8, size=(n_samples, 1))
    ref_state = np.concatenate([ref_pos, ref_psi, ref_vel, ref_omega], axis=1)

    ref_acc = np.concatenate(
        [
            rng.uniform(-1.5, 1.5, size=(n_samples, 2)),
            rng.uniform(-0.8, 0.8, size=(n_samples, 1)),
        ],
        axis=1,
    )

    # Sample state perturbations around reference (both fine tracking and recovery-scale errors)
    half = n_samples // 2
    pos_err = np.vstack(
        [
            rng.normal(0.0, 0.15, size=(half, 2)),
            rng.uniform(-1.2, 1.2, size=(n_samples - half, 2)),
        ]
    )
    vel_err = np.vstack(
        [
            rng.normal(0.0, 0.25, size=(half, 2)),
            rng.uniform(-1.5, 1.5, size=(n_samples - half, 2)),
        ]
    )
    psi_err = np.concatenate(
        [
            rng.normal(0.0, 0.15, size=half),
            rng.uniform(-1.0, 1.0, size=n_samples - half),
        ]
    )
    omega_err = np.concatenate(
        [
            rng.normal(0.0, 0.25, size=half),
            rng.uniform(-1.5, 1.5, size=n_samples - half),
        ]
    )

    state = ref_state.copy()
    state[:, 0:2] -= pos_err
    state[:, 2] = wrap_angle(ref_state[:, 2] - psi_err)
    state[:, 3:5] -= vel_err
    state[:, 5] -= omega_err

    X = extract_body_features(state, ref_state, ref_acc)
    Y = pd.compute_action(state, ref_state, ref_acc)
    return X, Y


def train_nominal_mlp(
    save_path: str | Path = DEFAULT_WEIGHTS_PATH,
    n_samples: int = 24000,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
    params: AgentParams | None = None,
    verbose: bool = True,
) -> tuple[MLPController, float]:
    """Train a 3-layer MLP to imitate the nominal PD expert using Adam."""
    params = params or AgentParams()
    X, Y = generate_training_dataset(n_samples=n_samples, seed=seed, params=params)

    # 90/10 train/val split
    n_train = int(0.9 * n_samples)
    X_tr, Y_tr = X[:n_train], Y[:n_train]
    X_val, Y_val = X[n_train:], Y[n_train:]

    ctrl = MLPController(input_dim=13, hidden_dim=32, output_dim=4, params=params, seed=seed)
    ctrl.set_normalization(X_tr.mean(axis=0), X_tr.std(axis=0))

    # Adam state
    m_w = [np.zeros_like(w) for w in ctrl.weights]
    v_w = [np.zeros_like(w) for w in ctrl.weights]
    m_b = [np.zeros_like(b) for b in ctrl.biases]
    v_b = [np.zeros_like(b) for b in ctrl.biases]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    rng = np.random.default_rng(seed + 1)
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]

            pred, cache = ctrl.forward(xb, return_cache=True)
            diff = pred - yb
            d_out = (2.0 / len(idx)) * diff
            grad_w, grad_b = ctrl.backward_from_output_grad(d_out, cache)

            step += 1
            lr_t = lr * (0.5 ** (epoch // 30))
            for i in range(3):
                m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * grad_w[i]
                v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (grad_w[i] ** 2)
                mw_hat = m_w[i] / (1.0 - beta1**step)
                vw_hat = v_w[i] / (1.0 - beta2**step)
                ctrl.weights[i] -= lr_t * mw_hat / (np.sqrt(vw_hat) + eps)

                m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * grad_b[i]
                v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (grad_b[i] ** 2)
                mb_hat = m_b[i] / (1.0 - beta1**step)
                vb_hat = v_b[i] / (1.0 - beta2**step)
                ctrl.biases[i] -= lr_t * mb_hat / (np.sqrt(vb_hat) + eps)

        if verbose and (epoch % 20 == 0 or epoch == epochs):
            val_pred = ctrl.forward(X_val, return_cache=False)
            val_rmse = float(np.sqrt(np.mean((val_pred - Y_val) ** 2)))
            print(f"Epoch {epoch:3d}/{epochs} | Val thrust RMSE: {val_rmse:.4f} N")

    val_pred = ctrl.forward(X_val, return_cache=False)
    val_rmse = float(np.sqrt(np.mean((val_pred - Y_val) ** 2)))
    ctrl.snapshot_nominal()
    ctrl.save(save_path)
    return ctrl, val_rmse


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train nominal 3-layer MLP via PD imitation.")
    parser.add_argument(
        "--regime",
        choices=("agile", "zero_wind"),
        default="agile",
        help="Training disturbance regime: 'agile' (1.77 N cross-flow) or 'zero_wind' (0 N).",
    )
    args = parser.parse_args()
    if args.regime == "zero_wind":
        zw_params = AgentParams(disturbance_x=0.0, disturbance_y=0.0)
        _, rmse = train_nominal_mlp(save_path=ZERO_WIND_WEIGHTS_PATH, seed=101, params=zw_params)
        print(f"Saved zero-wind nominal MLP weights to {ZERO_WIND_WEIGHTS_PATH} (val RMSE={rmse:.4f} N)")
    else:
        _, rmse = train_nominal_mlp(save_path=DEFAULT_WEIGHTS_PATH, seed=42)
        print(f"Saved agile nominal MLP weights to {DEFAULT_WEIGHTS_PATH} (val RMSE={rmse:.4f} N)")
