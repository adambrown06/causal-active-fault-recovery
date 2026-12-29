# Architecture Map & v2 Scientific Audit Changelog

This guide keeps every layer of the system connected in plain English so you never lose trace of what each file does or why each v2 change was made.

---

## 1. End-to-End Signal Flow (How Every File Connects)

```text
100 Hz Plant (env/simulator.py + env/dynamics.py + env/faults.py)
  ├─ Simulates 3 agents (4-thruster X-rig, full rank-3 even at 100% single-thruster loss)
  ├─ Injects a HIDDEN single-thruster fault (random T0..T3, 30%–100% loss, t_f in [2.5, 4.5] s)
  └─ Emits noisy state y(t) every 0.01 s
        │
        ▼
20 Hz Detective (planner/belief_filter.py)
  ├─ Never told which thruster broke; tracks 13 modes: [Nominal] + [T0..T3 x {65%, 35%, 0%}]
  ├─ Conditions on the ACTUAL thrust u(t) sent by the pilot (so adaptation cannot hide faults)
  └─ Emits:
       • 13-mode belief b(k) -> to 10 Hz Planner
       • 4-thruster mean effectiveness E[eta | b] + localized_thruster -> to 50 Hz Pilot
        │
        ▼
10 Hz Strategist (planner/active_mcts.py)
  ├─ Runs belief-space MCTS (depth 3, 60 rollouts, ~49.6 ms p95 < 100 ms budget)
  ├─ Picks a probing OFFSET [dx, dy, dpsi] maximizing entropy drop subject to d_min = 0.80 m
  └─ Outputs ONLY the offset (never a stale frozen waypoint!) -> to 50 Hz Pilot
        │
        ▼
50 Hz Adaptive Pilot (control/causal_adapter.py + control/causal_attribution.py + control/mlp_controller.py)
  ├─ Adds the 10 Hz probing offset on top of the LIVE 50 Hz formation reference (zero lag!)
  ├─ Uses offline interventional perturbation scores (control/weights/causal_attribution.json)
  │  to pick which MLP layer has the highest closed-loop causal leverage for the localized thruster
  ├─ Applies a bounded rank-1 gradient update to ONLY that layer (L2-ball projected, clipped)
  └─ Outputs saturated thruster commands u(t) -> back to 100 Hz Plant & 20 Hz Detective
```

---

## 2. Plain-English Summary of v2 Fixes (and Why Each One Matters)

### Fix 1: Eliminated the 10 Hz Reference Lag Confound (`experiments/runner.py`)
* **What was wrong in v1:** `active_only` and `integrated` froze the entire 6-D reference state at 10 Hz (`0.10 s` staircase lag), while `nominal` and `passive_adaptive` received a smooth live 50 Hz reference. That unintended lag—not probing—inflated `active_only` violations from 6 to 11.
* **What we changed:** The 10 Hz planner now outputs **only** a probing offset `[dx, dy, dpsi]`, which the 50 Hz inner loop adds onto the **live 50 Hz reference** at every control step.
* **Proof it is fixed:** `test_zero_10hz_reference_lag_confound` verifies that disabling probing produces bit-for-bit identical trajectories (`< 1e-9` difference) to `nominal`.

### Fix 2: Replaced Gradient-Size Heuristic with Offline Interventional Causal Attribution (`control/causal_attribution.py`, `control/causal_adapter.py`)
* **What was wrong in v1:** Layer selection used online gradient norm (`||grad_l|| / sqrt(|theta_l|)`), which is a local first-order heuristic—not the offline weight-perturbation causal attribution method in Taheri, Chung, & Hadaegh (2026).
* **What we changed:** Built `control/causal_attribution.py` to directly perturb each MLP layer offline (`do(W_l <- W_l + delta)` at matched L2 norm `eps = 0.25`) across closed-loop faulted rollouts for all 4 thrusters and measure actual closed-loop trajectory shift + RMSE recovery leverage.
* **Resulting calibration (`control/weights/causal_attribution.json`):**
  * Layer 1 score `0.0907`, Layer 2 score `0.0379`, Layer 3 score `0.1059` (per-thruster winners: `T0 -> Layer 1`, `T1/T2/T3 -> Layer 3`).
* **Honest ablation (`experiments/ablate_layer_selection.py`):** Kept `gradient_norm` honestly renamed alongside `last_layer` and `all_layers` so all 4 strategies are benchmarked transparently.

### Fix 3: Hid Which Thruster Failed + Added Fair Random Probing Baseline (`env/faults.py`, `planner/belief_filter.py`, `planner/active_mcts.py`)
* **What was wrong in v1:** `thruster_idx = 0` was hardcoded into the filter and planner, making fault ID a 1-D scalar problem where passive adaptation already won on tracking.
* **What we changed:** Expanded the Bayes filter and MCTS to **13 joint hypotheses** (`Nominal` + `T0..T3 × 3 severities`) with random hidden thruster selection every seed, and added a 5th arm (`random_probing`) using the exact same primitives and wake/stop gating.
* **Latency improvement:** Tuned 13-mode MCTS (`depth = 3, 60 rollouts`) to **`49.6 ms` p95** (`< 100 ms` budget on every arm, including `active_only` at `66.9 ms`).
