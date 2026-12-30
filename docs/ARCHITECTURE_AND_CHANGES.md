# Architecture Map & Scientific Audit Changelog (v1 → v4)

This guide keeps every layer of the system connected in plain English so you never lose trace of what each file does or why each audit fix was made.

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
  ├─ Runs belief-space MCTS (depth 3, 48 rollouts, 52.6–59.6 ms p95 < 100 ms budget)
  ├─ Pre-filters root actions over a 0.30 s horizon (P_viol(a) <= 0.05) and applies clearance barrier
  └─ Outputs ONLY the probing offset [dx, dy, dpsi] (never a stale frozen waypoint!) -> to 50 Hz Pilot
        │
        ▼
50 Hz Adaptive Pilot (control/causal_adapter.py + control/causal_attribution.py + control/mlp_controller.py)
  ├─ Adds the 10 Hz probing offset on top of the LIVE 50 Hz formation reference (zero lag!)
  ├─ Selects which MLP layer to adapt (benchmarking 5 strategies: offline perturbation, global,
  │  online gradient norm, last layer, and all layers)
  ├─ Applies a bounded rank-1 gradient update with L2 weight-decay damping toward nominal weights
  │  and L2-ball projection (0.69–0.70 ms p95 < 20 ms budget)
  └─ Outputs saturated thruster commands u(t) -> back to 100 Hz Plant & 20 Hz Detective
```

---

## 2. Plain-English Audit Changelog (v1 → v4)

### v2 Fixes — Experimental Rigor & Hidden-Thruster Formulation
* **Eliminated 10 Hz reference lag confound (`experiments/runner.py`):** In v1, MCTS arms froze the full 6-D reference at 10 Hz while non-MCTS arms tracked a live 50 Hz reference. Now MCTS outputs only `[dx, dy, dpsi]` added onto the live 50 Hz reference (verified bit-for-bit by `test_zero_10hz_reference_lag_confound`).
* **Hidden-thruster localization (`env/faults.py`, `planner/belief_filter.py`):** Expanded from 5 known-thruster bins to 13 joint modes (`Nominal` + `T0..T3 × 3 levels`) and added a fair `random_probing` arm.

### v3 Fixes — Orbital Regime & Attribution Plumbing
* **Added Orbital Station-Keeping stress test (`experiments/run_orbital_stress.py`):** Zero wind, tight `0.92 m` spacing (`d_min = 0.80 m`) to study the regime where passive flying stays blind (`>15 s`) and random probing causes breaches (`3/50`).
* **Fixed orbital attribution profile loading & spawn jitter:** Explicitly wired `attribution_path` into `run_episode()` (verified by `test_run_episode_honors_custom_attribution_path`) and set `init_pos_jitter = 0.015 m` so every arm starts legally above `d_min = 0.80 m`.

### v4 Fixes — Paper Alignment, Filter Logging & Honest Scoping
* **Multi-step (`0.30 s`) chance-constraint filter + pruning logging (`planner/active_mcts.py`):** Extended root action safety checks from `0.10 s` to the full `0.30 s` lookahead horizon and added `filter_pruned_steps` / `total_plan_steps` logging to measure how often the filter actually removes actions.
* **L2 weight-decay damping (`control/causal_adapter.py`):** Added `sigma_mod * (W - W_nom)` damping toward nominal weights (explicitly labeled as L2 weight-decay damping, not "Lyapunov," since no formal stability proof is derived here).
* **Exact Eq. (4) `arXiv:2509.16837v2` layer attribution (`control/causal_attribution.py`):** Implemented Section III-B Eq. (4) verbatim ($\widehat{\mathrm{ACE}}_\ell = \frac{1}{N}\sum_{j=1}^N (\|e_j(W_\ell + \Delta_\ell^{(j)})\| - \|e_j(W_\ell)\|)$ with $\Delta_\ell^{(j)} \sim \mathcal{N}(0, 0.03^2 I)$ on $W_\ell$, $N=30$, $\ell^* = \arg\min_\ell \widehat{\mathrm{ACE}}_\ell$), producing a genuine negative score on Layer 2 in Agile (`-0.028574`, per-thruster `[L3, L2, L1, L2]`) and `[+0.170052, +0.138390, +0.176735]` in Orbital (per-thruster `[L2, L1, L2, L1]`).
