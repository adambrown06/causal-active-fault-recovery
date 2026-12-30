# Architecture Map & Scientific Audit Changelog (v1 → v5)

This guide keeps every layer of the system connected in plain English so you never lose trace of what each file does or why each audit fix was made.

---

## 1. End-to-End Signal Flow (How Every File Connects)

```text
100 Hz Plant (env/simulator.py + env/dynamics.py + env/faults.py)
  ├─ Simulates 3 planar 3-DOF agents with linear drag (drag_lin=0.20, drag_ang=0.05)
  ├─ 4-thruster X-rig (full rank-3 even at 100% single-thruster loss)
  ├─ Injects a HIDDEN single-thruster fault (random T0..T3, 30%–100% loss, t_f in [2.5, 4.5] s)
  └─ Emits noisy state y(t) every 0.01 s
        │
        ▼
20 Hz Detective (planner/belief_filter.py)  [+ Classical Baseline: control/rls_allocator.py]
  ├─ Never told which thruster broke; tracks 13 modes: [Nominal] + [T0..T3 x {65%, 35%, 0%}]
  ├─ Conditions on the ACTUAL thrust u(t) sent by the pilot (so adaptation cannot hide faults)
  └─ Emits:
       • 13-mode belief b(k) -> to 10 Hz Planner
       • 4-thruster mean effectiveness E[eta | b] + localized_thruster -> to 50 Hz Pilot
        │
        ▼
10 Hz Strategist (planner/active_mcts.py)
  ├─ Runs belief-space MCTS (depth 3, 48 rollouts, 79.4–82.1 ms p95 < 100 ms budget)
  ├─ Uses an inlined fixed-PD rollout proxy (_predict_13_modes; does not model adapting MLP)
  ├─ Applies soft clearance barrier + rare hard 0.30 s root chance filter (0.00–0.16% of steps)
  └─ Outputs ONLY the probing offset [dx, dy, dpsi] (never a stale frozen waypoint!) -> to 50 Hz Pilot
        │
        ▼
50 Hz Adaptive Pilot (control/causal_adapter.py + control/causal_attribution.py + control/mlp_controller.py)
  ├─ Adds the 10 Hz probing offset on top of the LIVE 50 Hz formation reference (zero lag!)
  ├─ Selects which MLP layer to adapt via verbatim Eq. (4) arXiv:2509.16837v2 (N=120 paired seeds + SEs)
  ├─ Applies a bounded rank-1 gradient update with L2 weight-decay damping toward nominal weights
  │  and L2-ball projection (0.85–0.87 ms p95 < 20 ms budget)
  └─ Outputs saturated thruster commands u(t) -> back to 100 Hz Plant & 20 Hz Detective
```

---

## 2. Plain-English Audit Changelog (v1 → v5)

### v2 Fixes — Experimental Rigor & Hidden-Thruster Formulation
* **Eliminated 10 Hz reference lag confound (`experiments/runner.py`):** MCTS outputs only `[dx, dy, dpsi]` added onto the live 50 Hz reference (verified bit-for-bit by `test_zero_10hz_reference_lag_confound`).
* **Hidden-thruster localization (`env/faults.py`, `planner/belief_filter.py`):** Expanded from 5 known-thruster bins to 13 joint modes (`Nominal` + `T0..T3 × 3 levels`) and added a fair `random_probing` arm.

### v3 Fixes — Zero-Wind Tight-Formation Regime & Attribution Plumbing
* **Added tight-spacing zero-wind stress test (`experiments/run_orbital_stress.py`):** Zero wind, tight `0.92 m` spacing (`d_min = 0.80 m`) to study the regime where passive flying stays blind (`>15 s`) and random probing causes breaches.
* **Fixed regime attribution loading & spawn jitter:** Explicitly wired `attribution_path` into `run_episode()` (verified by `test_run_episode_honors_custom_attribution_path`) and set `init_pos_jitter = 0.015 m` so every arm starts legally above `d_min = 0.80 m`.

### v4 Fixes — Paper Alignment, Filter Logging & Honest Scoping
* **Multi-step (`0.30 s`) chance-constraint filter + pruning logging (`planner/active_mcts.py`):** Extended root action safety checks from `0.10 s` to `0.30 s` and logged `filter_pruned_steps` / `total_plan_steps`.
* **L2 weight-decay damping (`control/causal_adapter.py`):** Added `sigma_mod * (W - W_nom)` damping toward nominal weights (explicitly labeled as L2 weight-decay damping, not "Lyapunov," since no formal stability proof is derived here).
* **Exact Eq. (4) `arXiv:2509.16837v2` layer attribution (`control/causal_attribution.py`):** Implemented Section III-B Eq. (4) verbatim ($\widehat{\mathrm{ACE}}_\ell = \frac{1}{N}\sum_{j=1}^N (\|e_j(W_\ell + \Delta_\ell^{(j)})\| - \|e_j(W_\ell)\|)$ with $\Delta_\ell^{(j)} \sim \mathcal{N}(0, 0.03^2 I)$ on $W_\ell$, $\ell^* = \arg\min_\ell \widehat{\mathrm{ACE}}_\ell$).

### v5 Fixes — Caltech ARCL Control-Theory Audit & 200-Seed Statistical Power
* **Added classical `RLS + Control Allocation` baseline (`control/rls_allocator.py`):** 20 Hz multi-output RLS ($\lambda=0.92$) + 50 Hz damped pseudoinverse control allocation. Matches `Integrated` RMSE (`0.015 m`) at half the latency (`0.43 ms`) under cross-flow wind, while exposing classical passive RLS failure under zero-wind low excitation (`54%` ID, `3/200` breaches).
* **Renamed Regime 1 honestly:** Renamed "Orbital Station-Keeping" to **"Zero-Wind Tight-Formation Station-Keeping"** (planar linear drag; no Clohessy–Wiltshire dynamics).
* **Scaled statistical rigor to 200 seeds + $N=120$ paired ACE with SEs:** Both regimes now run 200 seeds × 6 arms (2,400 episodes) reporting medians, IQRs `[Q25, Q75]`, and two-sided Fisher's exact $p$-values (`13/200` vs. `0/200` random-probing breaches gives $p = 0.00020$). ACE calibration uses $N=120$ paired seeds with standard errors (`Agile L2 = -0.0115 ± 0.0080`; `Zero-Wind L1 = +0.1327 ± 0.0142`, `L2 = +0.1352 ± 0.0096`).
* **Closed code/test/doc leaks:** Added `--regime zero_wind` CLI to `control/train_nominal_mlp.py`, fixed `11-D → 13-D` docstrings in `control/mlp_controller.py` and `control/pd_controller.py`, replaced `res.violation_prob <= 1.0` tautology in `tests/test_phase3_mcts.py` with a real inward-collision risk check + RLS baseline test, documented the fixed-PD rollout proxy in `_predict_13_modes`, and added a Future Work section to `docs/technical_brief.md` leading with contraction/ISS bounds for coupled probing–adaptation.
