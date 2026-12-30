# Technical Brief: Causal Fault Recovery Meets Active Planning (v4)

**Author:** Adam Brown (Florida Atlantic University)  
**Target Programs:** Caltech SURF 2027 (ARCL) & NREIP  
**Repository:** https://github.com/adambrown06/causal-active-fault-recovery  
**Artifacts:** Pure-Python reproducible codebase (20 passing tests), 1,000-episode two-regime + layer-ablation CSVs, 5-arm composite IQR figure, 300-DPI architecture figures, 20-second 3-panel HD demo (`results/demo.mp4`), and interactive slow-motion inspector (`docs/interactive_inspector.html`).

---

## 1. Problem & Research Motivation

Autonomous multi-agent formations must survive sudden actuator faults without colliding with neighboring vehicles. Two recent lines from Caltech ARCL solve complementary halves separately:
* **s-FEAST Active Fault Estimation** (Ragan et al., *Science Robotics* 2024) uses online belief-space tree search with probabilistic safety constraints to probe ambiguous faults, but assumes a **fixed low-level controller**.
* **Causality-Guided Neural Layer Adaptation** (Taheri et al., *IEEE L-CSS* 2026 / `arXiv:2509.16837v2`) uses offline weight perturbations (`signed ACE^l`, `argmin` selection) to pick and adapt an internal layer online, but relies on **passive state drift** to expose faults.

**Objective:** Build a lag-free, hidden-thruster 3-agent planar MVP coupling a lightweight multi-step (`0.30 s`) chance-constrained MCTS planner (inspired by s-FEAST) with a 50 Hz L2-damped single-layer neural adapter, and empirically map **when planned probing + adaptation beats cheap random probing and passive adaptation**.

---

## 2. System Formulation

* **3-Agent Planar Formation (100 Hz RK4):** Three 3-DOF (`x, y, yaw`) free-flyers with a redundant 4-thruster X-configuration (full rank-3 even at 100% single-thruster loss), hard safety limit `d_min = 0.80 m`, and noisy pose/velocity observations.
* **20 Hz Hidden-Thruster Bayes Filter:** Tracks 13 joint modes (`Nominal` + `T0..T3 × {65%, 35%, 0%}` effectiveness) conditioned on actual commanded thrust `u(t)`.
* **10 Hz Multi-Step Chance-Constrained MCTS:** Depth-3, 48-rollout UCB1 search (`52.6–59.6 ms` p95) pruning root actions whose `0.30 s` horizon belief-weighted violation probability exceeds `0.05` (`d_safe = 0.83 m` incl. `3σ` noise buffer), outputting **only a probing offset `[dx, dy, dpsi]`** applied onto the **live 50 Hz reference** (verified lag-free via regression test). Logged pruning rates: `14/9,246` steps (`13/50` eps) in Orbital `Integrated`, `18/9,246` (`6/50` eps) in Agile `Active Only`, `2/9,246` (`1/50`) in Orbital `Active Only`, `0/9,246` in Agile `Integrated`.
* **50 Hz Single-Layer Neural Adapter:** Benchmarks 5 layer-selection strategies using bounded rank-1 updates with **L2 weight-decay damping toward nominal weights** (`dW = -lr * (grad + σ_mod * (W - W_nom))`, no formal stability proof) and L2-ball projection (`0.69–0.70 ms` p95). Because undirected random perturbations yield positive cost deltas (`ACE^l > 0`), `argmin` picks the least-sensitive layer (Layer 2) and trails `last_layer` and `gradient_norm` by `0.002–0.004 m` RMSE.

---

## 3. Two-Regime Quantitative Results (50 Seeds × 5 Arms Each, Hidden Thruster T0–T3)

### Regime 1: Orbital Station-Keeping (Zero Wind, Tight `0.92 m` Spacing, `d_min = 0.80 m`)
*Where planned chance-constrained probing beats both Passive (blind) and Random Probing (unsafe):*

| Ablation | Median ID Time | ID Rate | Formation RMSE | Agent 1 RMSE | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | >15.00 s | 18% | 0.013 m | 0.016 m | 0.84 m | 0 | 100.0% | — | 0.31 ms |
| Passive Adaptive | >15.00 s | 46% | **0.009 m** | **0.004 m** | 0.84 m | 0 | 100.0% | — | 0.69 ms |
| Random Probing | **0.22 s** | 100% | 0.020 m | 0.031 m | **0.76 m** | **3** | 94.0% | 0.3 ms | 0.70 ms |
| Active Only | 0.43 s | 100% | 0.017 m | 0.025 m | 0.84 m | 0 | 100.0% | 61.6 ms | 0.31 ms |
| **Integrated (Ours)** | **0.22 s** | **100%** | 0.019 m | 0.029 m | **0.84 m** | **0** | **100.0%** | **59.6 ms** | **0.70 ms** |

### Regime 2: High-Disturbance Agile Flight (`1.77 N` Cross-Flow, `1.08 m` Spacing)
*Where online neural adaptation eliminates probing-induced breaches in `Active Only`:*

| Ablation | Median ID Time | ID Rate | Formation RMSE | Agent 1 RMSE | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | 0.51 s | 100% | 0.064 m | 0.111 m | 0.82 m | 0 | 98.0% | — | 0.31 ms |
| Passive Adaptive | 0.39 s | 100% | **0.010 m** | **0.012 m** | **0.91 m** | **0** | **100.0%** | — | 0.70 ms |
| Random Probing | 0.20 s | 100% | 0.014 m | 0.021 m | **0.91 m** | **0** | **100.0%** | 0.3 ms | 0.69 ms |
| Active Only | 0.26 s | 100% | 0.064 m | 0.111 m | 0.78 m | **3** | 88.0% | 58.4 ms | 0.31 ms |
| **Integrated (Ours)** | **0.19 s** | **100%** | 0.017 m | 0.025 m | **0.91 m** | **0** | **100.0%** | **52.6 ms** | **0.70 ms** |

**Key Takeaways & Honest Scope Boundaries:**
1. **Orbital safety win over random probing:** In tight, zero-wind station-keeping, `Integrated` matches `Random Probing`'s `0.22 s` localization speed (**>68× faster than Passive `>15 s`**, **1.95× faster than `Active Only` `0.43 s`**) while eliminating all **`3/50` breaches** (`100%` vs. `94%` recovery).
2. **Agile safety win over frozen probing:** Under `1.77 N` cross-flow, `Integrated` eliminates all **`3/50` `Active Only` breaches** (`100%` vs. `88%` recovery) and cuts RMSE **3.8×** (`0.064 m → 0.017 m`).
3. **Honest limitations:** `Passive Adaptive` tracks tightest (`0.009–0.010 m`) when localization is not needed; `Random Probing` is competitive in wide-open windy flight; and across a 50-seed 5-strategy layer ablation (`results/layer_selection_ablation_*_50seeds.csv`), all 5 layer choices achieve `100%` recovery and `0/50` breaches within `0.003–0.004 m` RMSE on a shallow 3-layer MLP.

---

## 4. Resume Bullet Points (Ready to Copy — Synced to v4)

* **Coupled Active Fault-Estimation & Bounded-Layer Neural Adaptive Control for Multi-Agent Formations (Python, NumPy, SciPy):**
  * Built a lag-free multi-rate autonomy stack coupling a **10 Hz multi-step chance-constrained belief MCTS planner** (`52.6–59.6 ms` p95) with a **20 Hz 13-mode hidden-thruster Bayes filter** and a **50 Hz L2-damped single-layer neural adapter** (`0.70 ms` p95) on a 100 Hz RK4 3-agent rigid-body simulator.
  * Validated across **1,000 episodes** (two 50-seed × 5-arm regimes + two 50-seed × 5-strategy layer ablations; 20 unit/regression tests), achieving **`0/50` safety clearance violations** and **`100%` recovery** in both regimes—eliminating `3/50` random-probing breaches in tight orbital station-keeping (`0.22 s` ID vs. `>15 s` passive) and eliminating `3/50` frozen-controller breaches (`3.8×` lower RMSE) under high cross-flow disturbance.
