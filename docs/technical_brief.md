# Technical Brief: Causal Fault Recovery Meets Active Planning (v5)

**Author:** Adam Brown (Florida Atlantic University)  
**Target Programs:** Caltech SURF 2027 (ARCL) & NREIP  
**Repository:** https://github.com/adambrown06/causal-active-fault-recovery  
**Artifacts:** Pure-Python reproducible codebase (21 passing tests), 2,900-episode two-regime 200-seed + layer-ablation CSVs, 6-arm composite IQR figure, 300-DPI architecture figures, 20-second 3-panel HD demo (`results/demo.mp4`), and interactive slow-motion inspector (`docs/interactive_inspector.html`).

---

## 1. Problem & Research Motivation

Autonomous multi-agent formations must survive sudden actuator faults without colliding with neighboring vehicles. Two recent lines from Caltech ARCL solve complementary halves separately:
* **s-FEAST Active Fault Estimation** (Ragan et al., *Science Robotics* 2024) uses online belief-space tree search with probabilistic safety constraints to probe ambiguous faults, but assumes a **fixed low-level controller**.
* **Causality-Guided Neural Layer Adaptation** (Taheri et al., *IEEE L-CSS* 2026 / `arXiv:2509.16837v2`) uses offline weight perturbations (`signed ACE_l`, `argmin` selection) to pick and adapt an internal layer online, but relies on **passive state drift** to expose faults.

**Objective:** Build a lag-free, hidden-thruster 3-agent planar MVP coupling a lightweight multi-step (`0.30 s`) chance-constrained MCTS planner (inspired by s-FEAST) with a 50 Hz L2-damped single-layer neural adapter, and empirically benchmark it over **200 seeds per regime** against **classical online Recursive Least Squares + control allocation (`rls_alloc`)**, random probing, and passive adaptation.

---

## 2. System Formulation & Honest Architectural Boundaries

* **3-Agent Planar Formation (100 Hz RK4):** Three 3-DOF (`x, y, yaw`) free-flyers with linear drag (`drag_lin=0.20, drag_ang=0.05`, no Clohessy–Wiltshire orbital terms), a redundant 4-thruster X-configuration ($\operatorname{rank}(B)=3$ under any single-thruster loss), safety limit `d_min = 0.80 m`, and noisy pose/velocity observations.
* **20 Hz Hidden-Thruster Bayes Filter:** Tracks 13 joint modes (`Nominal` + `T0..T3 × {65%, 35%, 0%}` effectiveness) conditioned on actual commanded thrust `u(t)`.
* **Classical Baseline (`rls_alloc`):** 20 Hz multi-output RLS with forgetting factor $\lambda = 0.92$ estimating $\hat{\theta} \in [0, 1]^4$ from finite-differenced body accelerations, paired with 50 Hz damped pseudoinverse control allocation ($u = (B\operatorname{diag}(\hat{\theta}))^+ w_{\text{des}}$, `0.43 ms` p95).
* **10 Hz Multi-Step Chance-Constrained MCTS:** Depth-3, 48-rollout UCB1 search (`79.4–82.1 ms` p95) using an inlined fixed-PD rollout proxy (`_predict_13_modes`), outputting **only a probing offset `[dx, dy, dpsi]`** applied onto the **live 50 Hz reference** (verified lag-free via regression test). Across `37,111` 10 Hz steps/arm (200 seeds), hard root pruning (`P_viol > 0.05` over `0.30 s`) fires on `0.00–0.16%` of steps (`58/37,111` in Zero-Wind `Integrated`, `18/37,111` in Zero-Wind `Active Only`, `61/37,111` in Agile `Active Only`, `0/37,111` in Agile `Integrated`), meaning the **soft clearance barrier** drives almost all separation while hard pruning serves as a rare veto.
* **50 Hz Single-Layer Neural Adapter:** Verbatim Section III-B Eq. (4) from `arXiv:2509.16837v2` with **$N=120$ paired perturbations** ($\Delta_\ell^{(j)} \sim \mathcal{N}(0, 0.03^2 I)$ on $W_\ell$, $\ell^* = \arg\min_\ell \widehat{\mathrm{ACE}}_\ell$):
  * Agile Cross-Flow: `L1 = +0.0413 ± 0.0162`, **`L2 = -0.0115 ± 0.0080` (`argmin`)**, `L3 = +0.0183 ± 0.0108` (per-thruster `[L2, L2, L3, L1]`).
  * Zero-Wind Tight-Formation: **`L1 = +0.1327 ± 0.0142` (`argmin`)**, `L2 = +0.1352 ± 0.0096` (within 1 SE of L1), `L3 = +0.1674 ± 0.0120` (per-thruster `[L3, L1, L2, L1]`).
  * Online updates apply bounded rank-1 steps with **L2 weight-decay damping toward nominal weights** (`σ_mod = 0.015`, no formal stability proof) and L2-ball projection (`0.85–0.87 ms` p95).

---

## 3. Two-Regime 200-Seed × 6-Arm Results (Hidden Thruster T0–T3, Medians `[Q25, Q75]`)

### Regime 1: Zero-Wind Tight-Formation Station-Keeping (`0 N` Wind, Tight `0.92 m` Spacing, `d_min = 0.80 m`)

| Ablation | Median ID Time `[Q25, Q75]` | ID Rate | Form. RMSE `[Q25, Q75]` | Worst Clr | Viols (`<0.80 m`) | Fisher $p$ | Recovery | Plan / Ctrl p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | >15.00 s `[15.0, 15.0]` | 12% | 0.013 m `[0.011, 0.016]` | 0.84 m | 0/200 | 1.000 | 100.0% | — / 0.39 ms |
| RLS + Alloc (Classical) | 13.57 s `[4.31, 15.0]` | 54% | 0.010 m `[0.009, 0.010]` | **0.04 m** | **3/200** | 0.248 | 98.5% | — / **0.43 ms** |
| Passive Adaptive | >15.00 s `[15.0, 15.0]` | 24% | **0.009 m** `[0.008, 0.009]` | 0.84 m | 0/200 | 1.000 | 100.0% | — / 0.84 ms |
| Random Probing | 0.23 s `[0.14, 0.37]` | 100% | 0.022 m `[0.019, 0.024]` | **0.75 m** | **13/200** | **0.00020** | 93.5% | 0.3 / 0.85 ms |
| Active Only | 0.46 s `[0.34, 0.73]` | 100% | 0.016 m `[0.014, 0.019]` | 0.84 m | 0/200 | 1.000 | 100.0% | 84.0 / 0.39 ms |
| **Integrated (Ours)** | **0.21 s** `[0.17, 0.25]` | **100%** | 0.019 m `[0.017, 0.020]` | **0.84 m** | **0/200** | — | **100.0%** | **82.1 / 0.85 ms** |

### Regime 2: High-Disturbance Agile Cross-Flow (`1.77 N` Cross-Flow Wind, `1.08 m` Spacing)

| Ablation | Median ID Time `[Q25, Q75]` | ID Rate | Form. RMSE `[Q25, Q75]` | Worst Clr | Viols (`<0.80 m`) | Fisher $p$ | Recovery | Plan / Ctrl p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | 0.60 s `[0.33, 1.70]` | 100% | 0.062 m `[0.038, 0.090]` | 0.82 m | 0/200 | 1.000 | 98.0% | — / 0.40 ms |
| RLS + Alloc (Classical) | 0.46 s `[0.24, 1.60]` | 100% | 0.015 m `[0.014, 0.017]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | — / **0.43 ms** |
| Passive Adaptive | 0.44 s `[0.21, 1.15]` | 100% | **0.010 m** `[0.009, 0.012]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | — / 0.86 ms |
| Random Probing | **0.20 s** `[0.14, 0.30]` | 100% | 0.014 m `[0.012, 0.016]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | 0.3 / 0.86 ms |
| Active Only | 0.27 s `[0.19, 0.38]` | 100% | 0.061 m `[0.039, 0.094]` | **0.72 m** | **5/200** | 0.061 | 91.0% | 82.2 / 0.39 ms |
| **Integrated (Ours)** | **0.20 s** `[0.15, 0.25]` | **100%** | 0.015 m `[0.013, 0.018]` | **0.91 m** | **0/200** | — | **100.0%** | **79.4 / 0.87 ms** |

**Key Takeaways:**
1. **Statistically significant safety win in tight zero-wind flight:** `Integrated` eliminates all **`13/200` random-probing breaches** (**Fisher's exact $p = 0.00020$**), cuts median localization time `2.2×` vs. `Active Only` (`0.21 s` vs. `0.46 s`), and avoids the low-excitation failure mode of classical `RLS + Alloc` (`54%` ID, `3/200` breaches).
2. **Honest classical baseline & shallow-MLP findings:** Under continuous wind excitation, classical `RLS + Alloc` matches `Integrated` tracking (`0.015 m`) at half the control latency (`0.43 ms`), confirming that neural adaptation's advantage requires nonlinear dynamics or rank-deficient faults; likewise, on a shallow 3-layer MLP, all 5 layer-selection strategies achieve `100%` recovery within `0.001–0.003 m` RMSE.

---

## 4. Future Work (Caltech ARCL SURF 2027 Proposal Direction)

1. **Contraction / Input-to-State Stability (ISS) Bounds for Coupled Probing–Adaptation (Primary Direction):** Derive formal contraction / ISS bounds characterizing the closed-loop transient when an outer active-estimation planner injects persistent excitation simultaneously with inner-loop online neural weight updates—eliminating the fixed-PD rollout proxy currently used in `_predict_13_modes`.
2. **Underactuated, Rank-Deficient Multi-Actuator Faults (6-DOF):** Extend from full-rank single-thruster planar faults to rank-deficient 6-DOF spacecraft/quadrotor failures where classical linear control allocation (`rls_alloc`) becomes singular and nonlinear neural adaptation is strictly necessary.
3. **Clohessy–Wiltshire Orbital Relative Dynamics & Deeper Policies:** Replace planar linear-drag station-keeping with Clohessy–Wiltshire relative orbital mechanics and deeper nonlinear control policies to test whether Eq. (4) ACE internal-layer selection separates cleanly from last-layer adaptation.

---

## 5. Resume Bullet Points (Ready to Copy — Synced to v5)

* **Coupled Active Fault-Estimation & Exact-ACE Neural Adaptive Control for Multi-Agent Formations (Python, NumPy):**
  * Built a lag-free multi-rate autonomy stack coupling a **10 Hz chance-constrained belief MCTS planner** (`79.4–82.1 ms` p95) with a **20 Hz 13-mode hidden-thruster Bayes filter**, a **50 Hz exact Eq. (4) (`arXiv:2509.16837v2`, $N=120$ paired seeds) L2-damped single-layer neural adapter** (`0.85 ms` p95), and a **classical RLS + control allocation baseline** (`0.43 ms` p95).
  * Validated across **2,900 episodes** (two 200-seed × 6-arm regimes + 5-strategy layer ablations; 21 unit/regression tests), achieving **`0/200` clearance violations** and **`100%` recovery** in both regimes—significantly eliminating `13/200` random-probing breaches in tight zero-wind flight (**Fisher's exact $p = 0.00020$**, `0.21 s` ID vs. `>15 s` passive and `13.57 s` RLS) and `5/200` frozen-controller breaches (`4.1×` lower RMSE, `100%` vs. `91%` recovery) under `1.77 N` cross-flow.
