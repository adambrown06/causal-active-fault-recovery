# Causal Fault Recovery Meets Active Planning

**An Honest Two-Regime 200-Seed Study of Coupled Chance-Constrained Active Fault Probing (10 Hz), Signed-ACE Neural Layer Adaptation (50 Hz), and Classical RLS Control Allocation for Hidden-Thruster Multi-Agent Formations**

![3-panel lag-free v5 demo on Seed 23 (hidden T0, 82.7% loss): Nominal (0.177 m RMSE) vs. Active Only (0.78 m safety breach) vs. Integrated (0.027 m RMSE, 1.04 m safe)](results/demo_preview.gif)

> **Interactive Backend Inspector:** Open [docs/interactive_inspector.html](docs/interactive_inspector.html) locally in any browser to scrub both the **Zero-Wind Tight-Formation (Seed 12)** and **Agile Cross-Flow (Seed 23)** runs in slow motion and click any agent or layer (`10 Hz MCTS`, `20 Hz Bayes`, `50 Hz Causal MLP`, `100 Hz Plant`) to inspect exact live calculations.

## Motivation & Scope

Resilient aerospace autonomy requires solving two coupled problems: **localizing** which actuator failed and how badly, and **adapting** the low-level controller to stay safe. Two recent lines from Caltech's Autonomous Robotics and Control Lab (ARCL) address these halves separately:

1. **s-FEAST Active Fault Estimation** (*Ragan, Rivière, Hadaegh, & Chung, Science Robotics 2024*): Uses online belief-space tree search with probabilistic safety constraints to actively probe ambiguous faults, but assumes a **fixed low-level controller**. *(Our 10 Hz planner implements a lightweight, laptop-speed multi-step (`0.30 s`) chance-constrained MCTS inspired by s-FEAST—not the full continuous POMCPOW / concentration-inequality framework of the paper—and uses an inlined fixed-PD rollout proxy in `_predict_13_modes` rather than rolling out the adapting MLP.)*
2. **Causality-Guided Neural Layer Adaptation** (*Taheri, Chung, & Hadaegh, IEEE L-CSS 2026 / arXiv:2509.16837v2*): Uses offline causal layer attribution to select an internal layer for online adaptation, but relies on **passive state drift** to expose faults. *(Implemented verbatim from Section III-B Eq. (4) in `control/causal_attribution.py` with $N=120$ paired Gaussian perturbations $\Delta_\ell^{(j)} \sim \mathcal{N}(0, 0.03^2 I)$ on $W_\ell$, standard errors, and $\ell^* = \arg\min_\ell \widehat{\mathrm{ACE}}_\ell$.)*

This repository couples both ideas into a **lag-free, 100% pure-Python 3-agent planar (2D + yaw) MVP** (`env/dynamics.py`: rigid-body dynamics with linear drag `drag_lin=0.20, drag_ang=0.05`; no Clohessy–Wiltshire orbital terms) where **which of the 4 thrusters failed is hidden** from both the estimator and planner. Because every single-thruster failure on the 4-thruster X-rig leaves $\operatorname{rank}(B) = 3$, we also benchmark directly against the **classical control-theoretic baseline: 20 Hz online Recursive Least Squares (RLS) + 50 Hz damped pseudoinverse control allocation (`rls_alloc`)**.

---

## Architecture & Internal Design

![Coupled Multi-Rate Architecture Overview](results/architecture_overview.png)

![Inside Each Module: Detective, Strategist, and Adaptive Pilot](results/mechanism_internals.png)

See [docs/ARCHITECTURE_AND_CHANGES.md](docs/ARCHITECTURE_AND_CHANGES.md) for a plain-English trace of every layer and full v1→v5 audit history.

---

## Two-Regime 200-Seed × 6-Arm Benchmarks (Hidden Thruster T0–T3, 30%–100% Loss)

All 6 arms are evaluated on the exact same **200 randomized hidden-thruster seeds** (2,400 total benchmark episodes; zero 10 Hz reference lag verified bit-for-bit by regression test) across **two complementary regimes**. We report **medians with IQRs `[Q25, Q75]`** and **two-sided Fisher's exact $p$-values** on clearance violations vs. `Integrated`.

### Regime 1 — Zero-Wind Tight-Formation Station-Keeping (`0 N` Wind, Tight `0.92 m` Spacing, `d_min = 0.80 m`)
*Where planned chance-constrained probing earns its compute: passive flight and classical RLS stay blind or under-excited, while cheap random probing causes statistically significant safety breaches (`13/200` vs. `0/200`, Fisher's exact $p = 0.00020$).*

| Ablation | Median ID Time `[Q25, Q75]` | ID Rate | Form. RMSE `[Q25, Q75]` | Worst Min Clr | Violations (`<0.80 m`) | Fisher $p$ vs. Int. | Recovery Rate | Plan p95 / Ctrl p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | >15.00 s `[15.0, 15.0]` | 12% | 0.013 m `[0.011, 0.016]` | 0.84 m | 0/200 | 1.000 | 100.0% | — / 0.39 ms |
| **RLS + Alloc** (Classical Baseline) | 13.57 s `[4.31, 15.0]` | 54% | 0.010 m `[0.009, 0.010]` | **0.04 m** | **3/200** | 0.248 | 98.5% | — / **0.43 ms** |
| **Passive Adaptive** (Fixed + Causal) | >15.00 s `[15.0, 15.0]` | 24% | **0.009 m** `[0.008, 0.009]` | 0.84 m | 0/200 | 1.000 | 100.0% | — / 0.84 ms |
| **Random Probing** (Rand + Causal) | 0.23 s `[0.14, 0.37]` | 100% | 0.022 m `[0.019, 0.024]` | **0.75 m** | **13/200** | **0.00020** | 93.5% | 0.3 ms / 0.85 ms |
| **Active Only** (MCTS + Frozen) | 0.46 s `[0.34, 0.73]` | 100% | 0.016 m `[0.014, 0.019]` | 0.84 m | 0/200 | 1.000 | 100.0% | 84.0 ms / 0.39 ms |
| **Integrated (Ours)** (MCTS + Eq. 4 ACE) | **0.21 s** `[0.17, 0.25]` | **100%** | 0.019 m `[0.017, 0.020]` | **0.84 m** | **0/200** | — | **100.0%** | **82.1 ms / 0.85 ms** |

### Regime 2 — High-Disturbance Agile Cross-Flow (`1.77 N` Cross-Flow Wind, `1.08 m` Spacing)
*Where online adaptation eliminates frozen-controller probing breaches (`5/200` → `0/200`; recovery `91.0%` → `100.0%`, Fisher's exact $p = 1.4 \times 10^{-5}$) and classical `RLS + Alloc` matches `Integrated` RMSE when wind provides free excitation.*

![200-Seed x 6-Arm Ablation Benchmark Composite](results/benchmark_composite.png)

| Ablation | Median ID Time `[Q25, Q75]` | ID Rate | Form. RMSE `[Q25, Q75]` | Worst Min Clr | Violations (`<0.80 m`) | Fisher $p$ vs. Int. | Recovery Rate | Plan p95 / Ctrl p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | 0.60 s `[0.33, 1.70]` | 100% | 0.062 m `[0.038, 0.090]` | 0.82 m | 0/200 | 1.000 | 98.0% | — / 0.40 ms |
| **RLS + Alloc** (Classical Baseline) | 0.46 s `[0.24, 1.60]` | 100% | 0.015 m `[0.014, 0.017]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | — / **0.43 ms** |
| **Passive Adaptive** (Fixed + Causal) | 0.44 s `[0.21, 1.15]` | 100% | **0.010 m** `[0.009, 0.012]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | — / 0.86 ms |
| **Random Probing** (Rand + Causal) | **0.20 s** `[0.14, 0.30]` | 100% | 0.014 m `[0.012, 0.016]` | **0.91 m** | **0/200** | 1.000 | **100.0%** | 0.3 ms / 0.86 ms |
| **Active Only** (MCTS + Frozen) | 0.27 s `[0.19, 0.38]` | 100% | 0.061 m `[0.039, 0.094]` | **0.72 m** | **5/200** | 0.061 | 91.0% | 82.2 ms / 0.39 ms |
| **Integrated (Ours)** (MCTS + Eq. 4 ACE) | **0.20 s** `[0.15, 0.25]` | **100%** | 0.015 m `[0.013, 0.018]` | **0.91 m** | **0/200** | — | **100.0%** | **79.4 ms / 0.87 ms** |

### Offline Eq. (4) ACE Attribution ($N=120$ Paired Seeds) & 5-Strategy Layer Ablation (50 Seeds)

Using verbatim Section III-B Eq. (4) from `arXiv:2509.16837v2` with **$N=120$ paired perturbations** ($\Delta_\ell^{(j)} \sim \mathcal{N}(0, 0.03^2 I)$ on $W_\ell$, reused across all 8 fault scenarios to report honest standard errors):
* **Agile Cross-Flow (`control/weights/causal_attribution.json`):** `L1 = +0.0413 ± 0.0162`, **`L2 = -0.0115 ± 0.0080` (`argmin`)**, `L3 = +0.0183 ± 0.0108` (per-thruster `[L2, L2, L3, L1]`).
* **Zero-Wind Tight-Formation (`control/weights/orbital_causal_attribution.json`):** **`L1 = +0.1327 ± 0.0142` (`argmin`)**, `L2 = +0.1352 ± 0.0096` *(statistically indistinguishable from L1 within 1 SE)*, `L3 = +0.1674 ± 0.0120` (per-thruster `[L3, L1, L2, L1]`).

Comparing all 5 layer-selection strategies under identical `Integrated` loops with L2 weight-decay damping (`σ_mod = 0.015`, no formal stability proof):

| Layer Strategy | Zero-Wind Tight-Formation (ID / Form RMSE / A1 RMSE / Viols / p95) | Agile Cross-Flow (ID / Form RMSE / A1 RMSE / Viols / p95) |
| :--- | :---: | :---: |
| **Exact Eq. (4) ACE (`argmin`)** (per-thr.) | 0.19 s / 0.019 m / 0.029 m / 0 / **0.85 ms** | 0.19 s / 0.015 m / 0.022 m / 0 / 0.90 ms |
| **Global Eq. (4) ACE** (single winner) | 0.19 s / 0.019 m / 0.029 m / 0 / 0.86 ms | 0.19 s / 0.016 m / 0.024 m / 0 / **0.89 ms** |
| **Gradient Norm** (online heuristic) | 0.20 s / **0.016 m** / **0.023 m** / 0 / 0.95 ms | **0.18 s** / 0.015 m / 0.022 m / 0 / 1.00 ms |
| **Last Layer Only** (Layer 3 baseline) | 0.22 s / 0.017 m / 0.025 m / 0 / **0.85 ms** | 0.20 s / **0.014 m** / **0.021 m** / 0 / **0.89 ms** |
| **All Layers** (full MLP update) | **0.18 s** / 0.018 m / 0.027 m / 0 / 1.02 ms | **0.18 s** / 0.016 m / 0.024 m / 0 / 1.06 ms |

### Key Findings & Honest Limitations
* **Statistically significant safety win over random probing in tight zero-wind flight:** Across 200 seeds in **Zero-Wind Tight-Formation Station-Keeping**, `Random Probing` causes **`13/200` clearance breaches** (`93.5%` recovery) while `Integrated` achieves **`0/200` breaches** (`100.0%` recovery, **two-sided Fisher's exact $p = 0.00020$**), faster & tighter localization (`0.21 s` `[0.17, 0.25]` vs. `0.23 s` `[0.14, 0.37]` random and `0.46 s` `[0.34, 0.73]` `Active Only`), and **>70× faster localization than `Passive Adaptive` (`>15.0 s`, 24% ID)**.
* **Classical `RLS + Control Allocation` comparison (crucial control-theory insight):**
  * Under **strong cross-flow wind** (free persistent excitation), classical `rls_alloc` **matches `Integrated` tracking (`0.015 m` RMSE)** with `0/200` breaches at **half the control latency (`0.43 ms` vs. `0.87 ms`)**, while localizing `2.3×` slower (`0.46 s` vs. `0.20 s`).
  * Under **zero-wind low excitation**, `rls_alloc` without active probing suffers poor identifiability (`54%` ID, `13.57 s` median) and transient mis-allocation causing **`3/200` severe clearance breaches** (`0.04 m` worst clearance) — directly illustrating why active excitation is essential even for classical linear adaptive control.
* **Measured hard chance-filter pruning rate (transparent 200-seed audit):** Across `37,111` 10 Hz planner steps per arm (200 seeds), hard root pruning (`P_viol > 0.05`) fired on **`58/37,111` steps (`0.16%`, `50/200` episodes)** in Zero-Wind `Integrated`, **`18/37,111` (`0.05%`, `13/200`)** in Zero-Wind `Active Only`, **`61/37,111` (`0.16%`, `18/200`)** in Agile `Active Only`, and **`0/37,111` (`0.00%`)** in Agile `Integrated`. Almost all collision avoidance therefore comes from the MCTS **soft clearance barrier** (`w_clearance`), with hard root pruning acting as a rare safety veto.
* **Honest architectural & scope limitations:**
  1. **Decoupled planner rollout model:** `ActiveMCTSPlanner._predict_13_modes` rolls out an inlined fixed-PD proxy rather than the adapting MLP, so the planner does not yet model the coupled probing–adaptation transient.
  2. **Shallow 3-layer MLP ceiling:** In Zero-Wind, all three Eq. (4) ACE scores are positive with L1 and L2 within 1 SE; across both regimes, `last_layer` and `gradient_norm` match or edge out `Eq. (4) ACE` by `0.001–0.003 m` on median RMSE.
  3. **Full-rank linear plant:** Single-thruster loss preserves $\operatorname{rank}(B)=3$, which is why classical `RLS + Alloc` is so strong under wind; neural adaptation's true advantage requires nonlinear/unmodeled dynamics or rank-deficient faults.

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run full verification & regression test suite (21 tests: RLS, zero-lag, chance-risk, attribution)
pytest -v

# 2. (Optional) Retrain both nominal 3-layer MLPs and recalibrate N=120 paired Eq. (4) ACE scores
python -m control.train_nominal_mlp --regime agile
python -m control.train_nominal_mlp --regime zero_wind
python -m control.causal_attribution

# 3. Reproduce both 200-seed x 6-arm benchmarks (~8 min each on 8 cores)
python -m experiments.run_orbital_stress --n-seeds 200 --workers 8
python -m experiments.run_ablations --n-seeds 200 --workers 8

# 4. Reproduce both 50-seed x 5-strategy layer-selection ablations
python -m experiments.ablate_layer_selection --regime orbital --n-seeds 50 --workers 8
python -m experiments.ablate_layer_selection --regime agile --n-seeds 50 --workers 8

# 5. Regenerate composite chart, architecture figures, 3-panel Seed 23 video, and interactive inspector
python -m experiments.plot_results
python -m experiments.draw_architecture
python -m experiments.render_demo
python -m experiments.export_inspector_data
```

---

## Repository Structure

```text
causal-active-fault-recovery/
├── env/                   # 3-agent 100 Hz RK4 rigid-body sim (linear drag), formation refs & 13-mode faults
├── planner/               # 20 Hz 13-mode Bayes filter, 10 Hz multi-step chance-constrained MCTS & random baseline
├── control/               # Nominal PD/MLP, classical RLS+Alloc baseline, N=120 Eq. (4) ACE & 50 Hz adapter
├── experiments/           # Lag-free runner, 200-seed regime CLIs, layer ablation CLI, plot/video/inspector tools
├── tests/                 # 21 pytest unit, RLS, hidden-thruster, latency, attribution & zero-lag regression tests
├── docs/                  # Architecture map, 1-page SURF/NREIP technical brief, and interactive HTML inspector
└── results/               # All 200-seed & layer ablation CSVs, figures, demo.mp4, and demo_preview.gif
```

## Future Work (Caltech ARCL SURF 2027 Research Direction)
1. **Contraction / Input-to-State Stability (ISS) Bounds for Coupled Probing & Neural Adaptation (Primary Pitch):** Derive formal contraction / ISS certificates bounding the closed-loop transient between persistent active excitation (probing offsets) and bounded online neural layer weight updates—resolving the fixed-PD rollout decoupling in `_predict_13_modes`.
2. **Underactuated, Rank-Deficient Multi-Actuator Faults (6-DOF):** Extend from full-rank single-thruster planar faults to rank-deficient 6-DOF spacecraft / quadrotor failures (e.g., dual-thruster or rotor loss) where classical linear control allocation (`rls_alloc`) breaks down and nonlinear policy adaptation is genuinely required.
3. **True Clohessy–Wiltshire Orbital Dynamics & Deeper Nonlinear Policies:** Evaluate verbatim Eq. (4) ACE attribution on deeper nonlinear control policies under Clohessy–Wiltshire relative orbital dynamics where internal layer choice separates meaningfully from last-layer adaptation.

## References
1. Taheri, M., Chung, S.-J., & Hadaegh, F. Y. (2026). *Closing the Loop Inside Neural Networks: Causality-Guided Layer Adaptation for Fault Recovery Control.* IEEE Control Systems Letters, 9, 3137–3142 (arXiv:2509.16837v2).
2. Ragan, J., Rivière, B., Hadaegh, F. Y., & Chung, S.-J. (2024). *Online Tree-based Planning for Active Spacecraft Fault Estimation and Collision Avoidance.* Science Robotics, 9(93).
