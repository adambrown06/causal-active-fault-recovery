# Causal Fault Recovery Meets Active Planning

**An Honest Two-Regime Study of Coupled Chance-Constrained Active Fault Probing (10 Hz) and Signed-ACE Neural Layer Adaptation (50 Hz) for Hidden-Thruster Multi-Agent Formations**

![3-panel lag-free v4 demo on Seed 23 (hidden T0, 82.7% loss): Nominal (0.177 m RMSE) vs. Active Only (0.78 m safety breach) vs. Integrated (0.027 m RMSE, 1.04 m safe)](results/demo_preview.gif)

> **Interactive Backend Inspector:** Open [docs/interactive_inspector.html](docs/interactive_inspector.html) locally in any browser to scrub both the **Orbital Station-Keeping (Seed 12)** and **Agile Cross-Flow (Seed 23)** runs in slow motion and click any agent or layer (`10 Hz MCTS`, `20 Hz Bayes`, `50 Hz Causal MLP`, `100 Hz Plant`) to inspect exact live calculations.

## Motivation & Scope

Resilient aerospace autonomy requires solving two coupled problems: **localizing** which actuator failed and how badly, and **adapting** the low-level controller to stay safe. Two recent lines from Caltech's Autonomous Robotics and Control Lab (ARCL) address these halves separately:

1. **s-FEAST Active Fault Estimation** (*Ragan, Rivière, Hadaegh, & Chung, Science Robotics 2024*): Uses online belief-space tree search with probabilistic safety constraints to actively probe ambiguous faults, but assumes a **fixed low-level controller**. *(Our 10 Hz planner implements a lightweight, laptop-speed multi-step (`0.30 s`) chance-constrained MCTS inspired by s-FEAST—not the full continuous POMCPOW / concentration-inequality framework of the paper.)*
2. **Causality-Guided Neural Layer Adaptation** (*Taheri, Chung, & Hadaegh, IEEE L-CSS 2026 / arXiv:2509.16837v2*): Uses offline causal layer attribution to select an internal layer for online adaptation, but relies on **passive state drift** to expose faults. *(Note on our MVP: with undirected random weight perturbations, all three offline `ACE^l` scores are positive, so `argmin` selects the least-sensitive layer—Layer 2—rather than reproducing Taheri et al.'s negative-valued causal scores. We report this transparently in the layer ablation below.)*

This repository couples both ideas into a **lag-free, 100% pure-Python 3-agent planar (2D + yaw) MVP** where **which of the 4 thrusters failed is hidden** from both the estimator and planner, and asks a direct empirical question: **when does planned chance-constrained probing + online neural adaptation actually beat cheap random probing and passive adaptation?**

---

## Architecture & Internal Design

![Coupled Multi-Rate Architecture Overview](results/architecture_overview.png)

![Inside Each Module: Detective, Strategist, and Adaptive Pilot](results/mechanism_internals.png)

See [docs/ARCHITECTURE_AND_CHANGES.md](docs/ARCHITECTURE_AND_CHANGES.md) for a plain-English trace of every layer and audit history.

---

## Two-Regime 50-Seed × 5-Arm Benchmarks (Hidden Thruster T0–T3, 30%–100% Loss)

All 5 arms are evaluated on the exact same 50 randomized hidden-thruster seeds (zero 10 Hz reference lag, bit-for-bit verified by regression test) across **two complementary physical regimes**:

### Regime 1 — Orbital Station-Keeping (Zero Wind, Tight `0.92 m` Spacing, `d_min = 0.80 m`)
*Where planned chance-constrained probing earns its compute: passive flight stays blind (`>15 s`), and cheap random probing hits neighbors (`3/50` breaches).*

| Ablation | Median ID Time | ID Rate | Formation RMSE (med.) | Agent 1 RMSE (med.) | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | >15.00 s | 18% | 0.013 m | 0.016 m | 0.84 m | 0 | 100.0% | — | 0.31 ms |
| **Passive Adaptive** (Fixed + Causal) | >15.00 s | 46% | **0.009 m** | **0.004 m** | 0.84 m | 0 | 100.0% | — | 0.69 ms |
| **Random Probing** (Rand + Causal) | **0.22 s** | 100% | 0.020 m | 0.031 m | **0.76 m** | **3** | 94.0% | 0.3 ms | 0.70 ms |
| **Active Only** (MCTS + Frozen) | 0.43 s | 100% | 0.017 m | 0.025 m | 0.84 m | 0 | 100.0% | 61.6 ms | 0.31 ms |
| **Integrated (Ours)** (MCTS + Causal) | **0.22 s** | **100%** | 0.019 m | 0.029 m | **0.84 m** | **0** | **100.0%** | **59.6 ms** | **0.70 ms** |

### Regime 2 — High-Disturbance Agile Flight (`1.77 N` Cross-Flow, `1.08 m` Spacing)
*Where online neural adaptation earns its keep: probing with a frozen controller (`Active Only`) still breaches clearance (`3/50`), while coupling eliminates breaches and cuts RMSE by 3.8×.*

![50-Seed x 5-Arm Ablation Benchmark Composite](results/benchmark_composite.png)

| Ablation | Median ID Time | ID Rate | Formation RMSE (med.) | Agent 1 RMSE (med.) | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | 0.51 s | 100% | 0.064 m | 0.111 m | 0.82 m | 0 | 98.0% | — | 0.31 ms |
| **Passive Adaptive** (Fixed + Causal) | 0.39 s | 100% | **0.010 m** | **0.012 m** | **0.91 m** | **0** | **100.0%** | — | 0.70 ms |
| **Random Probing** (Rand + Causal) | 0.20 s | 100% | 0.014 m | 0.021 m | **0.91 m** | **0** | **100.0%** | 0.3 ms | 0.69 ms |
| **Active Only** (MCTS + Frozen) | 0.26 s | 100% | 0.064 m | 0.111 m | 0.78 m | **3** | 88.0% | 58.4 ms | 0.31 ms |
| **Integrated (Ours)** (MCTS + Causal) | **0.19 s** | **100%** | 0.017 m | 0.025 m | **0.91 m** | **0** | **100.0%** | **52.6 ms** | **0.70 ms** |

### Layer-Selection Strategy Ablation (50 Seeds × 5 Strategies, Both Regimes, L2 Weight-Decay Damping)

With undirected Gaussian weight perturbations (`ε = 0.25`), all three average cost deltas are **positive** (`Agile`: `[+0.000857, +0.000109, +0.000282]`; `Orbital`: `[+0.000431, +0.000210, +0.000905]`), so `argmin` picks **Layer 2**—the layer *least* perturbed by noise, not the highest-leverage layer (unlike Taheri et al., where scores are negative). Comparing all 5 strategies under identical `Integrated` loops with L2 weight-decay damping (`σ_mod = 0.015`, no formal stability proof):

| Layer Strategy | Orbital (ID / Form RMSE / A1 RMSE / Viols / p95) | Agile Wind (ID / Form RMSE / A1 RMSE / Viols / p95) |
| :--- | :---: | :---: |
| **Offline Perturbation (`argmin`)** (per-thr.) | 0.22 s / 0.019 m / 0.029 m / 0 / **0.70 ms** | 0.19 s / 0.017 m / 0.025 m / 0 / **0.69 ms** |
| **Global Perturbation (`argmin`)** (Layer 2) | 0.22 s / 0.019 m / 0.029 m / 0 / **0.69 ms** | 0.19 s / 0.016 m / 0.024 m / 0 / 0.71 ms |
| **Gradient Norm** (online heuristic) | 0.20 s / **0.015 m** / **0.022 m** / 0 / 0.79 ms | **0.18 s** / 0.015 m / **0.021 m** / 0 / 0.78 ms |
| **Last Layer Only** (Layer 3 baseline) | 0.22 s / 0.017 m / 0.025 m / 0 / **0.68 ms** | 0.20 s / **0.014 m** / **0.021 m** / 0 / **0.69 ms** |
| **All Layers** (full MLP update) | **0.18 s** / 0.018 m / 0.027 m / 0 / 0.83 ms | **0.18 s** / 0.016 m / 0.024 m / 0 / 0.84 ms |

### Key Findings & Honest Limitations
* **When planned probing beats cheap random probing:** In **Orbital Station-Keeping** (`0.92 m` tight spacing, zero wind), `Passive Adaptive` stays blind (`>15 s`, only `46%` localized), and `Random Probing` causes **`3/50` safety breaches** (`94%` recovery). `Integrated` matches the **`0.22 s`** localization speed with **`0/50` breaches**, **`100%` recovery**, and **1.95× faster ID than `Active Only` (`0.43 s`)** inside **`59.6 ms` p95**.
* **When online neural adaptation is essential:** In **Agile Cross-Flow Flight** (`1.77 N` wind), `Active Only` breaches clearance **`3/50` times** (`88%` recovery, `0.064 m` RMSE). Coupling with online adaptation (`Integrated`) drops breaches to **`0/50`**, restores **`100%` recovery**, and cuts formation RMSE by **3.8×** (`0.064 m → 0.017 m`) at **`52.6 ms` p95**.
* **Measured chance-filter pruning rate (transparent audit):** Across all 50 seeds (`9,246` 10 Hz planner steps per arm), the `0.30 s` horizon filter pruned ≥1 action on **`14/9,246` steps (`0.15%`, `13/50` episodes)** in Orbital `Integrated`, **`2/9,246` (`0.02%`, `1/50`)** in Orbital `Active Only`, **`18/9,246` (`0.19%`, `6/50`)** in Agile `Active Only`, and **`0/9,246` (`0%`)** in Agile `Integrated`. Most safety separation therefore comes from the MCTS clearance barrier and online adaptation rather than frequent hard pruning.
* **Honest negative/neutral findings:**
  1. **No ID-speed win over random probing in orbital, and slight (`0.01 s`) in wind:** In orbital flight, `Integrated`'s win over `Random Probing` is **safety** (`0/50` vs. `3/50` breaches, `100%` vs. `94%` recovery), not raw ID speed (`0.22 s` tie). In windy flight, `Random Probing` (`0.20 s`, `0.014 m`) is practically on par with `Integrated` (`0.19 s`, `0.017 m`), and `Passive Adaptive` always tracks tightest (`0.009–0.010 m`) because it never probes.
  2. **Layer selection (`argmin` on positive scores) trails `last_layer` and `gradient_norm`:** Choosing Layer 2 via `argmin` on positive random-perturbation scores yields the highest median RMSE of the 5 strategies (`0.019 m` orbital / `0.017 m` agile vs. `0.015–0.017 m` for `gradient_norm` and `last_layer`), though all 5 achieve `100%` recovery and `0/50` breaches.

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run full verification & regression test suite (20 tests: zero-lag, custom attribution, latency)
pytest -v

# 2. (Optional) Retrain nominal 3-layer MLP and recalibrate offline signed ACE^l scores
python -m control.train_nominal_mlp
python -m control.causal_attribution

# 3. Reproduce both 50-seed x 5-arm benchmarks (~2 min each on 6 cores)
python -m experiments.run_orbital_stress --n-seeds 50 --workers 6
python -m experiments.run_ablations --n-seeds 50 --workers 6

# 4. Reproduce both 50-seed x 5-strategy layer-selection ablations
python -m experiments.ablate_layer_selection --regime orbital --n-seeds 50 --workers 6
python -m experiments.ablate_layer_selection --regime agile --n-seeds 50 --workers 6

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
├── env/                   # 3-agent 100 Hz RK4 rigid-body sim, formation refs & 13-mode hidden fault catalog
├── planner/               # 20 Hz 13-mode Bayes filter, 10 Hz multi-step chance-constrained MCTS & random baseline
├── control/               # Nominal PD/MLP, offline signed ACE^l attribution & 50 Hz σ-mod causal adapter
├── experiments/           # Lag-free runner, 50-seed orbital/agile CLIs, layer ablation CLI, plot/video/inspector tools
├── tests/                 # 20 pytest unit, hidden-thruster, latency, attribution, and zero-lag regression tests
├── docs/                  # Architecture map, 1-page SURF/NREIP technical brief, and interactive HTML inspector
└── results/               # All 50-seed & layer ablation CSVs, figures, demo.mp4, and demo_preview.gif
```

## Future Work (SURF 2027 Extension)
* Extend to **6-DOF spacecraft / quadrotor dynamics** with simultaneous multi-actuator and sensor faults.
* Implement full continuous **POMCPOW / concentration-inequality s-FEAST** and evaluate signed `ACE^l` on deeper nonlinear policies where internal layer choice separates meaningfully from last-layer adaptation.
* Derive formal **Lyapunov / contraction stability certificates** bounding the coupled probing-adaptation transient.

## References
1. Taheri, M., Chung, S.-J., & Hadaegh, F. Y. (2026). *Closing the Loop Inside Neural Networks: Causality-Guided Layer Adaptation for Fault Recovery Control.* IEEE Control Systems Letters, 9, 3137–3142 (arXiv:2509.16837v2).
2. Ragan, J., Rivière, B., Hadaegh, F. Y., & Chung, S.-J. (2024). *Online Tree-based Planning for Active Spacecraft Fault Estimation and Collision Avoidance.* Science Robotics, 9(93).
