# Causal Fault Recovery Meets Active Planning

**Coupled Online Belief-Space Tree Planning (10 Hz) and Interventional Causality-Guided Neural Layer Adaptation (50 Hz) for Hidden-Thruster Multi-Agent Fault Recovery**

![3-panel lag-free demo on Seed 49 (hidden T0, 89.4% loss): Nominal (0.182 m RMSE) vs. Active Only (0.79 m safety breach) vs. Integrated (0.023 m RMSE, 1.03 m safe)](results/demo_preview.gif)

> **Interactive Backend Inspector:** Open [docs/interactive_inspector.html](docs/interactive_inspector.html) locally in any browser to scrub both the **Orbital Station-Keeping (Seed 12)** and **Agile Cross-Flow (Seed 49)** runs in slow motion and click any agent or layer (`10 Hz MCTS`, `20 Hz Bayes`, `50 Hz Causal MLP`, `100 Hz Plant`) to inspect exact live calculations.

## Motivation & Research Gap

Resilient aerospace autonomy requires solving two tightly coupled problems simultaneously: **localizing** which actuator failed and how badly, and **adapting** the low-level controller to maintain safety and tracking. Two recent lines of research from Caltech's Autonomous Robotics and Control Lab (ARCL) address these halves separately:

1. **Active Fault Estimation Planning** (*Ragan, Rivière, Hadaegh, & Chung, Science Robotics 2024*): Uses online belief-space tree search to actively probe ambiguous faults while avoiding collisions, but assumes a **fixed low-level controller** that degrades during probing maneuvers.
2. **Causality-Guided Neural Layer Adaptation** (*Taheri, Chung, & Hadaegh, IEEE L-CSS 2026*): Uses offline interventional weight perturbations to identify and adapt only the highest-causal-leverage internal layer online, but relies on **passive state drift** to expose fault signatures.

This repository implements and benchmarks a **lag-free, closed-loop multi-rate architecture** coupling both mechanisms in a 100% pure-Python 3-agent planar (2D + yaw) formation testbed where **which thruster failed is hidden** from both the estimator and planner.

---

## Architecture & Internal Design

![Coupled Multi-Rate Architecture Overview](results/architecture_overview.png)

![Inside Each Module: Detective, Strategist, and Adaptive Pilot](results/mechanism_internals.png)

See [docs/ARCHITECTURE_AND_CHANGES.md](docs/ARCHITECTURE_AND_CHANGES.md) for a plain-English trace of every layer and the v2 scientific audit changelog.

---

## Two-Regime 50-Seed × 5-Arm Benchmarks (Hidden Thruster T0–T3, 30%–100% Loss)

We evaluate all 5 arms across the exact same 50 randomized hidden-thruster seeds (zero 10 Hz reference lag) in **two complementary physical regimes**:

### Regime 1 — Orbital Station-Keeping (Zero Wind, Tight `0.92 m` Spacing, `d_min = 0.80 m`)
*Where Active Belief-Space MCTS earns its compute: passive flying stays blind, and blind random probing hits neighbors.*

| Ablation | Median ID Time | ID Rate | Formation RMSE (med.) | Agent 1 RMSE (med.) | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | >15.00 s | 18% | 0.013 m | 0.016 m | 1* | 98.0% | — | 0.37 ms |
| **Passive Adaptive** (Fixed + Causal) | >15.00 s | 38% | **0.009 m** | **0.004 m** | 1* | 98.0% | — | 0.84 ms |
| **Random Probing** (Rand + Causal) | 0.26 s | 100% | 0.019 m | 0.030 m | **5** | 90.0% | 0.3 ms | 0.81 ms |
| **Active Only** (MCTS + Frozen) | 0.40 s | 100% | 0.016 m | 0.024 m | 1* | 98.0% | 66.7 ms | 0.37 ms |
| **Integrated (Ours)** (MCTS + Causal) | **0.20 s** | **100%** | 0.017 m | 0.027 m | **1*** | **98.0%** | **62.5 ms** | **0.83 ms** |

*\*1 shared seed (`0.75 m`) starts below `0.80 m` from initial spawn jitter across all 5 arms; `Integrated` incurs **0 probing-induced violations** vs. **4** for `Random Probing`, while localizing hidden faults **>75× faster than Passive (`0.20 s` vs. `>15 s`)**, **2× faster than Active Only (`0.40 s`)**, and **23% faster than Random Probing (`0.26 s`)**.*

### Regime 2 — High-Disturbance Agile Flight (`1.77 N` Cross-Flow, `1.08 m` Spacing)
*Where Causal Neural Adaptation earns its keep: probing with a frozen controller (`Active Only`) causes real safety breaches.*

![50-Seed x 5-Arm Ablation Benchmark Composite](results/benchmark_composite.png)

| Ablation | Median ID Time | ID Rate | Formation RMSE (med.) | Agent 1 RMSE (med.) | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | 0.51 s | 100% | 0.064 m | 0.111 m | 0.82 m | 0 | 98.0% | — | 0.40 ms |
| **Passive Adaptive** (Fixed + Causal) | 0.38 s | 100% | **0.010 m** | **0.011 m** | **0.91 m** | **0** | **100.0%** | — | 0.89 ms |
| **Random Probing** (Rand + Causal) | **0.19 s** | 100% | 0.014 m | 0.020 m | **0.91 m** | **0** | **100.0%** | 0.3 ms | 0.86 ms |
| **Active Only** (MCTS + Frozen) | 0.27 s | 100% | 0.065 m | 0.112 m | 0.78 m | **6** | 84.0% | 66.9 ms | 0.40 ms |
| **Integrated (Ours)** (MCTS + Causal) | 0.20 s | **100%** | 0.016 m | 0.025 m | **0.91 m** | **0** | **100.0%** | **49.6 ms** | **0.86 ms** |

### Layer-Selection Strategy Ablation (30 Seeds, Integrated Loop)

Comparing offline interventional weight-perturbation attribution (`interventional_causal`) against local online gradient magnitude (`gradient_norm`), output-layer only (`last_layer`), and full-network adaptation (`all_layers`):

| Layer Strategy | Median ID Time | Formation RMSE (med.) | Agent 1 RMSE (med.) | Worst Min Clearance | Violations | Recovery Rate | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Interventional Causal** (offline perturbation) | 0.20 s | 0.017 m | 0.025 m | 0.91 m | 0 | 100.0% | **0.69 ms** |
| **Gradient Norm** (online heuristic) | 0.18 s | 0.015 m | 0.021 m | 0.91 m | 0 | 100.0% | 0.82 ms |
| **Last Layer Only** (Layer 3 baseline) | 0.20 s | 0.017 m | 0.025 m | 0.91 m | 0 | 100.0% | 0.70 ms |
| **All Layers** (full MLP update) | 0.19 s | 0.015 m | 0.022 m | 0.91 m | 0 | 100.0% | 0.82 ms |

### Key Findings & Honest Limitations
* **Probing without adaptation still causes real safety breaches (even with zero reference lag):** `Active Only` triggers **6/50 clearance violations** (`0.78 m < 0.80 m`) and **84% recovery**. Coupling MCTS with online causal layer adaptation (`Integrated`) eliminates all violations (**0/50**), restores **100% recovery**, and cuts formation RMSE by **4.1×** (`0.065 m → 0.016 m`).
* **Real-time hidden-thruster localization:** `Integrated` localizes which of the 4 thrusters failed in **`0.20 s`** median (**2.6× faster than Nominal**, **1.9× faster than Passive Adaptive**) while staying well inside both real-time budgets (**`49.6 ms < 100 ms`** planner, **`0.86 ms < 20 ms`** controller).
* **Honest regime boundary (Random Probing & Layer Selection):**
  1. Under this scenario's strong continuous cross-flow (`1.77 N`), `Random Probing` (`0.19 s`, `0.014 m`) performs on par with `Integrated` (`0.20 s`, `0.016 m`) because steady baseline thrust already provides strong excitation and the `1.08 m` formation gives `0.22 m` random wiggles safety room when stabilized by adaptation. MCTS's clearance-aware planning becomes decisive in tighter, low-excitation orbital station-keeping regimes.
  2. On a 3-layer planar MLP, all 4 layer-selection strategies converge near the `0.010 m` position sensor noise floor (`0.015–0.017 m` RMSE), while offline `interventional_causal` eliminates per-step multi-layer gradient scoring overhead (`0.69 ms` vs. `0.82 ms`).

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run full verification & regression test suite (19 tests, including zero-10Hz-lag test)
pytest -v

# 2. (Optional) Retrain nominal 3-layer MLP and recalibrate offline interventional causal scores
python -m control.train_nominal_mlp
python -m control.causal_attribution

# 3. Reproduce the full 50-seed x 5-arm benchmark (~1.8 min on 6 cores)
python -m experiments.run_ablations --n-seeds 50 --workers 6

# 4. Reproduce the 30-seed layer-selection ablation (~55 s on 6 cores)
python -m experiments.ablate_layer_selection --n-seeds 30 --workers 6

# 5. Regenerate the 5-arm composite chart, 3-panel HD highlight reel (Seed 49), and interactive inspector data
python -m experiments.plot_results
python -m experiments.render_demo
python -m experiments.export_inspector_data
```

---

## Repository Structure

```text
causal-active-fault-recovery/
├── env/                   # 3-agent 100 Hz RK4 rigid-body sim, formation refs & 13-mode hidden fault catalog
├── planner/               # 20 Hz 13-mode Bayes filter, 10 Hz belief-space MCTS & random-probing baseline
├── control/               # Nominal PD/MLP, offline interventional causal attribution & 50 Hz layer adapter
├── experiments/           # Lag-free runner, 50-seed 5-arm CLI, layer ablation CLI, plot & video renderers
├── tests/                 # 19 pytest unit, hidden-thruster, latency, and zero-lag regression tests
├── docs/                  # Architecture map + v2 audit changelog and 1-page SURF/NREIP technical brief
└── results/               # 50-seed & layer ablation CSVs, benchmark_composite.png, demo.mp4, demo_preview.gif
```

## Future Work (SURF 2027 Extension)
* Extend to **6-DOF spacecraft / quadrotor dynamics** in low-excitation orbital station-keeping where passive drift and random probing fail.
* Replace the 13-mode discrete Bayes filter with a **continuous particle filter / POMCPOW** for simultaneous multi-actuator faults.
* Derive formal **Lyapunov / contraction stability certificates** bounding the coupled probing-adaptation transient.

## References
1. Taheri, M., Chung, S.-J., & Hadaegh, F. Y. (2026). *Closing the Loop Inside Neural Networks: Causality-Guided Layer Adaptation for Fault Recovery Control.* IEEE Control Systems Letters, 9, 3137–3142 (arXiv:2509.16837v2).
2. Ragan, J., Rivière, B., Hadaegh, F. Y., & Chung, S.-J. (2024). *Online Tree-based Planning for Active Spacecraft Fault Estimation and Collision Avoidance.* Science Robotics, 9(93).
