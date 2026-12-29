# Causal Fault Recovery Meets Active Planning

**Coupled Online Belief-Space Tree Planning (10 Hz) and Causality-Guided Neural Layer Adaptation (50 Hz) for Resilient Multi-Agent Formation Control**

![3-panel demo on Seed 11 (90.7% thruster loss): Nominal (4.05 s ID) vs. Active Only (0.77 m safety breach) vs. Integrated (0.35 s ID, 1.01 m safe, 0.049 m RMSE)](results/demo_preview.gif)

## Motivation & Research Gap

Resilient aerospace autonomy requires solving two tightly coupled problems simultaneously: **identifying** an abrupt actuator fault before it destabilizes the mission, and **adapting** the low-level controller to maintain safety and tracking. Two recent lines of research from Caltech's Autonomous Robotics and Control Lab (ARCL) address these halves separately:

1. **Active Fault Estimation Planning** (*Ragan, Rivière, Hadaegh, & Chung, Science Robotics 2024*): Uses online belief-space tree search to actively probe ambiguous faults while avoiding collisions, but assumes a **fixed low-level controller** that degrades during probing maneuvers.
2. **Causality-Guided Neural Layer Adaptation** (*Taheri, Chung, & Hadaegh, IEEE L-CSS 2026*): Adapts only the highest-attribution internal layer of a neural controller online to recover from faults, but relies on **passive state drift** to expose fault signatures.

This repository implements and benchmarks a **closed-loop two-rate architecture** that couples both mechanisms in a 100% pure-Python, reproducible 3-agent planar (2D + yaw) formation testbed.

---

## Architecture

```
                       b(k) (20 Hz Bayes Posterior)
    ┌─────────────────────────◄──────────────────────────┐
    │                                                    │
┌───▼───────────────────────────┐            ┌───────────┴──────────────┐
│  Active Tree Planner (10 Hz)  │            │    Fault Belief Filter   │
│  Belief MCTS + d_min barrier  │            │  5-bin discrete Bayes    │
└───┬───────────────────────────┘            └───────────▲──────────────┘
    │ ref traj (probing offsets)                         │ y(t) (noisy pose/vel)
┌───▼───────────────────────────┐    u(t)    ┌───────────┴──────────────┐
│  Causal Neural Control (50 Hz)├───────────►│  3-Agent Plant (100 Hz)  │
│  Highest-attribution layer    │            │  4-thruster X-rig (RK4)  │
│  Rank-1 update + L2 ball clip │◄ ─ ─ ─ ─ ─ ┤  30%–100% thrust fault   │
└───────────────────────────────┘  state e(t)└──────────────────────────┘
```

* **Plant (`env/`):** 3-agent planar rigid-body formation (`spacing = 1.08 m`, hard safety limit `d_min = 0.80 m`) with a redundant 4-thruster X-configuration that retains **full rank-3 controllability even under 100% single-thruster loss**, integrated at 100 Hz via vectorized RK4 under steady cross-flow disturbance and noisy pose/velocity observations.
* **Fault Belief Filter (`planner/belief_filter.py`):** 20 Hz 5-bin discrete Bayes filter over thruster effectiveness `η ∈ {1.00, 0.75, 0.50, 0.25, 0.00}` conditioned on the **actual commanded thrust** `u(t)` so inner-loop adaptation does not blind fault identification.
* **Active Belief-Space MCTS (`planner/active_mcts.py`):** 10 Hz shallow belief MCTS (`depth = 4`, `80 rollouts`) maximizing expected entropy reduction (mutual information) minus tracking error and a hard/soft inter-agent clearance barrier, with dual-control gating that suppresses probing once the fault is identified or during transient error spikes.
* **Causal Layer Adapter (`control/causal_adapter.py`):** 50 Hz 3-layer MLP (`13 → 32 → 32 → 4`) computing size-normalized per-layer causal attribution scores from closed-loop sliding-surface residuals and belief-weighted wrench deficits, updating **only the single highest-attribution layer** online with gradient clipping, L2-ball projection around nominal weights, and hard thrust saturation.

---

## 50-Seed Ablation Benchmark (30%–100% Thruster Loss)

![50-Seed Ablation Benchmark Composite](results/benchmark_composite.png)

All 4 ablations were evaluated on the exact same 50 randomized seeds (fault onset `t_f ∈ [2.5, 4.5] s`, loss `∈ [30%, 100%]`, 15 s post-fault window):

| Ablation | Median Time-to-ID | ID Rate | Formation RMSE (median) | Agent 1 RMSE (median) | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (Fixed + Frozen) | 1.45 s | 94% | 0.078 m | 0.134 m | 0.82 m | 0 | 96.0% | — | 0.20 ms |
| **Passive Adaptive** (Fixed + Causal) | 0.35 s | 100% | **0.009 m** | **0.009 m** | **0.91 m** | **0** | **100.0%** | — | 0.71 ms |
| **Active Only** (MCTS + Frozen) | 0.28 s | 98% | 0.088 m | 0.151 m | 0.75 m | 11 | 56.0% | 102.1 ms | 0.20 ms |
| **Integrated (Ours)** (MCTS + Causal) | **0.21 s** | **100%** | 0.034 m | 0.057 m | **0.91 m** | **0** | **100.0%** | **95.5 ms** | **0.69 ms** |

### Key Findings
* **Active probing without adaptation is unsafe:** `Active Only` triggers **11/50 clearance violations** (`0.75 m < 0.80 m`) and drops recovery to **56%**. Coupling the same planner with causal layer adaptation (`Integrated`) eliminates all violations (**0/50**), restores **100% recovery**, and cuts formation RMSE by **2.6×** (`0.088 m → 0.034 m`).
* **Fastest fault identification within real-time budgets:** `Integrated` identifies faults in **`0.21 s`** median (**6.9× faster than Nominal**, **1.7× faster than Passive Adaptive**) while meeting both real-time budgets (**`95.5 ms < 100 ms`** planner, **`0.69 ms < 20 ms`** controller).
* **Explicit dual-control tradeoff:** `Integrated` trades a small, bounded probing excursion (`0.034 m` vs. `0.009 m` RMSE, >7× tighter than the `0.25 m` recovery threshold) for **40% faster fault identification** (`0.21 s` vs. `0.35 s`).

---

## Quickstart & Reproducibility

```bash
pip install -r requirements.txt

# 1. Run unit & integration verification tests (13 tests)
pytest -v

# 2. (Optional) Retrain nominal 3-layer MLP weights
python -m control.train_nominal_mlp

# 3. Reproduce the full 50-seed x 4-ablation benchmark (~2.5 min on 6 cores)
python -m experiments.run_ablations --n-seeds 50 --workers 6

# 4. Regenerate the publication-style composite benchmark figure
python -m experiments.plot_results

# 5. Render the 20-second 3-panel HD highlight reel (Seed 11) + README preview GIF
python -m experiments.render_demo
```

---

## Repository Structure

```text
causal-active-fault-recovery/
├── env/                   # 3-agent 100 Hz RK4 rigid-body sim, formation refs & fault injector
├── planner/               # 20 Hz 5-bin discrete Bayes filter + 10 Hz belief-space MCTS
├── control/               # Nominal PD expert, 3-layer MLP, and 50 Hz causal layer adapter
├── experiments/           # Closed-loop runner, 50-seed ablation CLI, plot & MP4 renderers
├── tests/                 # 13 pytest unit & closed-loop verification tests
├── docs/                  # 1-page SURF/NREIP technical brief
└── results/               # 50-seed CSVs, benchmark_composite.png, demo.mp4, demo_preview.gif
```

## Future Work (SURF 2027 Extension)
* Extend the planar 3-DOF free-flyer plant to **6-DOF spacecraft / quadrotor MuJoCo dynamics** with wind gusts and sensor dropouts.
* Replace the 5-bin discrete Bayes filter with a **continuous particle filter / POMCPOW** for simultaneous multi-thruster faults.
* Derive formal **Lyapunov / contraction stability certificates** bounding the coupled probing-adaptation transient.

## References
1. Taheri, M., Chung, S.-J., & Hadaegh, F. Y. (2026). *Closing the Loop Inside Neural Networks: Causality-Guided Layer Adaptation for Fault Recovery Control.* IEEE Control Systems Letters, 9, 3137–3142.
2. Ragan, J., Rivière, B., Hadaegh, F. Y., & Chung, S.-J. (2024). *Online Tree-based Planning for Active Spacecraft Fault Estimation and Collision Avoidance.* Science Robotics, 9(93).
