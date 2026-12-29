# Technical Brief: Causal Fault Recovery Meets Active Planning

**Author:** Adam Brown (Florida Atlantic University)  
**Target Programs:** Caltech SURF 2027 (ARCL) & NREIP  
**Artifacts:** Reproducible Python codebase, 50-seed ablation CSVs, composite IQR benchmark figure, and 30-second side-by-side HD demo video (`results/demo.mp4`).

---

## 1. Problem & Research Motivation

Autonomous multi-agent spacecraft and aerial formations must survive sudden actuator faults without colliding with neighboring vehicles. Recent work from Caltech ARCL has advanced two complementary capabilities in isolation:
* **Active fault-estimation planning** (Ragan et al., *Science Robotics* 2024) uses online belief-space tree search to probe ambiguous faults safely, but assumes a **fixed low-level controller** that degrades during probing maneuvers.
* **Causality-guided neural layer adaptation** (Taheri et al., *IEEE L-CSS* 2026) adapts only the highest-attribution internal layer of a neural controller online to recover tracking, but waits for **passive state drift** to reveal the fault.

**Hypothesis:** Coupling an outer **10 Hz active belief-space MCTS planner** with an inner **50 Hz causality-guided neural layer adapter** enables faster fault identification than passive adaptation while eliminating the safety violations caused by probing with a frozen controller.

---

## 2. System Formulation

* **3-Agent Planar Formation (100 Hz RK4):** Three 3-DOF (`x, y, yaw`) rigid-body free-flyers track a curved Lissajous trajectory in an equilateral formation (`spacing = 1.08 m`, hard safety clearance `d_min = 0.80 m`) under a steady cross-flow disturbance and noisy pose/velocity observations. Each agent uses a redundant 4-thruster X-configuration that maintains **full rank-3 controllability even under 100% single-thruster loss**.
* **20 Hz Discrete Bayes Fault Filter:** Tracks a 5-bin effectiveness posterior `η ∈ {1.00, 0.75, 0.50, 0.25, 0.00}` conditioned on the actual commanded thrust `u(t)`, ensuring inner-loop adaptation does not mask fault residuals from the estimator.
* **10 Hz Belief-Space MCTS Planner:** Runs depth-4, 80-rollout UCB1 tree search over 9 probing primitives (yaw probes, diagonal thrust-axis probes, and clearance-evasion offsets) maximizing expected entropy reduction minus tracking error and a hard/soft `d_min = 0.80 m` clearance barrier. Dual-control gating automatically suppresses probing once posterior confidence exceeds `0.92` or during transient error spikes.
* **50 Hz Causal Neural Layer Adapter:** Wraps a 3-layer MLP (`13 → 32 → 32 → 4`, trained to imitate an analytic PD+feedforward expert). Online, it computes size-normalized per-layer causal attribution from closed-loop sliding-surface residuals and belief-weighted wrench deficits, updates **only the highest-attribution layer** via a bounded rank-1 gradient step, and projects weight deltas onto an L2 ball around the nominal anchor.

---

## 3. Quantitative Results (50 Randomized Seeds, 30%–100% Loss)

| Ablation | Median Time-to-ID | ID Rate | Formation RMSE (med.) | Worst Min Clearance | Violations (`<0.80 m`) | Recovery Rate | Planner p95 | Controller p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Nominal | 1.45 s | 94% | 0.078 m | 0.82 m | 0 | 96.0% | — | 0.20 ms |
| Passive Adaptive | 0.35 s | 100% | **0.009 m** | **0.91 m** | **0** | **100.0%** | — | 0.71 ms |
| Active Only | 0.28 s | 98% | 0.088 m | 0.75 m | 11 | 56.0% | 102.1 ms | 0.20 ms |
| **Integrated (Ours)** | **0.21 s** | **100%** | 0.034 m | **0.91 m** | **0** | **100.0%** | **95.5 ms** | **0.69 ms** |

**Key Takeaways:**
1. **Coupling prevents probing-induced collisions:** Probing with frozen weights (`Active Only`) causes **11/50 clearance breaches** and **56% recovery**. Coupling with causal layer adaptation (`Integrated`) achieves **0/50 breaches**, **100% recovery**, and **2.6× lower RMSE**.
2. **Real-time fastest fault ID:** `Integrated` reaches **`0.21 s`** median time-to-ID (**6.9× faster than Nominal**, **1.7× faster than Passive Adaptive**) within both `100 ms` (planner) and `20 ms` (controller) budgets.
3. **Dual-control Pareto insight:** `Integrated` trades a small probing excursion (`0.034 m` vs. `0.009 m` RMSE) for **40% faster fault identification**, exposing the exact probing-vs-tracking frontier for future continuous 6-DOF extensions.

---

## 4. Resume Bullet Points (Ready to Copy)

* **Coupled Active Fault-Estimation & Causal Adaptive Control for Multi-Agent Formations (Python, NumPy, SciPy):**
  * Architected a closed-loop multi-rate autonomy stack pairing a **10 Hz belief-space MCTS probing planner** (`95.5 ms` p95) with a **50 Hz causality-guided neural layer adapter** (`0.69 ms` p95) and a **20 Hz discrete Bayes filter** on a 100 Hz RK4 3-agent rigid-body formation simulator.
  * Validated across a **200-episode (50-seed × 4-ablation) benchmark** spanning 30%–100% single-thruster loss, achieving **0.21 s median fault identification** (6.9× faster than nominal, 1.7× faster than passive adaptation), **100% recovery**, and **0/50 safety clearance violations** (eliminating 11/50 breaches observed in active-only probing).
