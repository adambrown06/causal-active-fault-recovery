"""Zero-Wind Tight-Formation Station-Keeping Stress Test (0 N wind, low excitation, tight 0.92 m spacing).

Tests the low-excitation, tight-clearance regime where planned probing earns its compute:
  1. Zero external wind (disturbance = 0) + gentle cruise -> passive drift is slow to ID.
  2. Tight formation spacing (0.92 m vs. d_min = 0.80 m) -> random probing risks clearance breaches,
     while clearance-aware Belief MCTS chooses safe yaw/outward probes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np

from control.causal_adapter import CausalAdapterConfig
from control.causal_attribution import compute_interventional_attribution, load_causal_attribution
from control.mlp_controller import MLPController
from control.train_nominal_mlp import train_nominal_mlp
from env.dynamics import AgentParams
from env.formation import FormationConfig
from experiments.run_ablations import print_summary_table, summarize_results
from experiments.runner import ABLATION_MODES, EpisodeMetrics, run_episode
from planner.active_mcts import MCTSConfig


WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "control" / "weights"
ORBITAL_WEIGHTS = WEIGHTS_DIR / "orbital_mlp.npz"
ORBITAL_ATTRIB = WEIGHTS_DIR / "orbital_causal_attribution.json"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

ORBITAL_PARAMS = AgentParams(disturbance_x=0.0, disturbance_y=0.0)
ORBITAL_FORMATION = FormationConfig(
    spacing=0.92,   # Tight 0.12 m margin above d_min = 0.80 m
    d_min=0.80,
    amp_x=0.65,     # Gentle orbital station-keeping
    amp_y=0.45,
    freq_x=0.20,
    freq_y=0.40,
)
ORBITAL_MCTS = MCTSConfig(
    depth=3,
    n_rollouts=48,
    w_info_gain=12.0,
    w_clearance=65.0,
    d_min=0.80,
    d_margin=0.90,
    wake_entropy=0.35,
    wake_pos_err=0.035,
    confident_prob=0.92,
)


def ensure_orbital_models() -> None:
    """Train zero-wind nominal MLP and calibrate its offline causal attribution if missing."""
    if not ORBITAL_WEIGHTS.exists():
        print("Training zero-wind nominal MLP via train_nominal_mlp...")
        _, val_rmse = train_nominal_mlp(
            save_path=ORBITAL_WEIGHTS,
            seed=101,
            params=ORBITAL_PARAMS,
            verbose=True,
        )
        print(f"Saved zero-wind MLP -> {ORBITAL_WEIGHTS} (val RMSE={val_rmse:.4f} N)")

    if not ORBITAL_ATTRIB.exists():
        print("Calibrating exact Eq. (4) ACE causal attribution for zero-wind MLP (N=120 paired seeds)...")
        compute_interventional_attribution(
            weights_path=ORBITAL_WEIGHTS,
            save_path=ORBITAL_ATTRIB,
            n_perturbations=120,
            rho=0.03,
            params=ORBITAL_PARAMS,
            formation=ORBITAL_FORMATION,
            seed=101,
            verbose=True,
        )


def _run_orbital_job(args: tuple[str, int]) -> EpisodeMetrics:
    ablation, seed = args
    # Explicitly pass ORBITAL_ATTRIB so the orbital run uses orbital layer winners ([0, 0, 0, 2])
    # and init_pos_jitter=0.015 so every seed starts legally clear of d_min = 0.80 m.
    res = run_episode(
        ablation=ablation,
        seed=seed,
        params=ORBITAL_PARAMS,
        formation=ORBITAL_FORMATION,
        mcts_cfg=ORBITAL_MCTS,
        adapter_cfg=CausalAdapterConfig(selection_mode="interventional_causal"),
        weights_path=ORBITAL_WEIGHTS,
        attribution_path=ORBITAL_ATTRIB,
        init_pos_jitter=0.015,
        record_trace=False,
    )
    assert isinstance(res, EpisodeMetrics)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 50-seed Orbital Station-Keeping Stress Test.")
    parser.add_argument("--n-seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    ensure_orbital_models()

    jobs = [(abl, seed) for seed in range(args.n_seeds) for abl in ABLATION_MODES]
    t0 = time.perf_counter()
    rows: list[EpisodeMetrics] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_run_orbital_job, job) for job in jobs]
        for fut in as_completed(futures):
            rows.append(fut.result())

    rows.sort(key=lambda r: (ABLATION_MODES.index(r.ablation), r.seed))
    elapsed = time.perf_counter() - t0
    print(f"\nCompleted Orbital Station-Keeping Stress Test ({len(rows)} episodes) in {elapsed:.1f}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    trials_csv = RESULTS_DIR / f"orbital_trials_{args.n_seeds}seeds.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    summary = summarize_results(rows)
    summary_csv = RESULTS_DIR / f"orbital_summary_{args.n_seeds}seeds.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print_summary_table(summary)
    print(f"Saved orbital trials  -> {trials_csv}")
    print(f"Saved orbital summary -> {summary_csv}")


if __name__ == "__main__":
    main()
