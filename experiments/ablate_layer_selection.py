"""Ablation comparing layer-selection strategies under the Integrated (MCTS + Adaptation) loop.

Compares all 5 honestly named layer-selection strategies across randomized hidden-thruster seeds:
  1. interventional_causal  (per-thruster winner from offline perturbation attribution)
  2. global_causal          (single global winner ignoring thruster ID — isolates conditioning)
  3. gradient_norm          (online first-order gradient-magnitude heuristic)
  4. last_layer             (Layer 3 output-only adaptation, Neural-Fly style)
  5. all_layers             (naive full-network online update)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from pathlib import Path
import time
import numpy as np

from control.causal_adapter import LAYER_SELECTION_MODES, CausalAdapterConfig
from control.causal_attribution import DEFAULT_ATTRIBUTION_PATH
from control.train_nominal_mlp import DEFAULT_WEIGHTS_PATH
from env.dynamics import AgentParams
from env.formation import FormationConfig
from experiments.run_orbital_stress import (
    ORBITAL_ATTRIB,
    ORBITAL_FORMATION,
    ORBITAL_MCTS,
    ORBITAL_PARAMS,
    ORBITAL_WEIGHTS,
    ensure_orbital_models,
)
from experiments.runner import EpisodeMetrics, run_episode
from planner.active_mcts import MCTSConfig


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _run_layer_job(args: tuple[str, int, str]) -> tuple[str, EpisodeMetrics]:
    mode, seed, regime = args
    cfg = CausalAdapterConfig(selection_mode=mode)
    if regime == "orbital":
        res = run_episode(
            ablation="integrated",
            seed=seed,
            params=ORBITAL_PARAMS,
            formation=ORBITAL_FORMATION,
            mcts_cfg=ORBITAL_MCTS,
            adapter_cfg=cfg,
            weights_path=ORBITAL_WEIGHTS,
            attribution_path=ORBITAL_ATTRIB,
            init_pos_jitter=0.015,
            record_trace=False,
        )
    else:
        res = run_episode(
            ablation="integrated",
            seed=seed,
            params=AgentParams(),
            formation=FormationConfig(),
            mcts_cfg=MCTSConfig(),
            adapter_cfg=cfg,
            weights_path=DEFAULT_WEIGHTS_PATH,
            attribution_path=DEFAULT_ATTRIBUTION_PATH,
            record_trace=False,
        )
    assert isinstance(res, EpisodeMetrics)
    return mode, res


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare neural layer-selection strategies.")
    parser.add_argument("--n-seeds", type=int, default=50, help="Seeds per layer-selection strategy")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes")
    parser.add_argument("--regime", choices=("agile", "orbital"), default="agile")
    args = parser.parse_args()

    if args.regime == "orbital":
        ensure_orbital_models()

    jobs = [(mode, seed, args.regime) for seed in range(args.n_seeds) for mode in LAYER_SELECTION_MODES]
    t0 = time.perf_counter()
    results: dict[str, list[EpisodeMetrics]] = {m: [] for m in LAYER_SELECTION_MODES}

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_run_layer_job, job) for job in jobs]
        for fut in as_completed(futures):
            mode, m = fut.result()
            results[mode].append(m)

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted [{args.regime}] layer-selection ablation ({args.n_seeds} seeds x {len(LAYER_SELECTION_MODES)} strategies) in {elapsed:.1f}s")

    header = f"{'Layer Strategy':<22} | {'ID Time':>8} | {'Form RMSE':>9} | {'A1 RMSE':>8} | {'Min Clr':>7} | {'Viols':>5} | {'Recov%':>6} | {'Ctrl p95':>8}"
    print("\n" + header)
    print("-" * len(header))

    summary_rows = []
    for mode in LAYER_SELECTION_MODES:
        sub = results[mode]
        t_id = float(np.median([r.time_to_id_s for r in sub]))
        f_rmse = float(np.median([r.formation_rmse_m for r in sub]))
        a0_rmse = float(np.median([r.agent0_rmse_m for r in sub]))
        min_clr = float(np.min([r.min_clearance_m for r in sub]))
        viols = int(sum(1 for r in sub if r.clearance_violation))
        recov = 100.0 * float(np.mean([1.0 if r.recovered else 0.0 for r in sub]))
        c_p95 = float(np.percentile([r.controller_p95_ms for r in sub], 95))
        print(
            f"{mode:<22} | {t_id:>7.2f}s | {f_rmse:>8.3f}m | {a0_rmse:>7.3f}m | "
            f"{min_clr:>6.2f}m | {viols:>5d} | {recov:>5.1f}% | {c_p95:>6.2f}ms"
        )
        summary_rows.append(
            {
                "regime": args.regime,
                "selection_mode": mode,
                "n_seeds": len(sub),
                "time_to_id_median_s": t_id,
                "formation_rmse_median_m": f_rmse,
                "agent0_rmse_median_m": a0_rmse,
                "min_clearance_worst_m": min_clr,
                "clearance_violations": viols,
                "recovery_rate_pct": recov,
                "controller_p95_ms": c_p95,
            }
        )

    suffix = f"_{args.regime}" if args.regime != "agile" else ""
    out_csv = RESULTS_DIR / f"layer_selection_ablation{suffix}_{args.n_seeds}seeds.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved layer-selection summary -> {out_csv}\n")


if __name__ == "__main__":
    main()
