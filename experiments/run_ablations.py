"""CLI to run the 4-ablation randomized benchmark suite in parallel and export CSV + summary table."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import math
from pathlib import Path
import time
import numpy as np

from experiments.runner import ABLATION_MODES, EpisodeMetrics, run_episode


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for a 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0:
        return 1.0
    denom = math.comb(total, col1)

    def _prob(x: int) -> float:
        return (math.comb(row1, x) * math.comb(row2, col1 - x)) / denom

    p_obs = _prob(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_val = sum(_prob(x) for x in range(lo, hi + 1) if _prob(x) <= p_obs + 1e-12)
    return float(min(1.0, p_val))


def _run_job(args: tuple[str, int]) -> EpisodeMetrics:
    ablation, seed = args
    res = run_episode(ablation=ablation, seed=seed, record_trace=False)
    assert isinstance(res, EpisodeMetrics)
    return res


def summarize_results(rows: list[EpisodeMetrics]) -> list[dict[str, float | int | str]]:
    """Compute per-ablation summary statistics (medians, IQRs, and Fisher p-values)."""
    int_rows = [r for r in rows if r.ablation == "integrated"]
    int_viols = sum(1 for r in int_rows if r.clearance_violation)
    int_safe = len(int_rows) - int_viols

    summary = []
    for abl in ABLATION_MODES:
        sub = [r for r in rows if r.ablation == abl]
        if not sub:
            continue
        t_id = np.array([r.time_to_id_s for r in sub])
        f_rmse = np.array([r.formation_rmse_m for r in sub])
        a0_rmse = np.array([r.agent0_rmse_m for r in sub])
        clr = np.array([r.min_clearance_m for r in sub])
        viols = int(sum(1 for r in sub if r.clearance_violation))
        safe = len(sub) - viols
        rec_pct = 100.0 * float(np.mean([1.0 if r.recovered else 0.0 for r in sub]))
        id_pct = 100.0 * float(np.mean([1.0 if r.identified else 0.0 for r in sub]))
        p_lat = np.array([r.planner_p95_ms for r in sub])
        c_lat = np.array([r.controller_p95_ms for r in sub])
        p_fisher = fisher_exact_two_sided(viols, safe, int_viols, int_safe) if int_rows else 1.0

        summary.append(
            {
                "ablation": abl,
                "n_seeds": len(sub),
                "time_to_id_median_s": float(np.median(t_id)),
                "time_to_id_q25_s": float(np.percentile(t_id, 25)),
                "time_to_id_q75_s": float(np.percentile(t_id, 75)),
                "time_to_id_iqr_s": float(np.percentile(t_id, 75) - np.percentile(t_id, 25)),
                "identified_pct": id_pct,
                "formation_rmse_median_m": float(np.median(f_rmse)),
                "formation_rmse_q25_m": float(np.percentile(f_rmse, 25)),
                "formation_rmse_q75_m": float(np.percentile(f_rmse, 75)),
                "formation_rmse_mean_m": float(np.mean(f_rmse)),
                "agent0_rmse_median_m": float(np.median(a0_rmse)),
                "min_clearance_worst_m": float(np.min(clr)),
                "min_clearance_median_m": float(np.median(clr)),
                "clearance_violations": viols,
                "fisher_p_vs_integrated": p_fisher,
                "recovery_rate_pct": rec_pct,
                "planner_p95_ms": float(np.percentile(p_lat, 95)),
                "controller_p95_ms": float(np.percentile(c_lat, 95)),
            }
        )
    return summary


def print_summary_table(summary: list[dict[str, float | int | str]]) -> None:
    header = (
        f"{'Ablation':<18} | {'ID Time (s)':>11} | {'ID%':>5} | "
        f"{'Form RMSE':>9} | {'A0 RMSE':>8} | {'Min Clr':>7} | {'Viols':>5} | "
        f"{'Recov%':>6} | {'Plan p95':>8} | {'Ctrl p95':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for s in summary:
        print(
            f"{s['ablation']:<18} | "
            f"{s['time_to_id_median_s']:>11.2f} | "
            f"{s['identified_pct']:>4.0f}% | "
            f"{s['formation_rmse_median_m']:>8.3f}m | "
            f"{s['agent0_rmse_median_m']:>7.3f}m | "
            f"{s['min_clearance_worst_m']:>6.2f}m | "
            f"{s['clearance_violations']:>5d} | "
            f"{s['recovery_rate_pct']:>5.1f}% | "
            f"{s['planner_p95_ms']:>6.1f}ms | "
            f"{s['controller_p95_ms']:>6.2f}ms"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-ablation fault recovery benchmark suite.")
    parser.add_argument("--n-seeds", type=int, default=50, help="Number of randomized seeds per ablation")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--out-dir", type=str, default=str(RESULTS_DIR), help="Output directory for CSVs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(abl, seed) for seed in range(args.n_seeds) for abl in ABLATION_MODES]
    t0 = time.perf_counter()
    rows: list[EpisodeMetrics] = []

    if args.workers <= 1:
        for job in jobs:
            rows.append(_run_job(job))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run_job, job) for job in jobs]
            for fut in as_completed(futures):
                rows.append(fut.result())

    rows.sort(key=lambda r: (ABLATION_MODES.index(r.ablation), r.seed))
    elapsed = time.perf_counter() - t0
    print(f"Completed {len(rows)} episodes ({args.n_seeds} seeds x {len(ABLATION_MODES)} ablations) in {elapsed:.1f}s")

    # Write per-trial CSV
    trials_csv = out_dir / f"ablation_trials_{args.n_seeds}seeds.csv"
    with trials_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    # Write summary CSV
    summary = summarize_results(rows)
    summary_csv = out_dir / f"ablation_summary_{args.n_seeds}seeds.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for s in summary:
            writer.writerow(s)

    print_summary_table(summary)
    print(f"Saved trials  -> {trials_csv}")
    print(f"Saved summary -> {summary_csv}")


if __name__ == "__main__":
    main()
