"""Block 9: effect of the number of bins with long training (50,000 episodes, 5 seeds).

Settings: our best from Experiment 2 — gamma 0.99, epsilon linear 0.1 -> 0.01 over the first half,
alpha linear 0.1 -> 0.01 over the whole training. Only the number of bins changes.

Outputs (in results/bins_long/):
  - bins<N>_s<seed>.csv   reward per episode for each run
  - summary_runs.csv      one line per run
  - summary.csv           mean and std over seeds
  - curves.png            learning curves, mean +/- std over seeds
"""
import contextlib
import io
import os
import time
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from train import evaluate, train

BINS_LIST = [6, 12, 20, 40]
EPISODES = 50000
SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join("results", "bins_long")


def run_one(job):
    bins, seed = job
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        env, disc, agent, returns = train(bins, EPISODES, alpha=0.1, gamma=0.99, seed=seed,
                                          eps_start=0.1, eps_end=0.01, decay_frac=0.5,
                                          alpha_end=0.01)
        g_mean, g_std = evaluate(env, disc, agent, seed=seed)
    pd.DataFrame({"episode": range(EPISODES), "reward": returns}).to_csv(
        os.path.join(OUT, f"bins{bins}_s{seed}.csv"), index=False)
    first_goal = next((i for i, r in enumerate(returns) if r > -200), None)
    minutes = (time.time() - t0) / 60
    print(f"done: bins={bins:2d} seed={seed} greedy={g_mean:7.1f} ({minutes:.1f} min)", flush=True)
    return dict(bins=bins, seed=seed, first_goal=first_goal,
                train_last100=float(np.mean(returns[-100:])),
                greedy_mean=float(g_mean), greedy_std=float(g_std), minutes=minutes,
                returns=returns)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, s) for b in BINS_LIST for s in SEEDS]
    print(f"Bins study: {len(jobs)} runs ({len(BINS_LIST)} bin sizes x {len(SEEDS)} seeds), "
          f"{EPISODES} episodes each...")
    with Pool(max(1, os.cpu_count() - 1)) as pool:      # leaves one core free
        results = pool.map(run_one, jobs)

    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "returns"} for r in results])
    runs.to_csv(os.path.join(OUT, "summary_runs.csv"), index=False)
    summary = runs.groupby("bins").agg(
        first_goal_mean=("first_goal", "mean"), first_goal_std=("first_goal", "std"),
        train_last100_mean=("train_last100", "mean"),
        greedy_mean=("greedy_mean", "mean"), greedy_std=("greedy_mean", "std"),
        best_seed=("greedy_mean", "max"),
    ).round(1)
    summary.to_csv(os.path.join(OUT, "summary.csv"))
    print("\n=== Bins study (mean and std over seeds) ===")
    print(summary.to_string())

    plt.figure(figsize=(10, 5))
    for b in BINS_LIST:
        curves = np.array([pd.Series(r["returns"]).rolling(500).mean().to_numpy()
                           for r in results if r["bins"] == b])
        m, s = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
        x = np.arange(len(m))
        plt.plot(x, m, label=f"{b} bins")
        plt.fill_between(x, m - s, m + s, alpha=0.15)
    plt.axhline(-110, color="red", linestyle="--", label="Solved threshold (-110)")
    plt.xlabel("Episode"); plt.ylabel("Reward (moving avg 500)")
    plt.title(f"Number of bins, {EPISODES:,} episodes — mean ± std over {len(SEEDS)} seeds")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "curves.png"), dpi=150)
    print(f"\nSaved {os.path.join(OUT, 'curves.png')}")