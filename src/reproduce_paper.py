"""Block 8: reproduce the article's Table II (Chavali et al., 2022) over several seeds.

The article does not define its "decay" parameter. We use the most common interpretation found in
tabular Q-learning code for Gym classic-control tasks: alpha and epsilon start at 1 and decrease
logarithmically towards a minimum, with "decay" as the divisor:

    rate(t) = max(min_rate, min(1, 1 - log10((t + 1) / decay)))

So the article's alpha and epsilon values are read as MINIMUM values. A smaller decay makes the rates
drop sooner (decay 10 -> minimum reached around episode 100; decay 100 -> around episode 1,000).

Outputs (in results/paper_repro/):
  - <config>_s<seed>.csv   reward per episode for each run
  - summary_runs.csv       one line per run
  - summary.csv            mean and std over seeds, next to the article's score
  - curves.png             learning curves, mean +/- std over seeds
"""
import contextlib
import io
import math
import os
import time
from multiprocessing import Pool

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent import QLearningAgent
from discretizer import Discretizer
from train import evaluate

BINS = 12                 # the article's N
EPISODES = 20000
SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join("results", "paper_repro")

# The 5 rows of the article's Table II: (alpha_min, decay, epsilon_min, gamma, article score)
CONFIGS = {
    "P1_gamma0.55":  dict(alpha_min=0.008, decay=100, eps_min=0.01, gamma=0.55, paper=-200.0),
    "P2_eps0.1":     dict(alpha_min=0.008, decay=100, eps_min=0.10, gamma=0.99, paper=-166.0),
    "P3_alpha0.05":  dict(alpha_min=0.05,  decay=100, eps_min=0.01, gamma=0.99, paper=-164.0),
    "P4_baseline":   dict(alpha_min=0.008, decay=100, eps_min=0.01, gamma=0.99, paper=-108.0),
    "P5_decay10":    dict(alpha_min=0.008, decay=10,  eps_min=0.01, gamma=0.99, paper=-109.0),
}


def log_schedule(t, min_rate, decay):
    """Starts at 1, decreases logarithmically, never below min_rate."""
    return max(min_rate, min(1.0, 1.0 - math.log10((t + 1) / decay)))


def run_one(job):
    """Train with the article's settings for one (config, seed), then run a greedy test."""
    name, seed = job
    cfg = CONFIGS[name]
    t0 = time.time()
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, BINS)
    agent = QLearningAgent(BINS, env.action_space.n, alpha=1.0, gamma=cfg["gamma"], seed=seed)

    returns = []
    for ep in range(EPISODES):
        eps = log_schedule(ep, cfg["eps_min"], cfg["decay"])
        agent.alpha = log_schedule(ep, cfg["alpha_min"], cfg["decay"])
        obs, _ = env.reset(seed=seed * 100_000 + ep)
        s, total, done = disc(obs), 0.0, False
        while not done:
            a = agent.act(s, eps)
            obs, r, terminated, truncated, _ = env.step(a)
            s_next = disc(obs)
            agent.update(s, a, r, s_next, terminated)
            s, total, done = s_next, total + r, terminated or truncated
        returns.append(total)

    with contextlib.redirect_stdout(io.StringIO()):
        g_mean, g_std = evaluate(env, disc, agent, seed=seed)
    pd.DataFrame({"episode": range(EPISODES), "reward": returns}).to_csv(
        os.path.join(OUT, f"{name}_s{seed}.csv"), index=False)
    first_goal = next((i for i, r in enumerate(returns) if r > -200), None)
    minutes = (time.time() - t0) / 60
    print(f"done: {name:14s} seed={seed} greedy={g_mean:7.1f} ({minutes:.1f} min)", flush=True)
    return dict(config=name, seed=seed, paper_score=cfg["paper"], first_goal=first_goal,
                train_last100=float(np.mean(returns[-100:])), greedy_mean=float(g_mean),
                greedy_std=float(g_std), minutes=minutes, returns=returns)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(name, s) for name in CONFIGS for s in SEEDS]
    print(f"Reproducing Table II: {len(jobs)} runs ({len(CONFIGS)} configs x {len(SEEDS)} seeds), "
          f"{EPISODES} episodes each, {BINS} bins...")
    with Pool(min(len(jobs), os.cpu_count())) as pool:
        results = pool.map(run_one, jobs)

    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "returns"} for r in results])
    runs.to_csv(os.path.join(OUT, "summary_runs.csv"), index=False)
    summary = runs.groupby("config").agg(
        paper_score=("paper_score", "first"),
        first_goal_mean=("first_goal", "mean"),
        train_last100_mean=("train_last100", "mean"),
        greedy_mean=("greedy_mean", "mean"),
        greedy_std=("greedy_mean", "std"),
    ).round(1)
    summary.to_csv(os.path.join(OUT, "summary.csv"))
    print("\n=== Article vs ours (mean and std over seeds) ===")
    print(summary.to_string())

    plt.figure(figsize=(10, 5))
    for name in CONFIGS:
        curves = np.array([pd.Series(r["returns"]).rolling(500).mean().to_numpy()
                           for r in results if r["config"] == name])
        m, s = np.nanmean(curves, axis=0), np.nanstd(curves, axis=0)
        x = np.arange(len(m))
        plt.plot(x, m, label=f"{name} (article: {CONFIGS[name]['paper']:.0f})")
        plt.fill_between(x, m - s, m + s, alpha=0.15)
    plt.axhline(-110, color="red", linestyle="--", label="Solved threshold (-110)")
    plt.xlabel("Episode"); plt.ylabel("Reward (moving avg 500)")
    plt.title(f"Reproduction of the article's Table II — mean ± std over {len(SEEDS)} seeds")
    plt.legend(fontsize=9); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "curves.png"), dpi=150)
    print(f"\nSaved {os.path.join(OUT, 'curves.png')}")