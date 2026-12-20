"""Block 10: SARSA vs Q-learning, same settings as Block 9 (50,000 episodes, 5 seeds).

SARSA (Rummery & Niranjan, 1994) is the on-policy version of Q-learning: its target uses the next
action actually chosen (epsilon-greedy), not the best one:
    Q-learning: target = r + gamma * max_a' Q(s', a')
    SARSA:      target = r + gamma * Q(s', a'),   a' = the action the agent will really take next
Q-learning results are read from results/bins_long/ (Block 9), so only SARSA is trained here.

Outputs (in results/sarsa/):
  - sarsa_bins<N>_s<seed>.csv   reward per episode for each SARSA run
  - summary_runs.csv            one line per SARSA run
  - comparison.csv              Q-learning vs SARSA, mean and std over seeds
  - curves.png                  learning curves of both algorithms
"""
import contextlib
import io
import os
import time
from multiprocessing import Pool

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agent import QLearningAgent
from discretizer import Discretizer
from train import evaluate, linear_schedule

BINS_LIST = [20, 40]
EPISODES = 50000
SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join("results", "sarsa")
QL_DIR = os.path.join("results", "bins_long")


def train_sarsa(bins, episodes, seed):
    """Same schedules and seeds as train.py (Block 9 settings), with the SARSA update."""
    env = gym.make("MountainCar-v0")
    disc = Discretizer(env.observation_space.low, env.observation_space.high, bins)
    agent = QLearningAgent(bins, env.action_space.n, alpha=0.1, gamma=0.99, seed=seed)
    returns = []
    for ep in range(episodes):
        eps = linear_schedule(ep, episodes, 0.1, 0.01, 0.5)
        agent.alpha = linear_schedule(ep, episodes, 0.1, 0.01, 1.0)
        obs, _ = env.reset(seed=seed * 100_000 + ep)
        s = disc(obs)
        a = agent.act(s, eps)
        total, done = 0.0, False
        while not done:
            obs, r, terminated, truncated, _ = env.step(a)
            s_next = disc(obs)
            a_next = agent.act(s_next, eps)                      # the action really taken next
            target = r if terminated else r + agent.gamma * agent.Q[s_next][a_next]
            agent.Q[s][a] += agent.alpha * (target - agent.Q[s][a])
            s, a, total, done = s_next, a_next, total + r, terminated or truncated
        returns.append(total)
    return env, disc, agent, returns


def run_one(job):
    bins, seed = job
    t0 = time.time()
    env, disc, agent, returns = train_sarsa(bins, EPISODES, seed)
    with contextlib.redirect_stdout(io.StringIO()):
        g_mean, g_std = evaluate(env, disc, agent, seed=seed)
    pd.DataFrame({"episode": range(EPISODES), "reward": returns}).to_csv(
        os.path.join(OUT, f"sarsa_bins{bins}_s{seed}.csv"), index=False)
    first_goal = next((i for i, r in enumerate(returns) if r > -200), None)
    minutes = (time.time() - t0) / 60
    print(f"done: SARSA bins={bins:2d} seed={seed} greedy={g_mean:7.1f} ({minutes:.1f} min)", flush=True)
    return dict(algo="SARSA", bins=bins, seed=seed, first_goal=first_goal,
                train_last100=float(np.mean(returns[-100:])),
                greedy_mean=float(g_mean), greedy_std=float(g_std), minutes=minutes)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(b, s) for b in BINS_LIST for s in SEEDS]
    print(f"SARSA: {len(jobs)} runs ({len(BINS_LIST)} bin sizes x {len(SEEDS)} seeds), "
          f"{EPISODES} episodes each...")
    with Pool(min(len(jobs), max(1, os.cpu_count() - 1))) as pool:
        sarsa = pd.DataFrame(pool.map(run_one, jobs))
    sarsa.to_csv(os.path.join(OUT, "summary_runs.csv"), index=False)

    ql = pd.read_csv(os.path.join(QL_DIR, "summary_runs.csv"))
    ql = ql[ql["bins"].isin(BINS_LIST)].assign(algo="Q-learning")
    both = pd.concat([ql, sarsa], ignore_index=True)
    comparison = both.groupby(["bins", "algo"]).agg(
        first_goal_mean=("first_goal", "mean"),
        train_last100_mean=("train_last100", "mean"),
        greedy_mean=("greedy_mean", "mean"), greedy_std=("greedy_mean", "std"),
        best_seed=("greedy_mean", "max"),
        solved_seeds=("greedy_mean", lambda g: int((g >= -110).sum())),
    ).round(1)
    comparison.to_csv(os.path.join(OUT, "comparison.csv"))
    print("\n=== Q-learning vs SARSA (mean and std over seeds) ===")
    print(comparison.to_string())

    plt.figure(figsize=(10, 5))
    styles = {"Q-learning": "-", "SARSA": "--"}
    colors = {20: "tab:green", 40: "tab:red"}
    for b in BINS_LIST:
        for algo, prefix, folder in [("Q-learning", "bins", QL_DIR), ("SARSA", "sarsa_bins", OUT)]:
            curves = np.array([pd.read_csv(os.path.join(folder, f"{prefix}{b}_s{s}.csv"))["reward"]
                               .rolling(500).mean().to_numpy() for s in SEEDS])
            plt.plot(np.nanmean(curves, axis=0), styles[algo], color=colors[b], label=f"{algo}, {b} bins")
    plt.axhline(-110, color="red", linestyle=":", label="Solved threshold (-110)")
    plt.xlabel("Episode"); plt.ylabel("Reward (moving avg 500, mean of 5 seeds)")
    plt.title("Q-learning (solid) vs SARSA (dashed)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "curves.png"), dpi=150)
    print(f"\nSaved {os.path.join(OUT, 'curves.png')}")