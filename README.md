# Mountain Car – Tabular Q-Learning

Reproduction and critical analysis of:

> Chavali, S. T., Kandavalli, C. T., Sugash, T. M., & Amudha, J. (2022). *Modelling a Reinforcement
> Learning Agent for Mountain Car Problem Using Q-Learning with Tabular Discretization.*
> IEEE MysuruCon 2022. https://doi.org/10.1109/MysuruCon55714.2022.9972352

We implement tabular Q-learning (and SARSA) with state discretization for Gymnasium's
`MountainCar-v0`, reproduce the article's experiments over several random seeds, and evaluate every
agent with a greedy test (ε = 0, 100 episodes).

## Main results

| Experiment | Result (greedy test, mean ± std over seeds) |
|---|---|
| Best agent: 40 bins, 50,000 episodes | **−114.7 ± 8.6**, 2 of 5 seeds solve the task (≥ −110) |
| Article's settings (Table II), 12 bins, 20,000 episodes, 5 seeds | −154 ± 22 instead of the article's −108; best of 25 runs: −121 |
| Bins study (50,000 episodes) | 6 bins −159 · 12 bins −157 · 20 bins −141 · 40 bins −115 |
| Q-learning vs SARSA (40 bins) | −115 ± 9 vs −123 ± 5: Q-learning higher, SARSA more stable |
| Exploration | ε starting at 0.1 instead of 1.0 finds the goal 3–9× sooner |

All tables and figures are produced by `notebooks/02_results_analysis.ipynb` from the CSV files in `results/`.

## Team

- P1: Med Ben Lakhal – Project lead, integration, README
- P2: Yasser Chebi – Environment & discretization
- P3: Med Aziz Arfaoui – Q-learning agent
- P4: Eya Frikha – Experiments & hyperparameters
- P5: Youssef Jaouani – Results & plots
- P6: Med Housayn Bouaziz – Literature, report & slides

## Installation

Requires Python 3.10 or newer (developed with Python 3.14).

**Windows (PowerShell)**
```powershell
git clone https://github.com/medEBl/mountaincar-qlearning.git
cd mountaincar-qlearning
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If PowerShell blocks the activation script, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**
```bash
git clone https://github.com/medEBl/mountaincar-qlearning.git
cd mountaincar-qlearning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Quick check (prints the environment and two baseline agents, no training):
```bash
python src/explore_env.py
```

## Reproducing the experiments

Run every command from the project root, with the virtual environment active. The multi-run scripts use
all CPU cores in parallel; times below were measured on a laptop with an Intel Core i5-12500H.

| # | What | Command | Runs | Time | Output |
|---|---|---|---|---|---|
| 1 | One agent, any settings | `python src/train.py --episodes 20000 --eps-start 0.1` | 1 | ~5 min | `results/returns_*.csv`, `results/curve_*.png` |
| 2 | Bins 12/20/40 and decaying α | `python src/run_experiments.py` | 4 × 3 seeds | ~10 min | `results/multiseed/` |
| 3 | Article's Table II | `python src/reproduce_paper.py` | 5 × 5 seeds | ~20 min | `results/paper_repro/` |
| 4 | Bins 6/12/20/40, 50,000 episodes | `python src/run_bins_long.py` | 4 × 5 seeds | ~45 min | `results/bins_long/` |
| 5 | SARSA vs Q-learning | `python src/run_sarsa.py` (needs experiment 4) | 2 × 5 seeds | ~10 min | `results/sarsa/` |

Options of `train.py`:

| Option | Default | Meaning |
|---|---|---|
| `--bins` | 20 | Bins per state dimension (N) |
| `--episodes` | 5000 | Training episodes |
| `--alpha` / `--alpha-end` | 0.1 / none | Learning rate; with `--alpha-end` it decreases linearly to that value |
| `--gamma` | 0.99 | Discount factor |
| `--eps-start` / `--eps-end` | 1.0 / 0.01 | Exploration rate at the start / end |
| `--decay-frac` | 0.5 | Fraction of training over which ε reaches `--eps-end` |
| `--seed` | 0 | Random seed (agent and start states) |

Then regenerate every table and figure (no retraining):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_environment_exploration.ipynb notebooks/02_results_analysis.ipynb
```

**Note on the article's "decay" parameter.** The article does not define it. `reproduce_paper.py` assumes the
common logarithmic schedule `rate(t) = max(rate_min, min(1, 1 − log10((t+1)/decay)))`, where the article's α
and ε are minimum values. This is an assumption.

## Project structure

```
mountaincar-qlearning/
├── src/
│   ├── discretizer.py        continuous state → bin indices (uniform grid)
│   ├── agent.py              Q-table, ε-greedy with random tie-breaking, Q-learning update
│   ├── train.py              training loop, linear schedules, greedy test, CSV + PNG output
│   ├── explore_env.py        environment limits, start states, random and heuristic baselines
│   ├── run_experiments.py    experiment 2 (configs × seeds in parallel)
│   ├── reproduce_paper.py    experiment 3 (article's Table II)
│   ├── run_bins_long.py      experiment 4 (bins, 50,000 episodes)
│   └── run_sarsa.py          experiment 5 (SARSA vs Q-learning)
├── notebooks/
│   ├── 01_environment_exploration.ipynb   environment study and figures
│   └── 02_results_analysis.ipynb          all result tables, figures, convergence analysis
├── results/                  one CSV of rewards per run + summaries (written by the scripts)
├── report/                   final report (PDF) and report/figures/ (written by the notebooks)
├── slides/                   validation (.pptx) and final presentation (.pdf)
├── requirements.txt          exact library versions
└── README.md
```

## Method in brief

- **Discretization:** position and velocity are each split into N equal bins; the Q-table is N × N × 3.
- **Update:** Q(s,a) ← Q(s,a) + α [r + γ · max<sub>a'</sub> Q(s',a') − Q(s,a)]; SARSA uses Q(s',a') with a' the next action actually taken.
- **Exploration:** ε-greedy, ε decreasing linearly; Q starts at 0 while rewards are −1 (optimistic initialisation).
- **Evaluation:** greedy test with ε = 0 over 100 episodes on start states never used in training; every
  configuration repeated over several seeds (mean ± std).

## Resources

- Environment: [Gymnasium – Mountain Car](https://gymnasium.farama.org/environments/classic_control/mountain_car/)
- Reference article: [IEEE Xplore, DOI 10.1109/MysuruCon55714.2022.9972352](https://doi.org/10.1109/MysuruCon55714.2022.9972352)
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
- Rummery, G. A., & Niranjan, M. (1994). *On-line Q-learning using connectionist systems*. Cambridge University.
- No dataset is used: all data is generated by interacting with the simulator.
