# Optimal Ludo: MDPs and Zero-Sum Stochastic Games

Take-home project for **Optimization Under Uncertainty (OUU)**.

We model Ludo, a dice-based race game related to *petits chevaux*, compute optimal
strategies by dynamic programming and study how far the methods scale:

- **Part 1:** one player, a Markov decision process that minimizes the expected number of die rolls.
- **Part 2:** two players, a zero-sum stochastic game.
- **Part 3 (bonus):** four-player self-play with reinforcement learning.

The rules, models, algorithms, results and conclusions are in the **report** (`report/`).

## Authors

- FUSTER PALÀ, Llum
- LACROIX, Gustavo
- RANAURO, Lavinia

## Repository structure

```
ludo_game.py                  movement rules shared by every part (abstract class)
ludo_1p.py                    Part 1: one-player game and backward sweep
tests/                        tests (run with pytest)
experiments/experiment_1p.py  Part 1: scaling experiment
ludo_2p.py                    Part 2: two-player game and the four solvers
experiments/experiment_2p.py  Part 2: all the experiments
experiments/figures_2p.py     Part 2: figures of the report, drawn from results/
results/                      experiment outputs (.csv, .png, _info.txt)
report/                       LaTeX report
```

## Dependencies

Python 3 (results produced with Python 3.15.3) and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Commands

Run every command from the repository root.

```
python -m pytest tests                     # tests
python -m experiments.experiment_1p        # Part 1 experiment (default parameters)
```

Optional arguments of `experiments.experiment_1p`:

| Argument | Default | Meaning |
|---|---|---|
| `--lane` | `6` | l, private lane + end, so the end is at L = N + l |
| `--track` | `12 20 28 36 44 52` | track sizes N (52 is the full-size board) |
| `--horses` | `1 2 3 4` | numbers of horses H |
| `--output` | `results_1p` | name of the output files in `results/` |
| `--device` | Dell Latitude 3410 | computer used, written to `results/<output>_info.txt` |

### Part 2

```
python -m experiments.experiment_2p scaling
python -m experiments.experiment_2p convergence stopping discount strategy baselines
python -m experiments.figures_2p           # figures of the report, a few seconds
```

`experiments.experiment_2p` takes the names of one or more experiments:

| Experiment | What it computes | Time | Memory |
|---|---|---|---|
| `scaling` | certified value, time and memory for growing N and H | 35 min | 6.5 GB |
| `convergence` | how large the horizon T must be | 7 min | < 1 GB |
| `stopping` | error left when we stop because the values change little | 1 min | < 1 GB |
| `discount` | effect of the discount γ on the value and the policy | 8 min | < 1 GB |
| `strategy` | what the optimal player does | 1 min | < 1 GB |
| `baselines` | optimal player against simpler ones | 9 min | < 1 GB |

Times are for an Apple M4. To check quickly that everything works, on small boards and without
touching our results (about 10 seconds):

```
python -m experiments.experiment_2p scaling convergence stopping discount strategy baselines --boards 12,1 12,2 --track 6 --games 5000 --output trial_2p
```

`scaling` saves after every board and skips the boards that are already in
`results/<output>_scaling.csv`. An interrupted run can be continued with the same command, but
to solve again the boards of our results, use another `--output` (or delete that file first).

Optional arguments of `experiments.experiment_2p`:

| Argument | Default | Meaning |
|---|---|---|
| `--lane` | `6` | l, private lane + end, so the end is at L = N + l (at least 6) |
| `--boards` | the 17 boards of our results | boards `N,H` of `scaling`, for example `--boards 12,2 28,3` |
| `--eps` | `1e-6` | certified error in `scaling` |
| `--track` | `52` | track size N in the other experiments |
| `--horses` | `2` | number of horses H in the other experiments |
| `--gammas` | `0.9 0.95 0.99 0.995 0.999 0.9999` | discounts of `discount` |
| `--horizons` | `10 20 40 80 160` | horizons T whose policy is evaluated in `convergence` |
| `--games` | `100000` | number of simulated games |
| `--seed` | `2027` | random seed of the simulations |
| `--output` | `results_2p` | prefix of the output files in `results/` |
| `--device` | detected | computer used, written to `results/<output>_<experiment>_info.txt` |

### Report

```
cd report
latexmk -pdf main.tex                      # needs LaTeX with biber
```

## Reproducing the experiments

| Experiment | Command | Parameters | Random seed |
|---|---|---|---|
| Part 1: one player | `python -m experiments.experiment_1p` | l = 6, N ∈ {12, 20, 28, 36, 44, 52}, H ∈ {1, 2, 3, 4} | none (deterministic) |
| Part 1: five horses | `python -m experiments.experiment_1p --track 52 --horses 5 --output results_1p_H5` | l = 6, N = 52, H = 5 | none (deterministic) |
| Part 2: larger boards | `python -m experiments.experiment_2p scaling` | l = 6, ε = 1e-6, N ∈ {12, 20, 28, 36, 44, 52} for H ∈ {1, 2}, N ∈ {12, 20, 28, 36} for H = 3, N = 12 for H = 4 | none (deterministic) |
| Part 2: horizon T | `python -m experiments.experiment_2p convergence stopping` | l = 6, N = 52, H = 2, 100 000 games | 2027 |
| Part 2: discount | `python -m experiments.experiment_2p discount` | l = 6, N = 52, H = 2, γ ∈ {0.9, 0.95, 0.99, 0.995, 0.999, 0.9999}, 10 000 games | 2027 |
| Part 2: strategy | `python -m experiments.experiment_2p strategy` | l = 6, N = 52, H = 2, 100 000 games | 2027 |
| Part 2: simpler players | `python -m experiments.experiment_2p baselines` | l = 6, N = 52, H = 2, 100 000 games for each of the 16 pairs | 2027 to 2042 |
| Part 3: self-play (bonus) | TODO | TODO | TODO |

The values do not depend on the computer, but the times do: each run writes its date,
command and device to `results/<output>_info.txt`. For now, the results in `results/` were
obtained on a Dell Latitude 3410 (Intel Core i3-10110U, 8 GB RAM, Windows 11).

The results of Part 2 (`results/results_2p_*`) were obtained on a MacBook Air (Apple M4, 16 GB RAM,
macOS 15.7) with Python 3.14.3 and NumPy 2.4.4. `stopping` was run on the same computer, in a Linux
virtual machine.

### Where each result of the report comes from (Part 2)

| In the report | Experiment | File in `results/` |
|---|---|---|
| Checks of the solvers | `python -m pytest tests` | none |
| Tests that stop when the value stabilizes: doubling T | `convergence` | `results_2p_convergence.csv` |
| Tests that stop when the value stabilizes: successive iterates | `stopping` | `results_2p_stopping.csv` |
| Figure: backward induction, value and error against T | `convergence`, then `experiments.figures_2p` | `results_2p_convergence.csv` |
| Horizons for each error, length of the games, constants of the termination lemma | `convergence` | `results_2p_convergence_summary.csv` |
| Win probability lost by the policy of horizon T | `convergence` | `results_2p_convergence_policy.csv` |
| Table: discounted value iteration | `discount` | `results_2p_discount.csv` |
| Table: certified solutions | `scaling` | `results_2p_scaling.csv` |
| How often each kind of move is optimal | `strategy` | `results_2p_strategy.csv` |
| Figure: four positions on the board | `strategy`, then `experiments.figures_2p` | `results_2p_strategy_positions.csv` |
| Win probability of the simpler players | `baselines` | `results_2p_baselines.csv` |

`experiments.figures_2p` writes to `report/images/`. It also draws `2p_scaling.pdf` and
`2p_strategy.pdf`, which the report does not use at the moment. `results/estimates_2p.csv` contains
the times and memory that we estimated before running the experiments.
