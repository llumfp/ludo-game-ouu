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
ludo_1p.py                    Part 1: one-player game and backward sweep
tests/                        tests (run with pytest)
experiments/experiment_1p.py  Part 1: scaling experiment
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

## Reproducing the experiments

| Experiment | Command | Parameters | Random seed |
|---|---|---|---|
| Part 1: one player | `python -m experiments.experiment_1p` | l = 6, N ∈ {12, 20, 28, 36, 44, 52}, H ∈ {1, 2, 3, 4} | none (deterministic) |
| Part 1: five horses | `python -m experiments.experiment_1p --track 52 --horses 5 --output results_1p_H5` | l = 6, N = 52, H = 5 | none (deterministic) |
| Part 2: two players | TODO | TODO | TODO |
| Part 3: self-play (bonus) | TODO | TODO | TODO |

The values do not depend on the computer, but the times do: each run writes its date,
command and device to `results/<output>_info.txt`. For now, the results in `results/` were
obtained on a Dell Latitude 3410 (Intel Core i3-10110U, 8 GB RAM, Windows 11).
