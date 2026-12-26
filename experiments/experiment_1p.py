"""
Scaling of the one-player backward sweep. Run from the repository root:

    python -m experiments.experiment_1p                          (default experiment)
    python -m experiments.experiment_1p --track 52 --horses 5 --output results_1p_H5

For every board size N and number of horses H, solve the game and record the
number of states, the time and the expected number of rolls -W(0, ..., 0).
The algorithm is deterministic: no random seed is needed.
Results go to results/: <output>.csv, <output>.png and <output>_info.txt
(date, command, device and system, since the times depend on the computer).
"""

import argparse
import csv
import os
import platform
import sys
import time
from datetime import datetime
from math import comb

import matplotlib.pyplot as plt

from ludo_1p import LudoGame1Player

parser = argparse.ArgumentParser(description="Scaling of the one-player backward sweep")
parser.add_argument("--lane", type=int, default=6, help="l: private lane + end, so L = N + l")
parser.add_argument("--track", type=int, nargs="+", default=[12, 20, 28, 36, 44, 52],
                    help="track sizes N (52 is the full-size board)")
parser.add_argument("--horses", type=int, nargs="+", default=[1, 2, 3, 4],
                    help="numbers of horses H (5 takes minutes: ~7M states)")
parser.add_argument("--output", default="results_1p", help="name of the files in results/")
parser.add_argument("--device", default="Dell Latitude 3410, Intel Core i3-10110U (2 cores, 4 threads), 8 GB RAM",
                    help="computer used for the run (written to the _info.txt file)")
args = parser.parse_args()

os.makedirs("results", exist_ok=True)
path = os.path.join("results", args.output)

LANE = args.lane
TRACK_SIZES = args.track
HORSES = args.horses

rows = []
for H in HORSES:
    for N in TRACK_SIZES:
        L = N + LANE
        start = time.perf_counter()
        W, pi = LudoGame1Player(L, H).solve()
        seconds = time.perf_counter() - start
        states = comb(L + H, H)  # sorted position vectors in {0, ..., L}^H
        rolls = -W[(0,) * H]
        rows.append([N, L, H, states, seconds, rolls])
        print(f"N={N:2d} L={L:2d} H={H}: {states:7d} states, {seconds:6.2f} s, {rolls:.4f} rolls")

with open(f"{path}_info.txt", "w") as f:
    f.write(f"date: {datetime.now():%Y-%m-%d %H:%M}\n")
    f.write(f"command: python -m experiments.experiment_1p {' '.join(sys.argv[1:])}\n")
    f.write(f"device: {args.device}\n")
    f.write(f"system: {platform.platform()}, {os.cpu_count()} logical CPUs\n")
    f.write(f"python: {platform.python_version()}\n")

with open(f"{path}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["N", "L", "H", "states", "seconds", "expected_rolls"])
    writer.writerows(rows)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for H in HORSES:
    sub = [r for r in rows if r[2] == H]
    ax1.loglog([r[3] for r in sub], [r[4] for r in sub], "o-", label=f"H={H}")
    ax2.plot([r[0] for r in sub], [r[5] for r in sub], "o-", label=f"H={H}")
ax1.set(xlabel="number of states", ylabel="time (s)", title="Computation time")
ax2.set(xlabel="track size N", ylabel="expected rolls", title="Expected number of rolls")
ax1.legend()
ax2.legend()
fig.tight_layout()
fig.savefig(f"{path}.png", dpi=150)
