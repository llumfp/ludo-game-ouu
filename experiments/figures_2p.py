"""
Figures of the report for Part 2, drawn from the .csv files in results/ (nothing is
computed again). Run from the repository root:

    python -m experiments.figures_2p

Writes report/images/2p_scaling.pdf, 2p_convergence.pdf, 2p_strategy.pdf and
2p_positions.pdf.
"""

import ast
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

from experiments.experiment_2p import COLORS, MARKERS

OUTPUT = os.path.join("report", "images")
GREY = "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8, "pdf.fonttype": 42,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 5})


def read(name):
    with open(os.path.join("results", f"results_2p_{name}.csv"), newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout(w_pad=2)
    fig.savefig(os.path.join(OUTPUT, f"2p_{name}.pdf"))


def scaling():
    rows = read("scaling")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.7))
    for H in (1, 2, 3, 4):
        sub = sorted((r for r in rows if int(r["H"]) == H), key=lambda r: int(r["N"]))
        style = dict(color=COLORS[H - 1], marker=MARKERS[H - 1], label=f"$H={H}$")
        ax1.loglog([int(r["states"]) for r in sub], [float(r["solve_s"]) for r in sub], **style)
        ax2.plot([int(r["N"]) for r in sub],
                 [50 + 25 * (float(r["low"]) + float(r["high"])) for r in sub], **style)
    ax1.set(xlabel="number of states $(x_1,x_2,p)$", ylabel="time (s)", title="Computation time")
    ax1.legend()
    ax2.set(xlabel="track size $N$", ylabel="win probability (%)", title="Player I, who rolls first",
            xticks=sorted({int(r["N"]) for r in rows}))
    save(fig, "scaling")


def convergence():
    rows = read("convergence")
    T, value, low, high, survival = (np.array([float(r[k]) for r in rows]) for k in
                                     ("T", "algorithm_2", "low", "high", "simulated_P_tau_gt_T"))
    star = (low[-1] + high[-1]) / 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 2.8))
    ax1.fill_between(T, low, high, color=COLORS[0], alpha=0.18, lw=0, label=r"$[U^-_T,\,U^+_T]$")
    ax1.plot(T, value, color=COLORS[0], label=r"$U_T$")
    ax1.axhline(star, color=GREY, lw=0.9, ls="--", label="$W^*$")
    ax1.set(xlabel="horizon $T$", title="Value at the start")
    ax1.legend()
    ax2.semilogy(T, high - low, color=COLORS[0], label="$U^+_T-U^-_T$")
    ax2.semilogy(T, 2 * np.where(survival > 0, survival, np.nan), color="#191919", ls=":", lw=1.3,
                 label=r"$2\,P(\tau>T)$, simulated")
    ax2.semilogy(T, np.abs(value - star), color=COLORS[1], label="$|U_T-W^*|$")
    ax2.set(xlabel="horizon $T$", title="Error at the start", ylim=(1e-8, 1e3))
    ax2.legend(loc="upper right")
    save(fig, "convergence")


def strategy():
    rows = read("strategy")[::-1]
    share = [100 * float(r["strictly_optimal"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    ax.barh([r["kind"] for r in rows], share, color=COLORS[0], height=0.6)
    for i, s in enumerate(share):
        ax.text(s + 1, i, f"{s:.0f}%", va="center")
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 108), xlabel="% of the choices where it is the best move")
    save(fig, "strategy")


# Board of 52 squares on a 15 x 15 grid: (column, row) of the global squares 0, ..., 51.
# Player I starts on square 0 (left) and Player II on square 26 (right).
TRACK = ([(c, 6) for c in range(6)] + [(6, r) for r in range(5, -1, -1)] + [(7, 0)]
         + [(8, r) for r in range(6)] + [(c, 6) for c in range(9, 15)] + [(14, 7)]
         + [(c, 8) for c in range(14, 8, -1)] + [(8, r) for r in range(9, 15)] + [(7, 14)]
         + [(6, r) for r in range(14, 8, -1)] + [(c, 8) for c in range(5, -1, -1)] + [(0, 7)])
BASE = {1: (2.5, 2.5), 2: (11.5, 11.5)}
PLAYER = {1: COLORS[0], 2: COLORS[1]}
TINT = {1: "#d3e5f9", 2: "#fde0d1"}
# positions shown in the report, with their letter there
SHOWN = [((20, 53), (51, 58)), ((23, 54), (1, 57)), ((0, 26), (5, 6)), ((1, 31), (6, 21))]


def square(player, position):
    """(column, row) of a horse of this player at this position (N = 52, l = 6)."""
    if position == 0:
        return BASE[player]
    if position <= 52:
        return TRACK[(position - 1 + 26 * (player - 1)) % 52]
    return (position - 52, 7) if player == 1 else (14 - (position - 52), 7)


def draw_board(ax):
    for i, (c, r) in enumerate(TRACK):
        color = TINT[1] if i == 0 else TINT[2] if i == 26 else "white"
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=color, ec="#b5b5b5", lw=0.5))
    for player in (1, 2):
        for position in range(53, 58):
            c, r = square(player, position)
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=TINT[player], ec="#b5b5b5", lw=0.5))
        c, r = BASE[player]
        ax.add_patch(Rectangle((c - 1.5, r - 1.5), 3, 3, fc=TINT[player], ec="#b5b5b5", lw=0.5))
        ax.text(c, r + 2.2, f"base {'I' * player}", ha="center", va="center", fontsize=6.5, color=GREY)
    ax.add_patch(Rectangle((5.5, 5.5), 3, 3, fc="white", ec="#b5b5b5", lw=0.5))
    ax.add_patch(Polygon([(5.5, 5.5), (7, 7), (5.5, 8.5)], fc=TINT[1], ec="#b5b5b5", lw=0.5))
    ax.add_patch(Polygon([(8.5, 5.5), (7, 7), (8.5, 8.5)], fc=TINT[2], ec="#b5b5b5", lw=0.5))
    ax.set(xlim=(-0.7, 14.7), ylim=(14.7, -0.7), aspect="equal")
    ax.axis("off")


def draw_move(ax, path, end_gap, **style):
    """Arrow along the squares of `path`, starting at the edge of the horse that moves."""
    points = np.array(path, dtype=float)
    first, last = points[1] - points[0], points[-1] - points[-2]
    points[0] += 0.5 * first / np.hypot(*first)
    points[-1] -= end_gap * last / np.hypot(*last)
    ax.plot(*points.T, lw=1.5, zorder=3, **style)
    ax.add_patch(FancyArrowPatch(points[-1] - 0.01 * last, points[-1], arrowstyle="-|>", shrinkA=0,
                                 shrinkB=0, mutation_scale=8, lw=1, color=style["color"], zorder=5))


def positions():
    rows = read("strategy_positions")
    fig, axes = plt.subplots(2, 2, figsize=(4.9, 5.6))
    for ax, letter, (own, other) in zip(axes.flat, "ABCD", SHOWN):
        moves = [r for r in rows if ast.literal_eval(r["own"]) == own
                 and ast.literal_eval(r["opponent"]) == other]
        moves.sort(key=lambda r: r["optimal"] != "True")  # optimal move first
        die = int(moves[0]["die"])
        draw_board(ax)
        ax.set_title(f"{letter}: {own} against {other}, roll {die}", pad=3, fontsize=8)
        for i, r in enumerate(moves):
            best = r["optimal"] == "True"
            style = dict(color="#191919", ls="-") if best else dict(color="#8a8a8a", ls=(0, (2, 1.2)))
            start = int(r["horse_moved"])
            end = 1 if start == 0 else start + die
            captured = [v for v in other if 1 <= v <= 52 and end <= 52 and abs(v - end) == 26]
            path = [square(1, k) for k in ([0, 1] if start == 0 else range(start, end + 1))]
            draw_move(ax, path, 0.5 if captured else 0.05, **style)
            what = (f", captures {captured[0]}" if captured else ", reaches the end" if end == 58
                    else ", enters" if start == 0 else "")
            y = 15.4 + 1.2 * i
            ax.plot([0, 1.4], [y, y], lw=1.5, clip_on=False, **style)
            ax.text(1.8, y, f"{start} to {end}{what}: {100 * float(r['win_probability']):.1f}%",
                    va="center", fontsize=7, fontweight="bold" if best else "normal")
        for player, horses in ((1, own), (2, other)):
            for position in horses:
                c, r = square(player, position)
                ax.add_patch(Circle((c, r), 0.47, fc=PLAYER[player], ec="white", lw=0.6, zorder=4))
                ax.text(c, r, position, ha="center", va="center", color="white", fontsize=5.3,
                        fontweight="bold", zorder=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.07, wspace=0.05, hspace=0.27)
    fig.savefig(os.path.join(OUTPUT, "2p_positions.pdf"))


if __name__ == "__main__":
    os.makedirs(OUTPUT, exist_ok=True)
    scaling()
    convergence()
    strategy()
    positions()
