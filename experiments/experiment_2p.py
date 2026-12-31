"""
Two-player experiments. Run from the repository root:

    python -m experiments.experiment_2p scaling
    python -m experiments.experiment_2p convergence discount strategy baselines

scaling      certified value W(0, 0, 1), time and memory for growing N and H
convergence  Algorithm 2: how large must the horizon T be?
stopping     error left when backward induction stops at ||U_{k+1} - U_k|| < eps
discount     discounted value iteration: effect of gamma on the value and on the policy
strategy     what the optimal policy does, in self-play and in chosen positions
baselines    optimal policy against simpler ones, among them the optimal policy of Part 1

Results go to results/<output>_<experiment>*.csv, .png and _info.txt.
scaling saves after every board and skips the boards already in its .csv file, so it can
be interrupted; delete the file to start again. Every board runs in its own process, so
that the peak memory is the one of that board.
The solvers are deterministic; the simulations use the seed --seed.
"""

import argparse
import csv
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

try:
    import resource  # not available on Windows
except ImportError:
    resource = None

from ludo_1p import LudoGame1Player
from ludo_2p import RANDOM, FastSolver2P, LudoGame2Players

BOARDS = ([(N, H) for H in (1, 2) for N in (12, 20, 28, 36, 44, 52)]
          + [(12, 3), (20, 3), (28, 3), (12, 4), (36, 3)])
GAMMAS = [0.9, 0.95, 0.99, 0.995, 0.999, 0.9999]
HORIZONS = [10, 20, 40, 80, 160]
LOSS_PRECISION = 5e-8  # smallest win probability loss that evaluate(eps=1e-7) can resolve
TIE = 1e-7  # differences of value below this are ties (W* is known to 1e-9)
# (own horses, opponent's horses, die) for N = 52, H = 2
POSITIONS = [
    ((21, 52), (52, 58), 5),  # capture a horse about to leave the track, or advance in the lane
    ((20, 53), (51, 58), 5),  # capture it, or bring a horse home
    ((23, 54), (1, 57), 4),   # the same choice when the horse to capture has just entered
    ((0, 26), (5, 6), 6),     # enter, or capture a horse that has just entered
    ((0, 14), (50, 51), 6),   # enter, or chase two horses about to leave the track
    ((1, 31), (6, 21), 5),    # advance the last horse, or pass in front of an opponent
]

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]


# ------------------------------------------------------------------ output files

def device_name():
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        cpu = platform.processor() or platform.machine()
    if not hasattr(os, "sysconf"):
        return cpu
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return f"{cpu}, {memory:.0f} GB RAM"


def write_info(path, args, seconds):
    with open(f"{path}_info.txt", "w") as f:
        f.write(f"date: {datetime.now():%Y-%m-%d %H:%M}\n")
        f.write(f"command: python -m experiments.experiment_2p {' '.join(sys.argv[1:])}\n")
        f.write(f"parameters: {vars(args)}\n")
        f.write(f"seconds: {seconds:.0f}\n")
        f.write(f"device: {args.device or device_name()}\n")
        f.write(f"system: {platform.platform()}, {os.cpu_count()} logical CPUs\n")
        f.write(f"python: {platform.python_version()}, numpy: {np.__version__}\n")


def write_csv(name, header, rows):
    with open(f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def new_figure(n, height=4.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "axes.titlecolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666", "text.color": "#191919",
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7})
    return plt.subplots(1, n, figsize=(5.2 * n, height))


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(f"{name}.png", dpi=150)


# ----------------------------------------------------------------------- scaling

def peak_memory_mb():
    if resource is None:
        return float("nan")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak * 1024 / 1e6  # bytes or kB


def solve_board(N, lane, H, eps):
    """Run in a separate process: solve one board and measure it."""
    before = peak_memory_mb()
    start = time.perf_counter()
    solver = FastSolver2P(LudoGame2Players(N, lane, H))
    setup = time.perf_counter() - start
    start = time.perf_counter()
    low, high, rolls = solver.certified_backward_induction(eps)
    seconds = time.perf_counter() - start
    gap = max(float((h - l).max()) for h, l in zip(high, low))
    return dict(N=N, L=N + lane, H=H, states=2 * solver.C**2 - 2, rolls=rolls,
                setup_s=setup, solve_s=seconds, s_per_roll=seconds / rolls,
                low=float(low[0, 0]), high=float(high[0, 0]), max_gap=gap,
                arrays_mb=4 * solver.C**2 * 8 / 1e6, peak_mb=peak_memory_mb(), import_mb=before)


def scaling(args, path):
    rows = []
    if os.path.exists(f"{path}.csv"):
        with open(f"{path}.csv", newline="") as f:
            rows = [{k: int(x) if x.isdigit() else float(x) for k, x in r.items()}
                    for r in csv.DictReader(f)]
    done = {(int(r["N"]), int(r["H"])) for r in rows}
    if done.issuperset(args.boards):
        print(f"All boards are already in {path}.csv. Delete it, or use another --output, to solve them again")
        return False
    context = multiprocessing.get_context("spawn")
    for N, H in args.boards:
        if (N, H) in done:
            print(f"N={N} H={H}: already in {path}.csv")
            continue
        print(f"N={N} H={H}: started {datetime.now():%H:%M:%S}", flush=True)
        with context.Pool(1) as pool:
            r = pool.apply(solve_board, (N, args.lane, H, args.eps))
        rows.append(r)
        with open(f"{path}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(r))
            writer.writeheader()
            writer.writerows(rows)
        print(f"    {r['states']} states, {r['rolls']} rolls, {r['solve_s']:.1f} s, "
              f"{r['peak_mb']:.0f} MB, W in [{r['low']:.7f}, {r['high']:.7f}]", flush=True)

    fig, (ax1, ax2, ax3) = new_figure(3)
    for H in sorted({int(r["H"]) for r in rows}):
        sub = sorted((r for r in rows if r["H"] == H), key=lambda r: r["N"])
        style = dict(color=COLORS[H - 1], marker=MARKERS[H - 1], label=f"H={H}")
        ax1.loglog([r["states"] for r in sub], [r["solve_s"] for r in sub], **style)
        ax2.plot([r["N"] for r in sub], [(1 + (r["low"] + r["high"]) / 2) / 2 for r in sub], **style)
        ax3.plot([r["N"] for r in sub], [r["rolls"] for r in sub], **style)
    ax1.set(xlabel="number of states (x1, x2, p)", ylabel="time (s)", title="Computation time")
    ax2.set(xlabel="track size N", ylabel="probability", title="Player I (rolls first) wins")
    ax3.set(xlabel="track size N", ylabel="passes", title=f"Passes until the gap is below {args.eps:g}")
    for ax in (ax2, ax3):
        ax.set_xticks(sorted({int(r["N"]) for r in rows}))
    ax1.legend()
    save_figure(fig, path)
    return True


# ------------------------------------------------- experiments on one single board

class Board:
    """Solver, W* (to 1e-9) and optimal policy, computed once for all experiments."""

    def __init__(self, args):
        self.game = LudoGame2Players(args.track, args.lane, args.horses)
        self.solver = FastSolver2P(self.game)
        self.history = []
        print(f"N={args.track} H={args.horses}: computing W*", flush=True)
        low, high, self.rolls = self.solver.certified_backward_induction(1e-9, history=self.history)
        self.v = (low + high) / 2
        self.v0 = float(self.v[0, 0])
        self.optimal = self.solver.policy(self.v)

    def loss(self, policy):
        """Bounds on the win probability lost by Player I with this policy instead of
        an optimal one, against an opponent who knows it and answers optimally."""
        low, high = self.solver.evaluate(policy, None, eps=1e-7)
        return max(self.v0 - high, 0) / 2, max(self.v0 - low, 0) / 2

    def decisions(self, games, seed):
        """Rolls of optimal self-play where two horses lead to different positions."""
        record = []
        self.solver.simulate(self.optimal, self.optimal, games, seed, record=record)
        a, b, die = (np.concatenate(x) for x in zip(*record))
        nxt = self.solver.next_index[a, die - 1]
        largest = nxt.max(axis=1)
        smallest = np.where(nxt >= 0, nxt, self.solver.C).min(axis=1)
        real = largest > smallest
        return a[real], b[real], die[real], len(a)


def convergence(args, path, board):
    """Algorithm 2: value, certified error and P(tau > T) as functions of T."""
    solver, game = board.solver, board.game
    T_max = len(board.history)
    middle = []
    solver.backward_induction(T_max, history=middle)
    low, high = np.array(board.history).T
    _, length = solver.simulate(board.optimal, board.optimal, args.games, args.seed)
    T = np.arange(1, T_max + 1)
    survival = np.array([(length > t).mean() for t in T])
    write_csv(path, ["T", "algorithm_2", "low", "high", "simulated_P_tau_gt_T"],
              zip(T, middle, low, high, survival))

    losses = []
    for horizon in args.horizons:
        policy = solver.policy(solver.backward_induction(horizon))
        lo, hi = board.loss(policy)
        losses.append([horizon, middle[min(horizon, T_max) - 1], lo, hi])
        print(f"T={horizon}: win probability lost by its policy in [{lo:.2e}, {hi:.2e}]", flush=True)
    write_csv(f"{path}_policy", ["T", "algorithm_2", "loss_low", "loss_high"], losses)

    M = 2 * game.H * (1 + (game.L - 1) // 6) + 10 * game.H - 1
    summary = [["W*(0,0,1)", board.v0], ["mean number of rolls", length.mean()],
               ["99% quantile of rolls", np.quantile(length, 0.99)], ["longest game", length.max()],
               ["M of Lemma 2", M], ["log10(delta) of Lemma 2", -M * np.log10(6)]]
    for eps in (1e-2, 1e-4, 1e-6):
        # first T accepted by |W^(2T) - W^(T)| < eps, and by the gap at the initial state
        doubling = next((t for t in range(1, T_max // 2 + 1)
                         if abs(middle[2 * t - 1] - middle[t - 1]) < eps), None)
        certified = int(T[high - low < eps][0])
        summary.append([f"T certified for eps={eps:g}", certified])
        if doubling:
            summary.append([f"T of the doubling test for eps={eps:g}", doubling])
            summary.append([f"its true error for eps={eps:g}", abs(middle[doubling - 1] - board.v0)])
    write_csv(f"{path}_summary", ["quantity", "value"], summary)

    fig, (ax1, ax2, ax3) = new_figure(3)
    ax1.fill_between(T, low, high, color=COLORS[0], alpha=0.15, lw=0, label="certified interval")
    ax1.plot(T, middle, color=COLORS[0], label="Algorithm 2")
    ax1.axhline(board.v0, color="#666666", lw=1, ls="--", label="W*")
    ax1.set(xlabel="horizon T", ylabel="value at the start", title="Value of the truncated game")
    ax1.legend()
    ax2.semilogy(T, high - low, color=COLORS[0], label="certified gap")
    ax2.semilogy(T, np.abs(np.array(middle) - board.v0), color=COLORS[1], label="true error of Algorithm 2")
    ax2.semilogy(T, np.where(survival > 0, survival, np.nan), color=COLORS[2], label="P(tau > T), simulated")
    ax2.set(xlabel="horizon T", title="Error at the start", ylim=(1e-9, 3))
    ax2.legend()
    ax3.loglog([r[0] for r in losses], [max(r[3], 1e-8) for r in losses], "o-", color=COLORS[0])
    ax3.axhline(LOSS_PRECISION, color="#666666", lw=1, ls="--", label="precision of the evaluation")
    ax3.legend()
    ax3.set(xlabel="horizon T", ylabel="win probability lost (upper bound)",
            title="Last policy of Algorithm 2, used at every roll")
    save_figure(fig, path)


def stopping(args, path, board):
    """Largest error over all states when Algorithm 2 stops at ||U_{k+1} - U_k|| < eps."""
    solver, rows = board.solver, []
    v, k = solver._start(0.0), 0
    for eps in (1e-2, 1e-4, 1e-6):
        delta = np.inf
        while delta >= eps:
            delta = solver._pass(v, solver._other_side(v))
            k += 1
        rows.append([eps, k, delta, float(np.abs(v - board.v).max()), abs(float(v[0, 0]) - board.v0)])
        print(f"eps={eps:g}: T={k}, largest error {rows[-1][3]:.2e}", flush=True)
    write_csv(path, ["eps", "T", "delta", "largest_error", "error_at_start"], rows)


def discount(args, path, board):
    """Discounted value iteration: value, passes, changed decisions and win probability lost."""
    solver = board.solver
    a, b, die, _ = board.decisions(args.games // 10, args.seed)
    Q = solver.action_values(board.v, a, b, die)
    best = np.nanmax(Q, axis=1)
    rows = []
    for gamma in args.gammas:
        eps = 1e-6 * (1 - gamma) / gamma  # so that ||U - W_gamma|| <= 1e-6
        start = time.perf_counter()
        v, passes, _ = solver.discounted_value_iteration(gamma, eps=eps)
        seconds = time.perf_counter() - start
        policy = solver.policy(v)
        z = policy[a, b, die - 1].astype(int)
        regret = best - Q[np.arange(len(a)), z]
        lo, hi = board.loss(policy)
        rows.append([gamma, float(v[0, 0]), board.v0, passes, seconds, (regret > TIE).mean(), lo, hi])
        print(f"gamma={gamma}: value {v[0, 0]:.6f}, {passes} passes, "
              f"{rows[-1][5]:.2%} decisions changed, loss in [{lo:.2e}, {hi:.2e}]", flush=True)
        write_csv(path, ["gamma", "value", "undiscounted_value", "passes", "seconds",
                         "changed_decisions", "loss_low", "loss_high"], rows)

    fig, axes = new_figure(3)
    x = [1 - r[0] for r in rows]
    for ax, y in zip(axes, ([r[1] for r in rows], [100 * r[5] for r in rows],
                            [max(r[7], 1e-8) for r in rows])):
        ax.semilogx(x, y, "o-", color=COLORS[0])
        ax.invert_xaxis()
        ax.set_xticks(x, [f"{r[0]:g}" for r in rows], rotation=45)
        ax.minorticks_off()
        ax.set_xlabel("discount gamma")
    axes[0].axhline(board.v0, color="#666666", lw=1, ls="--", label="gamma = 1")
    axes[0].legend()
    axes[2].axhline(LOSS_PRECISION, color="#666666", lw=1, ls="--", label="precision of the evaluation")
    axes[2].legend()
    axes[0].set(title="Discounted value at the start")
    axes[1].set(ylabel="% of real choices", title="Decisions that are no longer optimal")
    axes[2].set(yscale="log", ylabel="win probability lost (upper bound)", title="Cost of discounting")
    save_figure(fig, path)


def threatened(game, u, x):
    """Can an opponent at x capture a horse standing on u with a single roll?"""
    if not 1 <= u <= game.N:
        return False
    targets = [1 if v == 0 else v + d for v in x if v <= game.N for d in ((6,) if v == 0 else range(1, 7))]
    return any(t <= game.N and abs(t - u) == game.N // 2 for t in targets)


def strategy(args, path, board):
    """How often each kind of move is optimal when there is an alternative."""
    game, solver = board.game, board.solver
    a, b, die, rolls = board.decisions(args.games, args.seed)
    print(f"{rolls} rolls with a legal move, {len(a)} real choices", flush=True)
    Q = solver.action_values(board.v, a, b, die)
    X = np.array(solver.X)
    legal = ~np.isnan(Q)
    x, u = X[a], solver.landing[a, die - 1]
    danger = np.array([[threatened(game, s, y) for y in solver.X] for s in range(game.L + 1)])
    hit = solver.captured[u, b[:, None]] != b[:, None]
    now, after = danger[x, b[:, None]], danger[u, solver.captured[u, b[:, None]]]
    farthest = np.where(legal, x, -1).max(axis=1)[:, None]
    kinds = {
        "capture": hit,
        "bring a horse home": u == game.L,
        "enter from the base": x == 0,
        "leave the track for the lane": (1 <= x) & (x <= game.N) & (u > game.N),
        "escape: threatened horse to a safe square": now & ~after,
        "move into a threat": ~now & after,
        "move the most advanced horse": x == farthest,
    }
    rows = []
    for name, kind in kinds.items():
        # keep the choices where some legal horse is of this kind and some other is not
        yes, no = kind & legal, ~kind & legal
        both = yes.any(axis=1) & no.any(axis=1)
        q_yes = np.where(yes, Q, -np.inf).max(axis=1)[both]
        q_no = np.where(no, Q, -np.inf).max(axis=1)[both]
        gain = (q_yes - q_no) / 2  # in win probability
        rows.append([name, int(both.sum()), (gain > TIE).mean(), (np.abs(gain) <= TIE).mean(),
                     gain.mean(), gain.min(), gain.max()])
        print(f"{name}: {both.sum()} choices, optimal {rows[-1][2]:.1%}, tie {rows[-1][3]:.1%}, "
              f"mean gain {gain.mean():+.4f}", flush=True)
    write_csv(path, ["kind", "choices", "strictly_optimal", "tie", "mean_gain", "min_gain", "max_gain"], rows)

    examples = []
    if (game.N, game.H) == (52, 2):
        for own, other, d in POSITIONS:
            q = solver.action_values(board.v, [solver.index[own]], [solver.index[other]], [d])[0]
            for z in range(game.H):
                if not np.isnan(q[z]):
                    examples.append([own, other, d, own[z], (1 + q[z]) / 2, q[z] == np.nanmax(q)])
        write_csv(f"{path}_positions", ["own", "opponent", "die", "horse_moved", "win_probability",
                                        "optimal"], examples)

    fig, ax = new_figure(1, height=4.2)
    fig.set_size_inches(8.5, 4.2)
    names = [r[0] for r in rows][::-1]
    share = [100 * r[2] for r in rows][::-1]
    ax.barh(names, share, color=COLORS[0], height=0.6)
    for i, s in enumerate(share):
        ax.text(s + 1, i, f"{s:.0f}%", va="center")
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 105), xlabel="% of choices where it is strictly the best move",
           title="Optimal self-play: how often each kind of move is chosen")
    save_figure(fig, path)


def part1_policy(solver):
    """Optimal policy of Part 1 (fewest rolls to finish): ignores the opponent."""
    _, pi = LudoGame1Player(solver.game.L, solver.game.H).solve()
    table = np.full((solver.C, solver.C, 6), -1, dtype=np.int8)
    for a, x in enumerate(solver.X[:-1]):
        for die in range(1, 7):
            z = pi(x, die)
            table[a, :, die - 1] = -1 if z is None else z
    return table


def capture_policy(solver, otherwise):
    """Capture as much opponent progress as possible; without a capture, play `otherwise`."""
    table = otherwise.copy()
    progress = np.array([sum(x) for x in solver.X])
    taken = progress[None, :] - progress[solver.captured]  # [u, b]
    for a in range(solver.C - 1):
        for d in range(6):
            most = np.zeros(solver.C, dtype=np.int64)
            for z, _, u in solver.moves[a][d]:
                better = taken[u] > most
                table[a, better, d] = z
                most = np.maximum(most, taken[u])
    return table


def baselines(args, path, board):
    solver = board.solver
    racing = part1_policy(solver)
    players = {"optimal": board.optimal, "capture first": capture_policy(solver, racing),
               "Part 1 optimal": racing, "random": RANDOM}
    names = list(players)

    # simulated win probability, averaged over who starts
    first = np.empty((len(names), len(names)))
    for i, row in enumerate(names):
        for j, column in enumerate(names):
            winner, _ = solver.simulate(players[row], players[column], args.games,
                                        args.seed + len(names) * i + j)
            first[i, j] = (winner == 1).mean()
    average = (first + 1 - first.T) / 2
    write_csv(path, ["first_player", "second_player", "first_wins", "row_wins_averaged_over_start"],
              [[names[i], names[j], first[i, j], average[i, j]]
               for i in range(len(names)) for j in range(len(names))])

    exact = []
    for name in names:
        low, high = solver.evaluate(players[name], board.optimal, eps=1e-7)
        lo, hi = board.loss(players[name])
        exact.append([name, (1 + low) / 2, (1 + high) / 2, lo, hi])
        print(f"{name}: starts against optimal and wins {(1 + low) / 2:.5f}, "
              f"worst-case loss {hi:.5f}", flush=True)
        write_csv(f"{path}_exact", ["first_player", "wins_low", "wins_high",
                                    "worst_case_loss_low", "worst_case_loss_high"], exact)

    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = new_figure(1, height=4.6)
    fig.set_size_inches(6.4, 4.8)
    diverging = LinearSegmentedColormap.from_list("d", ["#f47230", "#efefef", "#257de0"])
    spread = max(100 * np.abs(average - 0.5).max(), 1)
    ax.imshow(100 * average, cmap=diverging, vmin=50 - spread, vmax=50 + spread)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{100 * average[i, j]:.1f}", ha="center", va="center", color="#0b0b0b")
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    ax.set(xlabel="opponent", title="Win probability of the row player (%)\naveraged over who starts")
    save_figure(fig, path)


# -------------------------------------------------------------------------- main

def board_type(text):
    N, H = text.split(",")
    return int(N), int(H)


def main():
    single = {"convergence": convergence, "stopping": stopping, "discount": discount,
              "strategy": strategy, "baselines": baselines}
    parser = argparse.ArgumentParser(description="Two-player experiments",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("experiments", nargs="+", choices=["scaling", *single])
    parser.add_argument("--lane", type=int, default=6, help="l: private lane + end, so L = N + l")
    parser.add_argument("--boards", type=board_type, nargs="+", default=BOARDS, metavar="N,H",
                        help="boards of the scaling experiment")
    parser.add_argument("--eps", type=float, default=1e-6, help="certified gap in the scaling experiment")
    parser.add_argument("--track", type=int, default=52, help="N in the other experiments")
    parser.add_argument("--horses", type=int, default=2, help="H in the other experiments")
    parser.add_argument("--gammas", type=float, nargs="+", default=GAMMAS)
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--games", type=int, default=100_000, help="simulated games")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output", default="results_2p", help="prefix of the files in results/")
    parser.add_argument("--device", help="computer used (default: detected)")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    board = None
    for name in args.experiments:
        path = os.path.join("results", f"{args.output}_{name}")
        print(f"== {name}", flush=True)
        start = time.perf_counter()
        if name == "scaling":
            if not scaling(args, path):
                continue  # nothing was computed: keep the existing _info.txt
        else:
            board = board or Board(args)
            single[name](args, path, board)
        write_info(path, args, time.perf_counter() - start)


if __name__ == "__main__":
    main()
