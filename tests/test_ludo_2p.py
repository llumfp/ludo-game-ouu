"""Tests for the two-player game"""

import numpy as np
import pytest
from ludo_2p import RANDOM, FastSolver2P, LudoGame2Players

SMALL = [(2, 1), (6, 1), (12, 1), (2, 2)]  # (N, H), with l = 6


def assert_same_values(game, solver, U, v):
    for s in U:
        if not game.winner(s):
            assert solver.value(v, s) == pytest.approx(U[s], abs=1e-12)


# ---------------------------------------------------------------- rules

def test_capture_is_same_physical_square():
    # |u - v| = N/2 is the same as phi_1(u) = phi_2(v)
    game = LudoGame2Players(12, 6, 1)
    for u in range(1, game.L + 1):
        for v in range(game.L + 1):
            shared = u <= 12 and 1 <= v <= 12 and (u - 1) % 12 == (v - 1 + 6) % 12
            assert game.capture(u, (v,)) == ((0,) if shared else (v,))


def test_captures():
    game = LudoGame2Players(12, 6, 2)
    # both directions, for both players
    assert game.next_state(((2, 5), (0, 9), 1), 1, 0) == ((3, 5), (0, 0), 2)
    assert game.next_state(((2, 5), (0, 9), 2), 2, 1) == ((0, 2), (0, 11), 1)
    # entering captures on the starting square, and a 6 keeps the turn
    assert game.next_state(((0, 0), (7, 7), 1), 6, 0) == ((0, 1), (0, 0), 1)
    # passing over a horse does nothing, lanes are safe
    assert game.next_state(((2, 5), (0, 9), 1), 2, 0) == ((4, 5), (0, 9), 2)
    assert game.next_state(((12, 12), (7, 8), 1), 1, 0) == ((12, 13), (7, 8), 2)
    assert game.next_state(((1, 7), (13, 13), 1), 6, 0) == ((7, 7), (13, 13), 1)


def test_turns_and_passes():
    game = LudoGame2Players(12, 6, 2)
    s0 = game.initial_state()
    assert game.actions(s0, 5) == [] and game.actions(s0, 6) == [0, 1]
    assert game.next_state(s0, 5, None) == ((0, 0), (0, 0), 2)
    # a 6 without a legal move also gives an extra roll
    stuck = ((17, 18), (0, 0), 1)
    assert game.actions(stuck, 6) == []
    assert game.next_state(stuck, 6, None) == stuck
    # winning with a 6
    assert game.winner(game.next_state(((12, 18), (0, 0), 1), 6, 0)) == 1


def test_board_assumptions():
    with pytest.raises(ValueError):
        LudoGame2Players(13, 6, 1)
    with pytest.raises(ValueError):
        LudoGame2Players(12, 5, 1)


def test_lemma_2_sequence():
    # The rolls of the proof end the game within M rolls, whatever the moves
    rng = np.random.default_rng(0)
    for N, H in [(2, 1), (12, 2), (20, 3), (52, 4)]:
        game = LudoGame2Players(N, 6, H)
        M = 2 * H * (1 + (game.L - 1) // 6) + 10 * H - 1
        for _ in range(100):
            x1, x2 = (tuple(sorted(rng.integers(0, game.L, H).tolist())) for _ in range(2))
            s, rolls = (x1, x2, int(rng.integers(1, 3))), 0
            while not game.winner(s):
                die = 6 if min(s[s[2] - 1]) <= game.L - 6 else 1
                s = game.next_state(s, die, int(rng.choice(game.actions(s, die))))
                rolls += 1
            assert rolls <= M


# ------------------------------------------------- reference against fast version

@pytest.mark.parametrize("N,H", SMALL)
def test_backward_induction(N, H):
    game = LudoGame2Players(N, 6, H)
    solver = FastSolver2P(game)
    for T in (1, 2, 3, 10):
        U, _ = game.backward_induction(T)
        assert_same_values(game, solver, U, solver.backward_induction(T))


@pytest.mark.parametrize("N,H,T", [(12, 2, 3), (2, 3, 2)])
def test_backward_induction_larger_boards(N, H, T):
    # The comparison quoted in the report: every state agrees within 1e-15
    game = LudoGame2Players(N, 6, H)
    solver = FastSolver2P(game)
    U, _ = game.backward_induction(T)
    v = solver.backward_induction(T)
    assert max(abs(U[s] - solver.value(v, s)) for s in U if not game.winner(s)) < 1e-15


@pytest.mark.parametrize("N,H", SMALL)
@pytest.mark.parametrize("gamma", [0.5, 0.95])
def test_discounted_value_iteration(N, H, gamma):
    # Against the discounted equations written directly: a win or a loss at this roll
    # pays +1 or -1, otherwise the value of the next state is multiplied by gamma
    game = LudoGame2Players(N, 6, H)
    solver = FastSolver2P(game)
    U = {s: 0.0 for s in game.states()}
    for passes in range(1, 13):
        U_new = dict(U)
        for s in U:
            if game.winner(s):
                continue
            best = max if s[2] == 1 else min
            U_new[s] = sum(
                best({0: gamma * U[t], 1: 1.0, 2: -1.0}[game.winner(t)]
                     for t in (game.next_state(s, die, z) for z in game.actions(s, die) or [None]))
                for die in range(1, 7)) / 6
        delta = max(abs(U_new[s] - U[s]) for s in U)
        U = U_new
        if delta < 1e-3:
            break
    v, fast_passes, fast_delta = solver.discounted_value_iteration(gamma, K=12, eps=1e-3)
    assert fast_passes == passes
    assert fast_delta == pytest.approx(delta, abs=1e-12)
    assert_same_values(game, solver, U, v)


@pytest.mark.parametrize("N,H", SMALL)
def test_certified_runs(N, H):
    # low and high are Algorithm 2 with unfinished games worth -1 and +1
    game = LudoGame2Players(N, 6, H)
    solver = FastSolver2P(game)
    low, high, _ = solver.certified_backward_induction(eps=0, max_rolls=5)
    minus, _ = game.backward_induction(5, unfinished=-1.0)
    plus, _ = game.backward_induction(5, unfinished=1.0)
    for (x1, x2, p) in plus:
        a, b = solver.index[x1], solver.index[x2]
        if not game.winner((x1, x2, p)):
            lo, hi = (low[a, b], high[a, b]) if p == 1 else (-high[b, a], -low[b, a])
            assert lo == pytest.approx(minus[x1, x2, p], abs=1e-12)
            assert hi == pytest.approx(plus[x1, x2, p], abs=1e-12)


@pytest.mark.parametrize("N,H", SMALL)
def test_policy(N, H):
    # After T-1 passes, the greedy horse is optimal for the T-th pass of Algorithm 2
    game = LudoGame2Players(N, 6, H)
    solver = FastSolver2P(game)
    U, _ = game.backward_induction(7)
    table = solver.policy(solver.backward_induction(7))
    for s in U:
        if game.winner(s):
            continue
        own, other = (s[0], s[1]) if s[2] == 1 else (s[1], s[0])
        for die in range(1, 7):
            moves = game.actions(s, die)
            z = int(table[solver.index[own], solver.index[other], die - 1])
            if not moves:
                assert z == -1
                continue
            Q = {i: U[game.next_state(s, die, i)] for i in moves}
            best = max(Q.values()) if s[2] == 1 else min(Q.values())
            assert Q[z] == pytest.approx(best, abs=1e-12)  # ties may differ


# --------------------------------------------------------------- value of the game

def test_player_symmetry():
    # W(x1, x2, 2) = -W(x2, x1, 1), checked on the reference version
    game = LudoGame2Players(6, 6, 1)
    U, _ = game.backward_induction(30)
    for (x1, x2, p) in U:
        assert U[x1, x2, p] == pytest.approx(-U[x2, x1, 3 - p], abs=1e-12)


def test_certified_contains_exact_value():
    # Exact value of the greedy policies by a linear system, then check that they are optimal
    game = LudoGame2Players(12, 6, 1)
    solver = FastSolver2P(game)
    low, high, _ = solver.certified_backward_induction(eps=1e-10)
    table = solver.policy(low)
    S = [s for s in game.states() if not game.winner(s)]
    number = {s: i for i, s in enumerate(S)}
    A, rhs = np.eye(len(S)), np.zeros(len(S))
    for s, i in number.items():
        own, other = (s[0], s[1]) if s[2] == 1 else (s[1], s[0])
        for die in range(1, 7):
            z = int(table[solver.index[own], solver.index[other], die - 1])
            s_next = game.next_state(s, die, None if z < 0 else z)
            if game.winner(s_next):
                rhs[i] += (1 if game.winner(s_next) == 1 else -1) / 6
            else:
                A[i, number[s_next]] -= 1 / 6
    W = np.linalg.solve(A, rhs)
    exact = {s: W[i] for s, i in number.items()}
    for s in game.states():
        if game.winner(s):
            exact[s] = 1.0 if game.winner(s) == 1 else -1.0
    after, _ = game.backward_pass(exact)  # Bellman equation
    for s in S:
        assert after[s] == pytest.approx(exact[s], abs=1e-9)
        assert solver.value(low, s) == pytest.approx(exact[s], abs=1e-9)
        assert solver.value(high, s) == pytest.approx(exact[s], abs=1e-9)


def test_certified_is_monotone_and_contains_algorithm_2():
    solver = FastSolver2P(LudoGame2Players(12, 6, 2))
    bounds, middle = [], []
    solver.certified_backward_induction(eps=1e-8, history=bounds)
    solver.backward_induction(len(bounds), history=middle)
    low, high = np.array(bounds).T
    assert (np.diff(low) >= -1e-12).all() and (np.diff(high) <= 1e-12).all()
    assert (low <= np.array(middle) + 1e-12).all() and (np.array(middle) <= high + 1e-12).all()


def test_evaluate_and_simulate():
    solver = FastSolver2P(LudoGame2Players(12, 6, 2))
    low, high, _ = solver.certified_backward_induction(eps=1e-8)
    optimal = solver.policy(low)
    first = np.where(solver.next_index >= 0, 1, 0).argmax(axis=2)  # first legal horse
    first = np.where((solver.next_index >= 0).any(axis=2), first, -1)
    first = np.repeat(first[:, None, :], solver.C, axis=1).astype(np.int8)
    # optimal against optimal, and against the best answer: the value of the game
    for pair in [(optimal, optimal), (optimal, None), (None, optimal)]:
        assert solver.evaluate(*pair, eps=1e-8)[0] == pytest.approx(low[0, 0], abs=1e-6)
    # a weaker policy loses value, and simulations agree with the exact evaluation
    games = 40_000
    for pair in [(optimal, optimal), (first, optimal), (optimal, first), (RANDOM, optimal)]:
        exact = solver.evaluate(*pair, eps=1e-8)[0]
        winner, _ = solver.simulate(*pair, games=games, seed=1)
        assert (winner > 0).all()
        assert (winner == 1).mean() == pytest.approx((1 + exact) / 2, abs=4 * 0.5 / games**0.5)
    assert solver.evaluate(first, optimal)[0] < low[0, 0] < solver.evaluate(optimal, first)[0]


def test_action_values():
    game = LudoGame2Players(6, 6, 2)
    solver = FastSolver2P(game)
    v = solver.backward_induction(6)
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, solver.C - 1, (2, 300))
    die = rng.integers(1, 7, 300)
    Q = solver.action_values(v, a, b, die)
    for k in range(300):
        s = (solver.X[a[k]], solver.X[b[k]], 1)
        moves = game.actions(s, int(die[k]))
        for z in range(2):
            if z in moves:
                assert Q[k, z] == pytest.approx(solver.value(v, game.next_state(s, int(die[k]), z)))
            else:
                assert np.isnan(Q[k, z])
