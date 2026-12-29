"""
Two-player Ludo: zero-sum stochastic game (Part 2).

Solvers (algorithm numbers of the report):

  LudoGame2Players.backward_induction         Algorithm 2 in pure Python, line by line.
                                              Reference, only for very small boards
  FastSolver2P.backward_induction             Algorithm 2 with NumPy
  FastSolver2P.certified_backward_induction   Algorithm 3 with NumPy. Main method
  FastSolver2P.discounted_value_iteration     discounted game with NumPy. Comparison only

LudoGame2Players also contains the rules, and FastSolver2P the tools to extract,
evaluate and simulate policies.

Rules (same movement as Part 1): enter with a 6, exact roll to reach the end,
a 6 gives an extra roll (even after a pass), landing on an opponent horse on the
shared track sends it back to the base, no blockades and no safe squares.
"""

import numpy as np

from ludo_1p import BASE, LudoGame1Player

RANDOM = "random"  # policy that moves a uniformly random legal horse


class LudoGame2Players:
    """
    Rules of the two-player game, and Algorithm 2 in pure Python.
    A state is (x1, x2, p): the sorted positions of both players and the player to move.
    As in Part 1, the die is not part of it.
    """

    def __init__(self, N=52, lane=6, num_horses=2):
        if N < 2 or N % 2:
            raise ValueError("N must be even: the starting squares are N/2 apart")
        if lane < 6:
            raise ValueError("lane must be >= 6 (assumption of Lemma 2)")
        self.N = N              # squares of the shared track
        self.lane = lane        # l: private lane + end
        self.L = N + lane       # position of the end
        self.H = num_horses
        self.one_player = LudoGame1Player(self.L, num_horses)  # movement rules
        self.home = (self.L,) * num_horses

    def initial_state(self):
        # all horses in the base, Player I rolls first
        return (BASE,) * self.H, (BASE,) * self.H, 1

    def states(self):
        # every (x1, x2, p) except (L, L, p), which cannot be reached
        X = self.one_player.states()
        return [(x1, x2, p) for x1 in X for x2 in X for p in (1, 2)
                if not (x1 == self.home and x2 == self.home)]

    def winner(self, state):
        # 1 or 2 if that player has all horses at the end, otherwise 0
        x1, x2, _ = state
        return 1 if x1 == self.home else 2 if x2 == self.home else 0

    def actions(self, state, die):
        # A(x1, x2, p, d): horses that player p can move ([] means pass)
        return self.one_player.actions(state[state[2] - 1], die)

    def capture(self, u, opponent):
        # opponent horses on the same square as a horse landing on u return to the base
        if not 1 <= u <= self.N:
            return opponent
        return tuple(sorted(BASE if 1 <= v <= self.N and abs(u - v) == self.N // 2 else v
                            for v in opponent))

    def next_state(self, state, die, action):
        # f(x1, x2, p, d, z) and nu(p, d); action None is a pass
        x = [state[0], state[1]]
        p = state[2]
        q = 3 - p
        if action is not None:
            u = self.one_player._destination(x[p - 1][action], die)
            x[p - 1] = self.one_player.next_state(x[p - 1], die, action)
            x[q - 1] = self.capture(u, x[q - 1])
        return x[0], x[1], (p if die == 6 else q)

    def backward_induction(self, T, unfinished=0.0):
        """
        Algorithm 2, line by line. Returns U = W_0^(T) and the policy of the last pass,
        i.e. the optimal decisions when exactly T rolls are left. Values are Player I's.
        unfinished: payoff of a game not finished after T rolls. It is 0 in Algorithm 2;
        -1 and +1 give the bounds U^- and U^+ of Algorithm 3.
        """
        U = {s: {0: unfinished, 1: 1.0, 2: -1.0}[self.winner(s)] for s in self.states()}
        policy = {}
        for _ in range(T):
            U, policy = self.backward_pass(U)
        return U, policy

    def backward_pass(self, U):
        """Lines 3 to 15 of Algorithm 2, i.e. the operator T: returns U_new and its policy."""
        U_new = dict(U)
        policy = {}
        for s in U:
            if self.winner(s):
                continue
            Sigma = 0.0
            for die in range(1, 7):
                Q = {z: U[self.next_state(s, die, z)] for z in self.actions(s, die) or [None]}
                best = max(Q, key=Q.get) if s[2] == 1 else min(Q, key=Q.get)
                policy[s, die] = best
                Sigma += Q[best]
            U_new[s] = Sigma / 6
        return U_new, policy


class FastSolver2P:
    """
    The three NumPy solvers. They share _pass, which updates every state once, and
    differ in the initial values, the discount and the stopping rule:

      backward_induction            one run from 0, stops after T passes
      certified_backward_induction  two runs from -1 and +1, stop when they are eps apart
      discounted_value_iteration    one run from 0 with gamma < 1, stops when a pass
                                    changes no value by eps or more

    Position vectors are numbered 0, ..., C-1 (order of LudoGame1Player.states), so
    0 is the base and C-1 the end. Values are stored from the side of the player to
    move: v[a, b] has the player to move at a and the opponent at b.

    The board is symmetric (starting squares N/2 apart), so W(x1, x2, 2) = -W(x2, x1, 1)
    and one array is enough for both players. This fails when the players are not
    treated alike (certified_backward_induction, evaluate): then there is one array per player to move.

    Terminal entries hold +-1/gamma: the factor gamma of the update turns them into the
    reward +-1 of the discounted game. For gamma = 1 they are the terminal payoffs of Algorithm 2.
    """

    def __init__(self, game, dtype=np.float64):
        self.game = game
        self.dtype = dtype
        self.X = game.one_player.states()
        self.index = {x: i for i, x in enumerate(self.X)}
        self.C = len(self.X)

        # captured[u, b]: opponent's index after a horse lands on u (0: nothing happens)
        self.captured = np.tile(np.arange(self.C, dtype=np.int32), (game.L + 1, 1))
        self.hit = [None] * (game.L + 1)  # (b with a captured horse, new b)
        for u in range(1, game.N + 1):
            self.captured[u] = [self.index[game.capture(u, x)] for x in self.X]
            before = np.flatnonzero(self.captured[u] != np.arange(self.C))
            self.hit[u] = (before, self.captured[u][before])

        # moves[a][d-1]: list of (horse z, new index a', square u). -1 in the arrays: illegal
        self.next_index = np.full((self.C, 6, game.H), -1, dtype=np.int32)
        self.landing = np.zeros((self.C, 6, game.H), dtype=np.int32)
        self.moves = []
        for a, x in enumerate(self.X):
            row = []
            for die in range(1, 7):
                legal = []
                for z in game.one_player.actions(x, die):
                    a_next = self.index[game.one_player.next_state(x, die, z)]
                    u = game.one_player._destination(x[z], die)
                    self.next_index[a, die - 1, z] = a_next
                    self.landing[a, die - 1, z] = u
                    legal.append((z, a_next, u))
                row.append(legal)
            self.moves.append(row)

    # ------------------------------------------ one pass, shared by the three solvers

    def _start(self, unfinished, gamma=1.0):
        # v for the player to move, whose payoff in an unfinished game is `unfinished`
        v = np.full((self.C, self.C), unfinished, dtype=self.dtype)
        v[:, -1] = -1 / gamma
        v[-1, :] = 1 / gamma
        return v

    def _other_side(self, v):
        # g[a, b] = -v[b, a]: value for a player at a when the opponent (at b) moves.
        # Copied by blocks, faster than -v.T for large arrays
        g = np.empty_like(v)
        B = 256
        for i in range(0, self.C, B):
            for j in range(0, self.C, B):
                np.negative(v[j:j + B, i:i + B].T, out=g[i:i + B, j:j + B])
        return g

    def _rows(self, cont, a, die, work):
        # For each legal horse z: (z, values after moving z, for every b)
        for z, a_next, u in self.moves[a][die - 1]:
            row = cont[a_next]
            if self.hit[u] is not None:
                before, after = self.hit[u]
                work[:] = row
                work[before] = row[after]
                row = work
            yield z, row

    def _pass(self, v, g, gamma=1.0, policy=None):
        """
        One pass over the states, in place; returns ||v_new - v||.
        A move always increases the index a, so when row a is replaced it has only
        been read by smaller indices: every update uses old values, as in Algorithm 2.
        policy: decisions to follow; None takes the best move, "random" a uniform legal horse.
        """
        total, best, work = (np.empty(self.C, dtype=self.dtype) for _ in range(3))
        delta = 0.0
        for a in range(self.C - 1):
            total[:] = 0
            for die in range(1, 7):
                cont = v if die == 6 else g  # a 6 keeps the turn
                moves = self.moves[a][die - 1]
                if not moves:
                    total += cont[a]
                    continue
                for n, (z, row) in enumerate(self._rows(cont, a, die, work)):
                    if n == 0:
                        best[:] = row
                    elif policy is None:
                        np.maximum(best, row, out=best)
                    elif policy is RANDOM:
                        best += row
                    else:
                        np.copyto(best, row, where=policy[a, :, die - 1] == z)
                if policy is RANDOM:
                    best /= len(moves)
                total += best
            total *= gamma / 6
            total[-1] = v[a, -1]  # the opponent has already won
            delta = max(delta, float(np.abs(total - v[a]).max()))
            v[a] = total
        return delta

    # ------------------------------------------------------------- the three solvers

    def backward_induction(self, T, history=None):
        """Algorithm 2 with T rolls. history: list that receives W_0^(k)(0, 0, 1)."""
        v = self._start(0.0)
        for _ in range(T):
            self._pass(v, self._other_side(v))
            if history is not None:
                history.append(float(v[0, 0]))
        return v

    def certified_backward_induction(self, eps=1e-6, max_rolls=100_000, history=None):
        """
        Algorithm 3: bounds on the value W* of the game without horizon.
        high: unfinished games are won by the player to move at the evaluated state,
        low: they are lost. Both runs are the two halves of a single one, because
        exchanging the players exchanges the bounds. Stops when max(high - low) <= eps.
        Returns low, high and the number of rolls. history receives (low, high) at s0.
        """
        high, low = self._start(1.0), self._start(-1.0)
        rolls, gap = 0, 2.0
        while gap > eps and rolls < max_rolls:
            g_high, g_low = self._other_side(low), self._other_side(high)
            self._pass(high, g_high)
            self._pass(low, g_low)
            del g_high, g_low
            rolls += 1
            gap = max(float((h - l).max()) for h, l in zip(high, low))
            if history is not None:
                history.append((float(low[0, 0]), float(high[0, 0])))
        return low, high, rolls

    def discounted_value_iteration(self, gamma, K=100_000, eps=1e-10):
        """
        Value iteration for the discounted game (0 < gamma < 1), for comparison only.
        Returns v, the number of passes and the last change ||U_{k+1} - U_k||.
        """
        v = self._start(0.0, gamma)
        delta, passes = np.inf, 0
        for passes in range(1, K + 1):
            delta = self._pass(v, self._other_side(v), gamma)
            if delta < eps:
                break
        return v, passes, delta

    # ---------------------------------------------------------------- policies

    def policy(self, v):
        """
        Best horse for the values v: policy[a, b, d-1], -1 for a pass. The same table
        serves both players. Ties go to the first horse, as in Part 1.
        """
        policy = np.full((self.C, self.C, 6), -1, dtype=np.int8)
        g = self._other_side(v)
        best, work = np.empty(self.C, self.dtype), np.empty(self.C, self.dtype)
        for a in range(self.C - 1):
            for die in range(1, 7):
                for n, (z, row) in enumerate(self._rows(v if die == 6 else g, a, die, work)):
                    better = np.ones(self.C, bool) if n == 0 else row > best
                    best[better] = row[better]
                    policy[a, better, die - 1] = z
        policy[:, -1] = -1  # game over
        return policy

    def evaluate(self, policy1=None, policy2=None, eps=1e-6, max_rolls=100_000):
        """
        Value (Player I's side) when the players follow the given policies from the
        initial state; None is a player who answers optimally. Returns bounds (low, high).
        """
        policies = (policy1, policy2)
        # runs[k][p]: values for player p to move; unfinished games pay +1 (k=0), -1 (k=1) to I
        runs = [[self._start(s), self._start(-s)] for s in (1.0, -1.0)]
        for _ in range(max_rolls):
            for run in runs:
                g = [self._other_side(run[1]), self._other_side(run[0])]
                for p in (0, 1):
                    self._pass(run[p], g[p], policy=policies[p])
            if max(float(np.abs(runs[0][p] - runs[1][p]).max()) for p in (0, 1)) <= eps:
                break
        return float(runs[1][0][0, 0]), float(runs[0][0][0, 0])

    def action_values(self, v, a, b, die):
        """
        Q[k, z]: value for the player to move at (a[k], b[k]) with roll die[k] of moving
        horse z, then playing the values v. nan if horse z cannot move.
        """
        a, b, d = (np.asarray(i)[:, None] for i in (a, b, np.asarray(die) - 1))
        z = np.arange(self.game.H)[None, :]
        a_next = self.next_index[a, d, z]
        b_next = self.captured[self.landing[a, d, z], b]
        Q = np.where(d == 5, v[a_next, b_next], -v[b_next, a_next])
        return np.where(a_next >= 0, Q, np.nan)

    def simulate(self, policy1, policy2, games, seed, max_rolls=100_000, record=None):
        """
        Play games from the initial state. Returns the winner (1, 2, or 0 if the game
        is not finished after max_rolls) and the number of rolls of each game.
        record: list that receives the arrays (a, b, die) of every roll with a legal move.
        """
        rng = np.random.default_rng(seed)
        policies = (policy1, policy2)
        x = np.zeros((games, 2), dtype=np.int64)
        player = np.zeros(games, dtype=np.int64)
        winner, rolls = np.zeros(games, dtype=np.int64), np.full(games, max_rolls)
        active = np.arange(games)
        for t in range(1, max_rolls + 1):
            die = rng.integers(0, 6, size=len(active))  # d - 1
            turn = player[active]
            for p in (0, 1):
                who, d = active[turn == p], die[turn == p]
                a, b = x[who, p], x[who, 1 - p]
                if policies[p] is RANDOM:
                    legal = self.next_index[a, d] >= 0
                    pick = 1 + rng.integers(0, np.maximum(legal.sum(axis=1), 1))
                    z = (legal.cumsum(axis=1) == pick[:, None]).argmax(axis=1)
                    z = np.where(legal.any(axis=1), z, -1)
                else:
                    z = policies[p][a, b, d].astype(np.int64)
                move = z >= 0
                who, a, b, d, z = who[move], a[move], b[move], d[move], z[move]
                if record is not None:
                    record.append((a, b, d + 1))
                x[who, p] = self.next_index[a, d, z]
                x[who, 1 - p] = self.captured[self.landing[a, d, z], b]
            player[active] = np.where(die == 5, turn, 1 - turn)
            won = x[active, turn] == self.C - 1
            winner[active[won]] = turn[won] + 1
            rolls[active[won]] = t
            active = active[~won]
            if not len(active):
                break
        return winner, rolls

    def value(self, v, state):
        """W(x1, x2, p) for Player I, from an array stored for the player to move."""
        x1, x2, p = state
        a, b = self.index[tuple(sorted(x1))], self.index[tuple(sorted(x2))]
        return float(v[a, b]) if p == 1 else -float(v[b, a])
