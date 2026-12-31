"""One-player Ludo: Markov decision process and backward sweep (Part 1)."""

import numpy as np

from ludo_game import BASE, LudoGame


class LudoGame1Player(LudoGame):
    """
    Ludo Game class for 1 Player. A state is the position vector x (sorted tuple).
    The movement rules are in LudoGame.
    """

    def __init__(self, track_length=58, num_horses=4):
        super().__init__(track_length, num_horses)

    def initial_state(self):
        # s0 = (0, ..., 0): all horses in the base
        return (BASE,) * self.H

    def states(self):
        # x in {0, ..., L}^H, sorted (horses are interchangeable)
        return self.position_vectors()

    def actions(self, state, die):
        # A(x, d)
        return self.legal_horses(state, die)

    def print_possible_actions(self, state, die):
        for i in range(self.H):
            if i in self.actions(state, die):
                print(f"It is possible to move horse in position {state[i]}")

    def next_state(self, state, die, action):
        # f(x, d, z)
        return self.move(state, die, action)

    def is_terminal(self, state):
        # x = (L, ..., L), i.e. s in S_T
        return all(position == self.L for position in state)

    def solve(self):
        """Backward sweep for the one-player game"""
        # W(x): value before rolling, one entry per position vector x (sorted tuple)
        W = {}
        # Terminal condition: W(L, ..., L) = 0
        W[(self.L,) * self.H] = 0.0

        def pi(state, die):
            # pi(x, d) = argmax_{z in A(x, d)} W(f(x, d, z))
            moves = self.actions(state, die)  # A(x, d): only legal horses
            if not moves:  # A(x, d) = {0}: pass, no horse to move
                return None
            values = [W[self.next_state(state, die, horse)] for horse in moves]
            return moves[int(np.argmax(values))]

        # foreach x != (L, ..., L), in decreasing order of sum_i x^i
        for x in reversed(self.states()):
            if self.is_terminal(x):
                continue
            k = 0
            Sigma = 0
            for die in range(1,7):
                if self.actions(x, die) == []:  # A(x, d) = {0}: pass, counted in k(x)
                    k += 1
                else:
                    Sigma += W[self.next_state(x, die, pi(x, die))]
            # Lemma 1: W(x) = (-1 + Sigma/6) / (1 - k(x)/6), with k(x) <= 5 so no division by 0
            W[x] = (-1 + Sigma/6)/(1 - k/6)

        return W, pi


if __name__=='__main__':
    game = LudoGame1Player(10, 2)
    print(game.initial_state())
    print(game.states())
    game.print_possible_actions((6, 9), 3)