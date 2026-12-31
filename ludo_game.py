"""Rules shared by every part: movement of one player's horses."""

from abc import ABC, abstractmethod
from itertools import combinations_with_replacement

BASE = 0


class LudoGame(ABC):
    """
    Base class of the game of every part. It contains the movement rules, on the
    position vector x of ONE player, and the methods that every part has to define
    on its own state.
    The die is not part of the state: it is passed to the methods.
    Horses of one player are interchangeable, so sorting removes duplicates.
    """

    def __init__(self, L, num_horses):
        self.L = L              # position of the end
        self.H = num_horses

    # ---- common rules, on ONE position vector x (sorted tuple)

    def destination(self, position, die):
        # f(x, d, z)^z, or None if horse z cannot move (z not in A(x, d))
        if position == BASE:
            return 1 if die == 6 else None  # enter the board only with a 6
        destination = position + die
        return destination if destination <= self.L else None  # exact roll needed to reach L

    def legal_horses(self, x, die):
        # A(x, d): horses i with (x^i = 0 and d = 6) or (1 <= x^i <= L-1 and x^i + d <= L)
        return [i for i in range(self.H) if self.destination(x[i], die)]

    def move(self, x, die, z):
        # f(x, d, z): only horse z changes
        new = list(x)
        new[z] = self.destination(x[z], die)
        return tuple(sorted(new))

    def position_vectors(self):
        # x in {0, ..., L}^H, sorted (horses are interchangeable)
        return list(combinations_with_replacement(range(self.L + 1), self.H))

    # ---- contract: every part defines these on its own state

    @abstractmethod
    def initial_state(self): ...

    @abstractmethod
    def states(self): ...

    @abstractmethod
    def actions(self, state, die): ...

    @abstractmethod
    def next_state(self, state, die, action): ...

    @abstractmethod
    def is_terminal(self, state): ...
