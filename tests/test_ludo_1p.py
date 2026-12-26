"""Tests for the one-player game"""

import pytest
from ludo_1p import LudoGame1Player

def test_pdf_example():
    # Example of section 1.3: one horse, W(L-1) = W(L-2) = -6
    W, pi = LudoGame1Player(10, 1).solve()
    assert W[(9,)] == pytest.approx(-6)
    assert W[(8,)] == pytest.approx(-6)


def test_rules():
    game = LudoGame1Player(10, 2)
    assert game.actions((0, 0), 5) == []          # leave the base only with a 6
    assert game.actions((0, 0), 6) == [0, 1]
    assert game.actions((6, 9), 3) == [0]          # exact roll needed to reach L
    assert game.next_state((6, 9), 3, 0) == (9, 9)
    assert game.next_state((0, 5), 6, 0) == (1, 5)


def test_lemma_1():
    # k(x) <= 5 for every non-terminal x: at least one roll gives a legal move
    game = LudoGame1Player(10, 3)
    for x in game.states():
        if not game.is_terminal(x):
            k = sum(game.actions(x, die) == [] for die in range(1, 7))
            assert k <= 5
