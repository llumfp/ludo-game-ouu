"""Tests for the base class shared by every part"""

import pytest

from ludo_1p import LudoGame1Player
from ludo_2p import LudoGame2Players
from ludo_game import LudoGame


def test_contract():
    with pytest.raises(TypeError):
        LudoGame(10, 2)                    # abstract: cannot be created
    assert isinstance(LudoGame1Player(10, 2), LudoGame)
    assert isinstance(LudoGame2Players(12, 6, 2), LudoGame)
