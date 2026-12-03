import pytest

from tests.helpers import UNSOLVABLE_4, load
from src.kenken import puzzle_from_dict, puzzle_to_dict


@pytest.fixture
def puzzle4():
    return load("4x4_easy")


@pytest.fixture
def puzzle6():
    return load("6x6_medium")


@pytest.fixture
def puzzle9():
    return load("9x9_hard")


@pytest.fixture
def unsolvable4():
    return puzzle_from_dict(UNSOLVABLE_4)


@pytest.fixture
def unsolvable6():
    """The 6x6 example with the first cage changed from 11+ to 10+. Every cage is possible on
    its own, but the whole puzzle has no solution (checked by backtracking in the tests)."""
    data = puzzle_to_dict(load("6x6_medium"))
    data["cages"][0]["target"] = 10
    return puzzle_from_dict(data)
