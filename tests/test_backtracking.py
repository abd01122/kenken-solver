import os
from src.kenken import load_puzzle_from_json
from src.backtracking import solve_backtracking

PUZZLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles")


def load(name):
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name))


def test_backtracking_4x4():
    puzzle = load("4x4_easy.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()


def test_backtracking_6x6():
    puzzle = load("6x6_medium.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()
    assert puzzle.grid[0] == [5, 6, 3, 4, 1, 2]
    assert puzzle.grid[5] == [1, 2, 5, 6, 3, 4]


def test_backtracking_9x9():
    puzzle = load("9x9_hard.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()
