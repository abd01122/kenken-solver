"""Custom puzzles must be ordinary puzzles: same classes, same solvers, every grid size."""
import json

import pytest

from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.kenken import (KenKenPuzzle, load_puzzle_from_json, puzzle_from_dict, puzzle_from_json_text,
                        puzzle_to_dict, save_puzzle_to_json)
from src.memetic import solve_memetic
from src.metrics import run_with_metrics
from tests.helpers import cage, generate_puzzle, load, single


def custom_4x4():
    return {"size": 4, "cages": [cage([(0, 0), (0, 1)], "+", 3), cage([(0, 2), (0, 3)], "+", 7),
                                 cage([(1, 0), (1, 1)], "*", 6), cage([(1, 2), (1, 3)], "+", 5),
                                 cage([(2, 0), (2, 1)], "-", 1), cage([(2, 2), (2, 3)], "*", 2),
                                 cage([(3, 0), (3, 1)], "+", 5), cage([(3, 2), (3, 3)], "+", 5)]}


def test_custom_puzzle_uses_the_same_classes_as_predefined_ones(puzzle4):
    custom = puzzle_from_dict(custom_4x4())
    assert type(custom) is type(puzzle4) is KenKenPuzzle
    assert type(custom.cages[0]) is type(puzzle4.cages[0])
    assert set(vars(custom)) == set(vars(puzzle4))
    assert custom.cell_to_cage[(0, 1)] is custom.cages[0]


@pytest.mark.parametrize("name", ["4x4_easy", "6x6_medium", "9x9_hard"])
def test_predefined_puzzle_rebuilt_from_a_dict_is_identical(name):
    original = load(name)
    rebuilt = puzzle_from_dict(json.loads(json.dumps(puzzle_to_dict(original))))
    assert puzzle_to_dict(rebuilt) == puzzle_to_dict(original)
    assert solve_backtracking(rebuilt) and solve_backtracking(original)
    assert rebuilt.grid == original.grid


def test_all_three_algorithms_solve_a_custom_puzzle():
    # this puzzle has more than one solution, so each algorithm may return a different valid grid
    puzzle = puzzle_from_dict(custom_4x4())
    bt = run_with_metrics("Backtracking", solve_backtracking, puzzle)
    ga = run_with_metrics("GA", solve_ga, puzzle, seed=0, pop_size=50, generations=100)
    ma = run_with_metrics("Memetic", solve_memetic, puzzle, seed=0, pop_size=20, generations=50)
    for result in (bt, ga, ma):
        assert result.solved, result.algorithm
        assert puzzle.is_solution(result.solution), result.algorithm
    assert all(v == 0 for row in puzzle.grid for v in row), "the original puzzle must stay untouched"


@pytest.mark.parametrize("size", (4, 6, 9))
def test_custom_puzzles_of_every_size_are_valid_and_solvable_by_backtracking(size):
    puzzle, planted = generate_puzzle(size, seed=size)
    assert puzzle.size == size and puzzle.validate() == []
    rebuilt = puzzle_from_dict(puzzle_to_dict(puzzle))
    assert solve_backtracking(rebuilt, time_limit=30)
    assert rebuilt.is_solved()


@pytest.mark.parametrize("size", (4, 6, 9))
def test_genetic_algorithms_accept_custom_puzzles_of_every_size(size):
    # success is not guaranteed for a heuristic, so only the structure of the answer is checked
    puzzle, _ = generate_puzzle(size, seed=size)
    for solver, kwargs in ((solve_ga, dict(pop_size=20)), (solve_memetic, dict(pop_size=8))):
        best, fitness, history = solver(puzzle, seed=0, generations=10 ** 6, max_evaluations=600, **kwargs)
        assert len(best) == size and all(sorted(row) == list(range(1, size + 1)) for row in best)
        assert (fitness == 1.0) == puzzle.is_solution(best)


@pytest.mark.parametrize("size", [4, 6, 9])
def test_save_and_load_keeps_custom_puzzles_of_different_sizes(tmp_path, size):
    puzzle, _ = generate_puzzle(size, seed=1)
    path = save_puzzle_to_json(puzzle, str(tmp_path / ("p%d.json" % size)), name="size%d" % size)
    loaded = load_puzzle_from_json(path)
    assert loaded.size == size
    assert puzzle_to_dict(loaded) == puzzle_to_dict(puzzle)
    assert json.loads(open(path).read())["name"] == "size%d" % size


def test_saved_file_can_be_edited_by_hand_and_is_checked_again_on_load(tmp_path):
    path = save_puzzle_to_json(custom_4x4(), str(tmp_path / "hand.json"))
    data = json.loads(open(path).read())
    data["cages"][0]["cells"][0] = [0, 7]
    (tmp_path / "hand.json").write_text(json.dumps(data))
    with pytest.raises(Exception) as info:
        load_puzzle_from_json(path)
    assert "outside" in str(info.value)


def test_puzzle_text_with_a_missing_cell_and_a_duplicate_cell_lists_both_problems():
    data = custom_4x4()
    data["cages"].append(cage([(2, 1)], "=", 1))   # duplicate cell (2,1)
    text = json.dumps(data)
    with pytest.raises(Exception) as info:
        puzzle_from_json_text(text)
    assert "used by cage" in str(info.value)
    data["cages"].pop()                            # remove duplicate
    data["cages"].pop()                            # drop a cage -> a cell is left uncovered
    with pytest.raises(Exception) as info:
        puzzle_from_json_text(json.dumps(data))
    assert "not in any cage" in str(info.value)
