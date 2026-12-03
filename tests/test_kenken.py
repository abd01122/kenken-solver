"""Tests for the puzzle model: cage arithmetic, row/column/cage rules, validation and JSON."""
import json
import os

import pytest

from src.backtracking import count_solutions, solve_backtracking
from src.kenken import (Cage, PuzzleError, check_values, find_puzzle_path, is_connected,
                        list_puzzle_names, load_puzzle_from_json, puzzle_from_dict,
                        puzzle_from_json_text, puzzle_to_dict, safe_file_name,
                        save_puzzle_to_json, validate_cage_definition, validate_puzzle_data)
from tests.helpers import (PUZZLE_DIR, SOLUTION_4, SOLUTION_6, UNSOLVABLE_4, cage, load,
                           make_puzzle, single)


def all_singles(size, solution):
    return [single(r, c, solution[r][c]) for r in range(size) for c in range(size)]


def messages(data, **kwargs):
    return " | ".join(validate_puzzle_data(data, **kwargs))


# ---------- cage arithmetic ----------

@pytest.mark.parametrize("values, operation, target, expected", [
    ([1, 2, 3], "+", 6, True),
    ([1, 2, 3], "+", 7, False),
    ([4, 4], "+", 8, True),
    ([5, 2], "-", 3, True),
    ([2, 5], "-", 3, True),
    ([2, 5], "-", 2, False),
    ([3, 3], "-", 0, True),
    ([2, 3, 4], "*", 24, True),
    ([2, 3, 4], "*", 12, False),
    ([1, 1], "*", 1, True),
    ([6, 3], "/", 2, True),
    ([3, 6], "/", 2, True),
    ([4, 2], "/", 2, True),
    ([5, 2], "/", 2, False),
    ([6, 4], "/", 1, False),
    ([3], "=", 3, True),
    ([3], "=", 4, False),
])
def test_check_values(values, operation, target, expected):
    assert check_values(values, operation, target) is expected


def test_cage_is_satisfied_uses_the_grid():
    grid = [[2, 3], [3, 2]]
    assert Cage([(0, 0), (0, 1)], "+", 5).is_satisfied(grid)
    assert not Cage([(0, 0), (0, 1)], "+", 6).is_satisfied(grid)
    assert Cage([(0, 0), (1, 0)], "-", 1).is_satisfied(grid)
    assert Cage([(0, 0), (0, 1)], "*", 6).is_satisfied(grid)


def test_incomplete_cage_counts_as_satisfied():
    grid = [[2, 0], [0, 0]]
    assert Cage([(0, 0), (0, 1)], "+", 99).is_satisfied(grid)


def test_single_cell_cage_ignores_the_operation_symbol():
    assert Cage([(0, 0)], "+", 3).operation == "="
    assert Cage([(0, 0)], None, 3).operation == "="
    assert Cage([(0, 0)], "=", 3).is_satisfied([[3]])
    assert not Cage([(0, 0)], "=", 3).is_satisfied([[2]])


@pytest.mark.parametrize("symbol, expected", [("x", "*"), ("X", "*"), ("×", "*"),
                                              ("÷", "/"), ("−", "-"), (" + ", "+")])
def test_operation_aliases_are_normalised(symbol, expected):
    assert Cage([(0, 0), (0, 1)], symbol, 3).operation == expected


def test_cage_label():
    assert Cage([(0, 0), (0, 1)], "+", 11).label() == "11+"
    assert Cage([(0, 0)], "=", 4).label() == "4"


# ---------- row, column and cage rules on a puzzle ----------

def test_solution_is_recognised_and_every_shipped_puzzle_has_one_solution(puzzle4, puzzle6):
    assert puzzle4.is_solution(SOLUTION_4)
    assert puzzle6.is_solution(SOLUTION_6)
    for name in ("4x4_easy", "6x6_medium", "9x9_hard"):
        assert count_solutions(load(name), limit=2, time_limit=60) == 1


def test_row_constraint(puzzle4):
    grid = [row[:] for row in SOLUTION_4]
    grid[0] = [2, 2, 3, 4]
    assert not puzzle4.is_solution(grid)
    puzzle4.grid = [[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4]
    assert not puzzle4.is_row_valid(0, 1, 2)
    assert puzzle4.is_row_valid(0, 1, 1)


def test_column_constraint(puzzle4):
    grid = [row[:] for row in SOLUTION_4]
    grid[1], grid[2] = grid[2], grid[1]
    assert not puzzle4.is_solution(grid)
    puzzle4.grid = [[2, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4]
    assert not puzzle4.is_col_valid(3, 0, 2)
    assert puzzle4.is_col_valid(3, 0, 1)


def test_cage_constraint(puzzle4):
    # rows and columns stay valid (a Latin square) but the cage targets are not met
    grid = [[1, 2, 3, 4], [2, 3, 4, 1], [3, 4, 1, 2], [4, 1, 2, 3]]
    assert not puzzle4.is_solution(grid)
    assert not all(cage_.is_satisfied(grid) for cage_ in puzzle4.cages)


def test_is_cage_possible_prunes_impossible_values(puzzle4):
    # cell (0,0) is in the cage "-1" together with (1,0)
    assert puzzle4.is_cage_possible(0, 0, 2)
    puzzle4.grid[1][0] = 3
    assert puzzle4.is_cage_possible(0, 0, 2)
    assert puzzle4.is_cage_possible(0, 0, 4)
    assert not puzzle4.is_cage_possible(0, 0, 1)


def test_candidate_values_respect_row_column_and_cage(puzzle4):
    puzzle4.grid[0][1] = 1
    puzzle4.grid[1][0] = 3
    values = puzzle4.candidate_values(0, 0)
    assert 1 not in values and 3 not in values
    assert all(puzzle4.is_consistent(0, 0, v) for v in values)
    assert values == [2, 4]


def test_is_solution_rejects_bad_shapes_and_empty_cells(puzzle4):
    assert not puzzle4.is_solution([[1, 2, 3], [2, 3, 1], [3, 1, 2]])
    assert not puzzle4.is_solution([[0] * 4 for _ in range(4)])
    assert not puzzle4.is_solved()
    puzzle4.grid = [row[:] for row in SOLUTION_4]
    assert puzzle4.is_solved()


def test_domains_contain_the_solution_values(puzzle6):
    for r in range(6):
        for c in range(6):
            assert SOLUTION_6[r][c] in puzzle6.domains[(r, c)]


def test_copy_is_independent(puzzle4):
    puzzle4.grid[0][0] = 2
    other = puzzle4.copy()
    other.grid[0][0] = 4
    other.constraint_checks = 99
    assert puzzle4.grid[0][0] == 2
    assert puzzle4.constraint_checks != 99
    assert other.cages[0] is not puzzle4.cages[0]
    other.reset()
    assert puzzle4.grid[0][0] == 2


def test_str_shows_empty_cells_as_dots(puzzle4):
    puzzle4.grid[0][0] = 2
    assert str(puzzle4).splitlines()[0] == "2 . . ."


def test_is_connected():
    assert is_connected([(0, 0), (0, 1), (1, 1)])
    assert is_connected([(2, 2)])
    assert not is_connected([(0, 0), (1, 1)])
    assert not is_connected([])


# ---------- the four operations and single cells in whole puzzles ----------

@pytest.mark.parametrize("operation, cells, target", [
    ("+", [(0, 0), (0, 1)], 3),
    ("-", [(0, 0), (0, 1)], 1),
    ("*", [(0, 0), (0, 1)], 2),
    ("/", [(0, 0), (0, 1)], 2),
])
def test_each_operation_works_in_a_solved_puzzle(operation, cells, target):
    n = 4
    solution = [[(r + c) % n + 1 for c in range(n)] for r in range(n)]
    cages = [cage(cells, operation, target)]
    cages += [single(r, c, solution[r][c]) for r in range(n) for c in range(n) if (r, c) not in cells]
    puzzle = make_puzzle(n, cages)
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()
    assert puzzle.grid[0][:2] in ([1, 2], [2, 1], [1, 3], [3, 1], [2, 3], [3, 2],
                                  [1, 4], [4, 1], [2, 4], [4, 2], [3, 4], [4, 3])


def test_all_single_cell_cages_force_the_grid():
    puzzle = make_puzzle(4, all_singles(4, SOLUTION_4))
    assert solve_backtracking(puzzle)
    assert puzzle.grid == SOLUTION_4


# ---------- validation of cage definitions ----------

@pytest.mark.parametrize("cells, operation, target, size, fragment", [
    ([], "+", 3, 4, "at least one cell"),
    ("nope", "+", 3, 4, "at least one cell"),
    ([(0, 0), (0, 4)], "+", 3, 4, "outside"),
    ([(-1, 0)], "=", 1, 4, "outside"),
    ([(0, 0), (0, 0)], "+", 3, 4, "more than once"),
    ([(0, "a")], "=", 1, 4, "pair of integers"),
    ([(0, 0, 1)], "=", 1, 4, "pair of integers"),
    ([(0, 0), (3, 3)], "+", 5, 4, "connected"),
    ([(0, 0), (0, 1), (0, 2)], "-", 1, 4, "exactly 2 cells"),
    ([(0, 0), (0, 1), (0, 2)], "/", 2, 4, "exactly 2 cells"),
    ([(0, 0), (0, 1)], "%", 3, 4, "operation"),
    ([(0, 0), (0, 1)], "=", 3, 4, "single cell"),
    ([(0, 0), (0, 1)], "+", 2.5, 4, "whole number"),
    ([(0, 0), (0, 1)], "+", "3", 4, "whole number"),
    ([(0, 0), (0, 1)], "+", True, 4, "whole number"),
])
def test_invalid_cage_definitions_are_reported(cells, operation, target, size, fragment):
    errors = validate_cage_definition(cells, operation, target, size, "Cage 1")
    assert errors, "expected an error"
    assert fragment in " ".join(errors)
    assert all(e.startswith("Cage 1") for e in errors)


@pytest.mark.parametrize("cells, operation, target, size", [
    ([(0, 0)], "=", 4, 4),
    ([(0, 0)], "+", 3, 4),
    ([(0, 0), (0, 1)], "+", 3, 4),
    ([(0, 0), (1, 0)], "-", 3, 4),
    ([(0, 0), (0, 1)], "*", 12, 4),
    ([(0, 0), (0, 1)], "/", 4, 4),
    ([(0, 0), (0, 1), (1, 1)], "+", 6, 4),
    ([(0, 0), (0, 1), (0, 2)], "*", 6, 4),
    ([(0, 0), (0, 1)], "x", 6, 4),
    ([(0, 0), (0, 1)], "÷", 2, 4),
])
def test_valid_cage_definitions_are_accepted(cells, operation, target, size):
    assert validate_cage_definition(cells, operation, target, size) == []


# ---------- validation of whole puzzles ----------

def test_shipped_puzzles_are_valid():
    for name in list_puzzle_names(PUZZLE_DIR):
        assert load_puzzle_from_json(os.path.join(PUZZLE_DIR, name + ".json")).validate() == []


def test_6x6_matches_the_course_example(puzzle6):
    targets = sorted((c.operation, c.target, len(c.cells)) for c in puzzle6.cages)
    assert len(puzzle6.cages) == 15
    assert ("+", 11, 2) in targets and ("*", 240, 4) in targets and ("/", 3, 2) in targets
    assert sum(len(c.cells) for c in puzzle6.cages) == 36


@pytest.mark.parametrize("size", [None, "4", 4.0, True, 1, 0, -4, 10, 100])
def test_invalid_grid_size(size):
    errors = validate_puzzle_data({"size": size, "cages": [single(0, 0, 1)]})
    assert errors and "size" in errors[0].lower()


@pytest.mark.parametrize("data", [None, [], "text", 5, {}, {"size": 4}, {"size": 4, "cages": []},
                                  {"size": 4, "cages": "x"}, {"cages": []}])
def test_malformed_puzzle_data(data):
    assert validate_puzzle_data(data)


def test_cage_that_is_not_an_object():
    assert "Cage 1" in messages({"size": 3, "cages": [5]})


def test_missing_cells_key():
    assert "at least one cell" in messages({"size": 3, "cages": [{"operation": "+", "target": 3}]})


def test_uncovered_cells_are_listed():
    data = {"size": 4, "cages": [cage([(0, 0), (0, 1)], "+", 3)]}
    text = messages(data)
    assert "14 cell(s) are not in any cage" in text
    assert "row 1, column 3" in text


def test_incomplete_puzzle_can_be_allowed_for_the_editor():
    data = {"size": 4, "cages": [cage([(0, 0), (0, 1)], "+", 3)]}
    assert messages(data, allow_incomplete=True) == ""


def test_overlapping_cages_are_reported():
    data = {"size": 3, "cages": [cage([(0, 0), (0, 1)], "+", 3), cage([(0, 1), (0, 2)], "+", 5)]}
    assert "used by cage 1 and cage 2" in messages(data)


def test_several_errors_are_reported_together():
    data = {"size": 3, "cages": [cage([(0, 0), (0, 1)], "+", 99), cage([(1, 0), (2, 2)], "+", 3)]}
    assert len(validate_puzzle_data(data)) >= 2


def test_puzzle_from_dict_raises_with_all_messages():
    # any integer target is fine; an invalid (non-integer) target format is not
    with pytest.raises(PuzzleError) as info:
        puzzle_from_dict({"size": 4, "cages": [cage([(0, 0), (0, 1)], "+", "99x")]})
    assert info.value.errors and "whole number" in str(info.value)


def test_single_cell_cage_may_leave_out_the_operation():
    cages = [{"cells": [[r, c]], "target": SOLUTION_4[r][c]} for r in range(4) for c in range(4)]
    puzzle = puzzle_from_dict({"size": 4, "cages": cages})
    assert all(c.operation == "=" for c in puzzle.cages)
    assert solve_backtracking(puzzle) and puzzle.grid == SOLUTION_4


def test_impossible_but_well_formed_puzzle_is_valid_and_unsolvable(unsolvable4):
    assert unsolvable4.validate() == []
    assert not solve_backtracking(unsolvable4)


def test_every_supported_size_is_accepted():
    for size in (4, 6, 9):
        solution = [[(r + c) % size + 1 for c in range(size)] for r in range(size)]
        assert make_puzzle(size, all_singles(size, solution)).size == size


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 8, 10, 0, -4, 100])
def test_unsupported_sizes_are_rejected(size):
    solution = [[(r + c) % size + 1 for c in range(size)] for r in range(size)] if size > 0 else [[1]]
    with pytest.raises(PuzzleError):
        make_puzzle(size, all_singles(size, solution) if size > 0 else [single(0, 0, 1)])


# ---------- JSON loading and saving ----------

def test_round_trip_keeps_the_puzzle(tmp_path, puzzle6):
    path = tmp_path / "copy.json"
    save_puzzle_to_json(puzzle6, str(path), name="copy")
    again = load_puzzle_from_json(str(path))
    assert puzzle_to_dict(again) == puzzle_to_dict(puzzle6)
    assert json.loads(path.read_text())["name"] == "copy"


def test_custom_puzzle_can_be_saved_loaded_and_solved(tmp_path):
    data = {"size": 4, "cages": all_singles(4, SOLUTION_4)}
    path = save_puzzle_to_json(data, str(tmp_path / "sub" / "mine.json"), name="mine")
    puzzle = load_puzzle_from_json(path)
    assert solve_backtracking(puzzle)
    assert puzzle.grid == SOLUTION_4


def test_saving_an_invalid_puzzle_is_refused(tmp_path):
    path = tmp_path / "bad.json"
    with pytest.raises(PuzzleError):
        save_puzzle_to_json({"size": 3, "cages": [cage([(0, 0), (0, 1)], "+", 3)]}, str(path))
    assert not path.exists()


def test_json_text_loading_reports_problems():
    with pytest.raises(PuzzleError, match="not valid JSON"):
        puzzle_from_json_text("{not json")
    with pytest.raises(PuzzleError):
        puzzle_from_json_text("[]")
    with pytest.raises(PuzzleError) as info:
        puzzle_from_json_text(json.dumps({"size": 4, "cages": [cage([(0, 0), (0, 5)], "+", 3)]}))
    assert any("counted from 0" in e for e in info.value.errors)


def test_loading_a_missing_file_or_folder_gives_a_clear_error(tmp_path):
    with pytest.raises(PuzzleError, match="not found"):
        load_puzzle_from_json(str(tmp_path / "missing.json"))
    with pytest.raises(PuzzleError, match="Could not read"):
        load_puzzle_from_json(str(tmp_path))


def test_loading_a_binary_file_gives_a_clear_error(tmp_path):
    path = tmp_path / "binary.json"
    path.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(PuzzleError, match="Could not read"):
        load_puzzle_from_json(str(path))


def test_file_helpers(tmp_path):
    assert safe_file_name("  My puzzle #1! ") == "My_puzzle_1"
    assert safe_file_name("../../etc/passwd") == "etc_passwd"
    assert safe_file_name("???") == ""
    assert safe_file_name("x" * 200) == "x" * 60
    assert list_puzzle_names(str(tmp_path / "nothing")) == []
    (tmp_path / "b.json").write_text("{}")
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "c.txt").write_text("")
    assert list_puzzle_names(str(tmp_path)) == ["a", "b"]
    assert find_puzzle_path("4x4_easy").endswith("4x4_easy.json")
    assert find_puzzle_path(os.path.join(PUZZLE_DIR, "6x6_medium.json")).endswith("6x6_medium.json")
    with pytest.raises(PuzzleError):
        find_puzzle_path("no_such_puzzle")


def test_unsolvable_fixture_has_no_solution(unsolvable4):
    assert count_solutions(unsolvable4, limit=2) == 0
    assert UNSOLVABLE_4["size"] == 4
