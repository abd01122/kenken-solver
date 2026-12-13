"""Tests merged from test_kenken.py, test_backtracking.py, test_independent_checks.py, test_target_unrestricted.py, test_custom_puzzles.py.

- Tests for the puzzle model: cage arithmetic, row/column/cage rules, validation and JSON.
- Checks that do not trust the solver code: brute force over all Latin squares and a separate cage rule.
- Cage targets are any integer; structural validity is separate from solvability.
- Custom puzzles must be ordinary puzzles: same classes, same solvers, every grid size.
"""

import itertools
import json
import os
import pytest
import random
from src.backtracking import count_solutions, solve_backtracking
from src.backtracking import solve_backtracking
from src.genetic import compute_fitness, random_individual
from src.genetic import solve_ga
from src.kenken import (Cage, PuzzleError, check_values, find_puzzle_path, is_connected,
                        list_puzzle_names, load_puzzle_from_json, puzzle_from_dict,
                        puzzle_from_json_text, puzzle_to_dict, safe_file_name,
                        save_puzzle_to_json, validate_cage_definition, validate_puzzle_data)
from src.kenken import (KenKenPuzzle, load_puzzle_from_json, puzzle_from_dict, puzzle_from_json_text,
                        puzzle_to_dict, save_puzzle_to_json)
from src.kenken import (PuzzleError, load_puzzle_from_json, puzzle_from_dict,
                        puzzle_from_json_text, puzzle_to_dict, save_puzzle_to_json,
                        validate_cage_definition, validate_puzzle_data)
from src.kenken import load_puzzle_from_json
from src.memetic import solve_memetic
from src.metrics import run_with_metrics
from tests.helpers import (PUZZLE_DIR, SOLUTION_4, SOLUTION_6, UNSOLVABLE_4, cage, load,
                           make_puzzle, single)
from tests.helpers import SOLUTION_4, SOLUTION_6, cage, generate_puzzle, make_puzzle
from tests.helpers import cage, generate_puzzle, load, single
from tests.helpers import cage, load, single


# ---- from test_kenken.py ----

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


# ---- from test_backtracking.py ----

PUZZLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles")


def load_bt_file(name):
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name))


def test_backtracking_4x4():
    puzzle = load_bt_file("4x4_easy.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()


def test_backtracking_6x6():
    puzzle = load_bt_file("6x6_medium.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()
    assert puzzle.grid[0] == [5, 6, 3, 4, 1, 2]
    assert puzzle.grid[5] == [1, 2, 5, 6, 3, 4]


def test_backtracking_9x9():
    puzzle = load_bt_file("9x9_hard.json")
    assert solve_backtracking(puzzle)
    assert puzzle.is_solved()


# ---- from test_independent_checks.py ----

def cage_ok(values, operation, target):
    """The cage rule written again from scratch (does not use src.kenken)."""
    if len(values) == 1:
        return values[0] == target
    if operation == "+":
        return sum(values) == target
    if operation == "*":
        product = 1
        for v in values:
            product *= v
        return product == target
    a, b = max(values), min(values)
    if operation == "-":
        return a - b == target
    if operation == "/":
        return a == b * target
    return False


def latin_squares(size):
    """Every Latin square of the given size (3 -> 12, 4 -> 576)."""
    perms = list(itertools.permutations(range(1, size + 1)))
    def extend(rows):
        if len(rows) == size:
            yield [list(r) for r in rows]
            return
        for p in perms:
            if all(p[c] != row[c] for row in rows for c in range(size)):
                yield from extend(rows + [p])
    yield from extend([])


def brute_force_count(puzzle):
    total = 0
    for grid in latin_squares(puzzle.size):
        if all(cage_ok([grid[r][c] for r, c in cg.cells], cg.operation, cg.target) for cg in puzzle.cages):
            total += 1
    return total


def test_latin_square_enumeration_is_right():
    assert sum(1 for _ in latin_squares(3)) == 12
    assert sum(1 for _ in latin_squares(4)) == 576


@pytest.mark.parametrize("size", [4])
@pytest.mark.parametrize("seed", range(12))
def test_backtracking_counts_exactly_the_solutions_that_brute_force_finds(size, seed):
    puzzle, planted = generate_puzzle(size, seed, max_cage=4)
    expected = brute_force_count(puzzle)
    assert expected >= 1, "the planted solution is always a solution"
    assert count_solutions(puzzle, limit=10 ** 6) == expected
    assert solve_backtracking(puzzle) and puzzle.is_solved()


def test_a_puzzle_with_many_solutions_is_counted_correctly():
    puzzle = make_puzzle(4, [cage([(r, 0), (r, 1), (r, 2), (r, 3)], "+", 10) for r in range(4)])
    assert brute_force_count(puzzle) == 576
    assert count_solutions(puzzle, limit=10 ** 6) == 576


def test_unsolvable_puzzles_have_no_brute_force_solution(unsolvable4):
    assert brute_force_count(unsolvable4) == 0
    assert count_solutions(unsolvable4, limit=2) == 0


def test_backtracking_solution_satisfies_the_independent_cage_rule(puzzle6, puzzle9):
    for puzzle in (puzzle6, puzzle9):
        assert solve_backtracking(puzzle)
        n = puzzle.size
        assert all(sorted(row) == list(range(1, n + 1)) for row in puzzle.grid)
        assert all(sorted(puzzle.grid[r][c] for r in range(n)) == list(range(1, n + 1)) for c in range(n))
        assert all(cage_ok([puzzle.grid[r][c] for r, c in cg.cells], cg.operation, cg.target)
                   for cg in puzzle.cages)


@pytest.mark.parametrize("fixture, size", [("puzzle4", 4), ("puzzle6", 6)])
def test_fitness_one_means_valid_by_the_independent_rule(request, fixture, size):
    puzzle = request.getfixturevalue(fixture)
    rng = random.Random(size)
    solution = {4: SOLUTION_4, 6: SOLUTION_6}[size]
    grids = [random_individual(size, rng) for _ in range(500)] + [solution]
    for grid in grids:
        columns_ok = all(len(set(col)) == size for col in zip(*grid))
        cages_ok = all(cage_ok([grid[r][c] for r, c in cg.cells], cg.operation, cg.target) for cg in puzzle.cages)
        assert (compute_fitness(grid, puzzle) == 1.0) == (columns_ok and cages_ok)
        assert puzzle.solved_with(grid) == (columns_ok and cages_ok)


def test_solved_with_does_not_change_the_puzzle(puzzle4):
    assert puzzle4.solved_with(SOLUTION_4)
    assert all(v == 0 for row in puzzle4.grid for v in row)
    assert not puzzle4.solved_with([[1] * 4] * 4)


# ---- from test_target_unrestricted.py ----

SIZES = [4, 6, 9]
OPS = ["+", "-", "*", "/", "="]
HUGE = 10 ** 6


def latin(size):
    return [[(r + c) % size + 1 for c in range(size)] for r in range(size)]


def all_singles_latin(size):
    sol = latin(size)
    return [single(r, c, sol[r][c]) for r in range(size) for c in range(size)]


def cells_for(op, size):
    if op == "=":
        return [(0, 0)]
    return [(0, 0), (0, 1)]                      # connected 2-cell cage


def impossible_data(size, op, target):
    """Structurally valid full puzzle with one huge/invalid-for-search target."""
    cages = all_singles_latin(size)
    if op == "=":
        cages[0]["target"] = target              # single cell can't hold it
    else:
        cells = cells_for(op, size)
        drop = {tuple(c["cells"][0]) for c in cages if c["cells"] in ([list(cells[0])], [list(cells[1])])}
        cages = [c for c in cages if tuple(c["cells"][0]) not in drop]
        cages.append(cage(cells, op, target))
    return {"size": size, "cages": cages}


# ---- 1. large targets accepted for every operation, all sizes ----

@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_large_targets_accepted_for_every_operation(size, op):
    cells = cells_for(op, size)
    for target in (size + 1, HUGE, 0, -1, -HUGE, 40, 50, 100):
        errors = validate_cage_definition(cells, op, target, size, "Cage")
        assert errors == [], (size, op, target, errors)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_target_larger_than_grid_size_accepted(size, op):
    cells = cells_for(op, size)
    assert validate_cage_definition(cells, op, size * 100 + 7, size) == []
    puzzle = puzzle_from_dict(impossible_data(size, op, size * 100 + 7))
    assert puzzle.validate() == []


# ---- 2. single-cell cage target larger than grid size ----

@pytest.mark.parametrize("size", SIZES)
def test_single_cell_cage_target_larger_than_grid_size(size):
    assert validate_cage_definition([(0, 0)], "=", size + 100, size) == []
    puzzle = puzzle_from_dict(impossible_data(size, "=", size + 100))
    assert puzzle.validate() == []
    cage = puzzle.cages[0]
    assert cage.operation == "=" and cage.target == size + 100
    assert not puzzle.is_solution(latin(size))          # impossible, but valid structure


# ---- 3. impossible targets can be saved and loaded ----

@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("op", OPS)
def test_impossible_target_can_be_saved_and_loaded(tmp_path, size, op):
    data = impossible_data(size, op, HUGE)
    assert validate_puzzle_data(data) == []
    puzzle = puzzle_from_dict(data)
    assert puzzle.validate() == []
    opfile = {"+": "add", "-": "sub", "*": "mul", "/": "div", "=": "eq"}[op]
    path = str(tmp_path / ("impossible_%d_%s.json" % (size, opfile)))
    save_puzzle_to_json(data, path, name="impossible")
    loaded = load_puzzle_from_json(path)
    assert loaded.validate() == []
    assert puzzle_to_dict(loaded) == puzzle_to_dict(puzzle)
    on_disk = json.loads(open(path, encoding="utf-8").read())
    assert any(c["target"] == HUGE for c in on_disk["cages"])
    # also load from raw JSON text
    assert puzzle_from_json_text(json.dumps(data)).validate() == []


@pytest.mark.parametrize("size", SIZES)
def test_impossible_target_zero_and_negative_can_be_saved_and_loaded(tmp_path, size):
    for target in (0, -1, -HUGE, size + 1):
        data = impossible_data(size, "+", target)
        path = str(tmp_path / ("t_%d_%d.json" % (size, target)))
        save_puzzle_to_json(data, path)
        assert load_puzzle_from_json(path).validate() == []


# ---- 4. impossible puzzle reported as unsolvable ----

@pytest.mark.parametrize("size", SIZES)
def test_impossible_puzzle_is_reported_unsolvable(size):
    puzzle = puzzle_from_dict(impossible_data(size, "=", HUGE))
    assert puzzle.validate() == []
    assert not puzzle.is_solution(latin(size))
    assert not solve_backtracking(puzzle.copy())
    assert count_solutions(puzzle, limit=2) == 0
    m = run_with_metrics("Backtracking", solve_backtracking, puzzle)
    assert not m.solved and m.solution is None and m.fitness < 1.0


@pytest.mark.parametrize("size", SIZES)
def test_impossible_multi_cell_puzzle_is_unsolvable_by_all_three(size):
    puzzle = puzzle_from_dict(impossible_data(size, "+", HUGE))
    assert puzzle.validate() == []
    assert not solve_backtracking(puzzle.copy())
    assert count_solutions(puzzle, limit=2) == 0
    results = [
        run_with_metrics("Backtracking", solve_backtracking, puzzle),
        run_with_metrics("GA", solve_ga, puzzle, seed=0, pop_size=20,
                         generations=10 ** 6, max_evaluations=200),
        run_with_metrics("Memetic", solve_memetic, puzzle, seed=0, pop_size=8,
                         generations=10 ** 6, max_evaluations=200),
    ]
    for m in results:
        assert not m.solved and m.solution is None and m.fitness < 1.0, m


# ---- 5. invalid target formats are still rejected ----

@pytest.mark.parametrize("bad", [None, "3", "3.0", "", " ", "1.5", "-1.5", "not a number",
                                 "NaN", "nan", "Infinity", "inf", "1e3", "0x10", "3x",
                                 True, False, 1.0, 3.5, [], {}, [3]])
def test_invalid_target_formats_are_rejected(bad):
    errors = validate_cage_definition([(0, 0), (0, 1)], "+", bad, 4, "Cage")
    assert any("whole number" in e for e in errors), (bad, errors)
    single_errors = validate_cage_definition([(0, 0)], "=", bad, 4, "Cage")
    assert any("whole number" in e for e in single_errors), (bad, single_errors)


@pytest.mark.parametrize("bad_json", ["null", '"3"', "3.0", "1.5", "true", "false", '"x"', "[]", "{}"])
def test_invalid_target_formats_rejected_by_json_and_save(tmp_path, bad_json):
    data = impossible_data(4, "+", HUGE)
    data["cages"][0]["target"] = json.loads(bad_json)
    assert validate_puzzle_data(data), bad_json
    with pytest.raises(PuzzleError):
        puzzle_from_dict(data)
    with pytest.raises(PuzzleError):
        puzzle_from_json_text(json.dumps(data))
    path = str(tmp_path / "bad.json")
    with pytest.raises(PuzzleError):
        save_puzzle_to_json(data, path)
    assert not os.path.exists(path)


# ---- 6. structural rules are unchanged ----

@pytest.mark.parametrize("size", SIZES)
def test_structural_validation_still_enforced(size):
    assert validate_cage_definition([], "+", 3, size)                       # no cells
    assert validate_cage_definition([(0, 0), (0, 0)], "+", 3, size)         # duplicate
    assert validate_cage_definition([(0, 0), (size, 0)], "+", 3, size)      # out of range
    assert validate_cage_definition([(0, 0), (0, 1), (3, 3)], "+", 3, size) # not connected
    assert validate_cage_definition([(0, 0), (0, 1)], "bogus", 3, size)     # bad op
    assert validate_cage_definition([(0, 0), (0, 1)], "=", 3, size)         # = multi-cell
    assert validate_cage_definition([(0, 0), (0, 1), (1, 1)], "-", 3, size) # - needs 2
    assert validate_cage_definition([(0, 0), (0, 1), (1, 1)], "/", 3, size) # / needs 2
    assert validate_cage_definition([(0, 0)], "+", 3.0, size)               # invalid target
    assert validate_puzzle_data({"size": size, "cages": [cage([(0, 0)], "=", 1),
                                                         cage([(0, 0)], "=", 2)]})  # overlap


# ---- 7. existing valid puzzles continue to work ----

@pytest.mark.parametrize("name", ["4x4_easy", "6x6_medium", "9x9_hard"])
def test_existing_valid_puzzles_continue_to_work(name):
    puzzle = load(name)
    assert puzzle.validate() == []
    rebuilt = puzzle_from_dict(json.loads(json.dumps(puzzle_to_dict(puzzle))))
    assert puzzle_to_dict(rebuilt) == puzzle_to_dict(puzzle)
    assert solve_backtracking(rebuilt) and rebuilt.is_solved()


@pytest.mark.parametrize("size", SIZES)
def test_structurally_valid_generated_puzzles_unaffected(size):
    data = impossible_data(size, "=", latin(size)[0][0])   # back to a valid target
    # restore a solvable all-singles puzzle
    data = {"size": size, "cages": all_singles_latin(size)}
    puzzle = puzzle_from_dict(data)
    assert puzzle.validate() == [] and solve_backtracking(puzzle) and puzzle.is_solved()


# ---- GUI: Save Cage accepts any integer target; invalid format rejected ----

def test_gui_save_cage_accepts_any_integer_target(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from tests.test_tk_ui import make_app
    root, app = make_app(monkeypatch, tmp_path)
    try:
        n = int(app.ed_size_combo.get().split("x")[0]) if app.ed_size_combo.get() else 4
        app.editor_new(); app.ed_size.set(n)
        app.op_combo.set("+ (Addition)")
        app.ed_selected = {(0, 0), (0, 1)}
        for target in ("99", "0", "-5", str(HUGE)):
            app.ed_cages = []
            app.ed_selected = {(0, 0), (0, 1)}
            app.target_var.set(target)
            app.save_cage()
            assert app.ed_cages and app.ed_cages[-1]["target"] == int(target), target
        # invalid format rejected
        app.ed_cages = []; app.ed_selected = {(0, 0), (0, 1)}
        app.target_var.set("not a number"); app.save_cage()
        assert app.ed_cages == []
        # _read_target: any integer, invalid format rejected
        app.target_var.set("-42"); assert app._read_target() == -42
        app.target_var.set("40"); assert app._read_target() == 40
        app.target_var.set("1.5")
        with pytest.raises(ValueError):
            app._read_target()
    finally:
        root.destroy()


@pytest.mark.parametrize("size_label", ["4x4", "6x6", "9x9"])
def test_gui_save_cage_any_integer_target_all_sizes(monkeypatch, tmp_path, size_label):
    pytest.importorskip("tkinter")
    from tests.test_tk_ui import make_app
    n = int(size_label.split("x")[0])
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.ed_size_combo.set(size_label); app.editor_new(); app.ed_size.set(n)
        app.op_combo.set("Single Cell"); app.target_var.set(str(n + 100))
        app.ed_selected = {(0, 0)}; app.save_cage()
        assert app.ed_cages and app.ed_cages[-1]["operation"] == "="
        assert app.ed_cages[-1]["target"] == n + 100
    finally:
        root.destroy()


# ---- from test_custom_puzzles.py ----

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
