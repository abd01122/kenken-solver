"""Cage targets are any integer; structural validity is separate from solvability.

No target range (grid size, max addition/multiplication, min/max - or /, cell count)
may reject a cage.  Impossible targets can be created, saved, loaded; the solver
then reports no solution.  Invalid (non-integer) target formats are still rejected.
Supported sizes remain {4, 6, 9}.  No GA/MA/Backtracking/fitness changes.
"""
import json
import os

import pytest

from src.backtracking import count_solutions, solve_backtracking
from src.genetic import solve_ga
from src.kenken import (PuzzleError, load_puzzle_from_json, puzzle_from_dict,
                        puzzle_from_json_text, puzzle_to_dict, save_puzzle_to_json,
                        validate_cage_definition, validate_puzzle_data)
from src.memetic import solve_memetic
from src.metrics import run_with_metrics
from tests.helpers import cage, load, single

SIZES = [4, 6, 9]
OPS = ["+", "-", "*", "/", "="]
HUGE = 10 ** 6


def latin(size):
    return [[(r + c) % size + 1 for c in range(size)] for r in range(size)]


def all_singles(size):
    sol = latin(size)
    return [single(r, c, sol[r][c]) for r in range(size) for c in range(size)]


def cells_for(op, size):
    if op == "=":
        return [(0, 0)]
    return [(0, 0), (0, 1)]                      # connected 2-cell cage


def impossible_data(size, op, target):
    """Structurally valid full puzzle with one huge/invalid-for-search target."""
    cages = all_singles(size)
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
    data = {"size": size, "cages": all_singles(size)}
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
