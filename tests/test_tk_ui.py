"""Tkinter GUI tests for the KenKen Solver.

Constructs the app programmatically, no mainloop.  Backend logic is not
duplicated; these verify the GUI wiring + conversion into existing Cage format.
"""
import json
import os
import time

import pytest

pytest.importorskip("tkinter")
import tkinter as tk  # noqa: E402

from src import ui  # noqa: E402
from src.kenken import (puzzle_from_dict, puzzle_to_dict, load_puzzle_from_json,
                        validate_puzzle_data, is_connected, MIN_SIZE, MAX_SIZE)  # noqa: E402
from src.backtracking import solve_backtracking  # noqa: E402
from src.experiments import run_experiments, ALGORITHMS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLE_DIR = os.path.join(ROOT, "data", "puzzles")


def make_app(monkeypatch, tmp_path):
    monkeypatch.setattr(ui, "CUSTOM_DIR", str(tmp_path / "custom"))
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available for Tkinter")
    root.withdraw()
    app = ui.KenKenApp(root)
    return root, app


def build_valid_4x4(app):
    app.editor_new()
    app.ed_size.set(4)
    app.ed_size_combo.set("4x4")
    # single-cell cages for every cell -> valid 4x4 (still needs targets = a Latin square;
    # use a known solved square for solvability)
    sol = [[2, 1, 3, 4], [3, 2, 4, 1], [4, 3, 1, 2], [1, 4, 2, 3]]
    for r in range(4):
        for c in range(4):
            app.ed_selected = {(r, c)}
            app.op_combo.set("Single Cell")
            app.target_var.set(str(sol[r][c]))
            app.save_cage()
    return app


# ---------- startup ----------

def test_app_starts_clean(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        assert root.title() == "KenKen Solver"
        assert app.ed_cages == []
        assert app.algorithm.get() == "Backtracking"
        assert ui.ALGORITHMS == ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"]
    finally:
        root.destroy()


def test_predefined_puzzles_are_auto_discovered(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        names = ui.list_puzzles()
        assert "4x4_easy" in names and "6x6_medium" in names and "9x9_hard" in names
        assert ui.GUI_SIZES == ["4x4", "6x6", "9x9"]
        assert app.active_data is not None and app.active_data["size"] in (4, 6, 9)
    finally:
        root.destroy()


def test_size_selector_loads_matching_predefined_puzzle(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        for size, name, expected in (("6x6", "6x6_medium", 6),
                                     ("9x9", "9x9_hard", 9)):
            app.size_choice.set(size)
            app._on_size_selected()
            assert app.active_name == name
            assert app.active_data["size"] == expected
            assert app.size_choice.get() == size
            assert app.ed_size.get() == expected
            assert len(app.ed_cages) == len(app.active_data["cages"]) > 0
            assert not app.solve_btn.instate(["disabled"])
        assert app.size_combo.bind("<<ComboboxSelected>>")
    finally:
        root.destroy()


def test_editor_size_change_then_predefined_load_reenables_solve(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.ed_size_combo.set("6x6")
        app.editor_set_size()
        assert app.active_name == "my_puzzle"
        assert app.active_data["size"] == 6
        assert app.size_choice.get() == "6x6"
        assert app.solve_btn.instate(["disabled"])

        app.size_choice.set("9x9")
        app._on_size_selected()
        assert app.active_name == "9x9_hard"
        assert app.active_data["size"] == 9
        assert app.ed_size.get() == 9
        assert len(app.ed_cages) == len(app.active_data["cages"]) > 0
        assert not app.solve_btn.instate(["disabled"])
    finally:
        root.destroy()


def test_loaded_predefined_puzzle_is_not_overwritten_by_stale_editor(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.puzzle_choice.set(ui.PREDEFINED_LABELS["6x6_medium"])
        app.load_predefined()
        assert app.active_data["size"] == 6
        assert app.ed_size.get() == 6
        assert len(app.ed_cages) == len(app.active_data["cages"]) > 0

        app._sync_editor_to_active()
        assert app.active_data["size"] == 6
        assert len(app.active_data["cages"]) == len(app.ed_cages)
    finally:
        root.destroy()


def test_invalid_editor_actions_do_not_clobber_loaded_puzzle(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        before = json.loads(json.dumps(app.active_data))
        assert app.ed_cages == []

        app.use_editor_puzzle()
        assert app.active_data == before
        assert not app.solve_btn.instate(["disabled"])

        app.save_custom()
        assert app.active_data == before
        assert not app.solve_btn.instate(["disabled"])

        app.check_solvable()
        assert app.active_data == before
        assert not app.solve_btn.instate(["disabled"])
    finally:
        root.destroy()


# ---------- custom puzzle editor ----------

def test_cage_creation_converts_to_existing_cage_format(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set("+ (Addition)")
        app.target_var.set("7")
        app.save_cage()
        assert app.ed_cages == [{"cells": [[0, 0], [0, 1]], "operation": "+", "target": 7}]
        # resulting puzzle data is the existing format understood by the solver
        app.ed_selected = set()
        # fill the rest trivially to form a valid puzzle is not required here:
        assert app.ed_cages[0]["operation"] == "+" and app.ed_cages[0]["target"] == 7
    finally:
        root.destroy()


@pytest.mark.parametrize("label,symbol", ui.OPERATIONS)
def test_every_operation_and_target(monkeypatch, tmp_path, label, symbol):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        if symbol == "=":
            app.ed_selected = {(0, 0)}
            app.target_var.set("3")
        elif symbol in ("-", "/"):
            app.ed_selected = {(0, 0), (0, 1)}
            app.target_var.set("1" if symbol == "-" else "2")
        else:
            app.ed_selected = {(0, 0), (0, 1)}
            app.target_var.set("3" if symbol == "+" else "4")
        app.op_combo.set(label)
        app.save_cage()
        assert app.ed_cages, "cage should be saved"
        cage = app.ed_cages[-1]
        assert cage["operation"] == symbol
        assert isinstance(cage["target"], int) and cage["target"] >= 1
        assert is_connected(cage["cells"])
    finally:
        root.destroy()


@pytest.mark.parametrize("label,name", [("- (Subtraction)", "Subtraction"),
                                        ("/ (Division)", "Division")])
def test_difference_and_ratio_cages_require_exactly_two_cells(monkeypatch, tmp_path, label, name):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        for cells in ({(0, 0)}, {(0, 0), (0, 1), (0, 2)}):
            app.editor_new()
            app.ed_size.set(4)
            app.ed_size_combo.set("4x4")
            app.ed_selected = set(cells)
            app.op_combo.set(label)
            app.target_var.set("1")
            app.save_cage()
            assert app.ed_cages == []
            message = app.ed_status.cget("text")
            assert name in message and "exactly 2" in message
            assert app.status.cget("text") == message

        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set(label)
        app.target_var.set("1" if name == "Subtraction" else "2")
        app.save_cage()
        assert len(app.ed_cages) == 1
        assert app.ed_cages[0]["operation"] == ("-" if name == "Subtraction" else "/")
    finally:
        root.destroy()


def test_editor_target_error_is_visible_in_editor(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_size_combo.set("4x4")
        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set("+ (Addition)")
        app.target_var.set("5+")
        app.save_cage()
        assert app.ed_cages == []
        assert "whole number" in app.ed_status.cget("text")
    finally:
        root.destroy()


def test_single_cell_operation(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_selected = {(1, 1)}
        app.op_combo.set("Single Cell")
        app.target_var.set("4")
        app.save_cage()
        assert app.ed_cages[-1]["operation"] == "=" and app.ed_cages[-1]["target"] == 4
        # single-cell with >1 cell refused
        n = len(app.ed_cages)
        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set("Single Cell")
        app.target_var.set("3")
        app.save_cage()
        assert len(app.ed_cages) == n
    finally:
        root.destroy()


def test_target_format_validation(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.op_combo.set("+ (Addition)")
        # invalid target format is still rejected
        app.ed_selected = {(0, 0), (0, 1)}
        app.target_var.set("not a number")
        app.save_cage()
        assert app.ed_cages == []
        app.target_var.set("1.5")
        app.save_cage()
        assert app.ed_cages == []
        # any integer target is accepted, including impossible/out-of-range ones
        app.ed_selected = {(0, 0), (0, 1)}
        app.target_var.set("99")            # impossible target, but structurally valid
        app.save_cage()
        assert len(app.ed_cages) == 1 and app.ed_cages[0]["target"] == 99
        app.editor_new(); app.ed_size.set(4)
        app.ed_selected = {(0, 0), (0, 1)}; app.op_combo.set("+ (Addition)")
        app.target_var.set("0")
        app.save_cage()
        assert len(app.ed_cages) == 1 and app.ed_cages[0]["target"] == 0
    finally:
        root.destroy()


def test_cells_must_be_connected(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_selected = {(0, 0), (3, 3)}   # not connected
        app.op_combo.set("+ (Addition)")
        app.target_var.set("3")
        app.save_cage()
        assert app.ed_cages == []
    finally:
        root.destroy()


def test_cell_cannot_be_in_two_cages(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set("+ (Addition)")
        app.target_var.set("3")
        app.save_cage()
        n = len(app.ed_cages)
        app.ed_selected = {(0, 1), (0, 2)}   # (0,1) already used
        app.target_var.set("3")
        app.save_cage()
        assert len(app.ed_cages) == n
    finally:
        root.destroy()


def test_edit_and_delete_cage(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()
        app.ed_size.set(4)
        app.ed_selected = {(0, 0), (0, 1)}
        app.op_combo.set("+ (Addition)")
        app.target_var.set("3")
        app.save_cage()
        app.cage_list.selection_set(0)
        app.edit_cage()
        assert app.ed_editing == 0
        app.op_combo.set("* (Multiplication)")
        app.target_var.set("2")
        app.ed_selected = {(0, 0), (0, 1)}
        app.save_cage()
        assert app.ed_cages[0]["operation"] == "*" and app.ed_cages[0]["target"] == 2
        app.cage_list.selection_set(0)
        app.delete_cage()
        assert app.ed_cages == []
    finally:
        root.destroy()


def test_solve_blocked_until_every_cell_in_one_valid_cage(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.editor_new()                       # empty
        assert validate_puzzle_data(app.active_data)  # not complete
        app.solve()                            # must not solve / must not raise
        assert app.last_solution is None
    finally:
        root.destroy()


def test_save_and_load_custom_puzzle(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        build_valid_4x4(app)
        app.ed_name.set("my custom")
        app.save_custom()
        custom_dir = ui.CUSTOM_DIR
        saved = os.path.join(custom_dir, "my_custom.json")
        assert os.path.exists(saved)
        data = json.loads(open(saved).read())
        assert data["size"] == 4 and len(data["cages"]) == 16 and data["name"] == "my_custom"
        # existing JSON format preserved
        again = load_puzzle_from_json(saved)
        assert puzzle_to_dict(again)["size"] == 4
        # clear then reload via app
        app.clear_cages()
        app.active_data = puzzle_to_dict(again)
        assert app._active_puzzle().is_solution([[2, 1, 3, 4], [3, 2, 4, 1],
                                                 [4, 3, 1, 2], [1, 4, 2, 3]])
    finally:
        root.destroy()


def test_custom_json_loading_accepts_all_backend_sizes(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        for size in (4, 6, 9):                     # only 4x4 / 6x6 / 9x9 supported
            sol = [[(r + c) % size + 1 for c in range(size)] for r in range(size)]
            cages = [{"cells": [[r, c]], "operation": "=", "target": sol[r][c]}
                     for r in range(size) for c in range(size)]
            path = tmp_path / ("p%d.json" % size)
            path.write_text(json.dumps({"size": size, "cages": cages}))
            puzzle = load_puzzle_from_json(str(path))
            assert puzzle.size == size
            assert validate_puzzle_data(puzzle_to_dict(puzzle)) == []
        assert ui.MIN_SIZE == MIN_SIZE and ui.MAX_SIZE == MAX_SIZE
        # unsupported sizes are rejected by backend validation
        for bad in (2, 3, 5, 7, 8, 10):
            assert validate_puzzle_data({"size": bad, "cages": []})  # non-empty error list
    finally:
        root.destroy()


def test_check_solvable(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        build_valid_4x4(app)
        app.check_solvable()
        assert "solution" in app.status.cget("text").lower()
    finally:
        root.destroy()


# ---------- solving ----------

def _get_solver_test_puzzle():
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, "4x4_easy.json"))


def test_solve_puzzle_uses_existing_solvers_and_verifies(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        puzzle = _get_solver_test_puzzle()
        app.active_data = puzzle_to_dict(puzzle)
        app.active_name = "4x4_easy"
        app.algorithm.set("Backtracking")
        m = app._run_solver(puzzle, "4x4_easy")
        assert m.algorithm == "Backtracking" and m.solved
        assert puzzle.solved_with(m.solution)             # independent verification
        assert m.time_seconds >= 0 and m.fitness == 1.0
        # input puzzle not mutated
        assert all(v == 0 for row in puzzle.grid for v in row)
    finally:
        root.destroy()


@pytest.mark.parametrize("algo", ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"])
def test_all_three_algorithms_on_predefined(monkeypatch, tmp_path, algo):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        puzzle = _get_solver_test_puzzle()
        app.algorithm.set(algo)
        m = app._run_solver(puzzle, "4x4_easy")
        assert m.solved == puzzle.solved_with(m.solution)
        assert (m.fitness == 1.0) == m.solved
        if algo == "Backtracking":
            assert m.nodes is not None
        else:
            assert m.evaluations is not None and m.generations is not None
    finally:
        root.destroy()


def test_all_three_algorithms_on_custom(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        sol = [[2, 1, 3, 4], [3, 2, 4, 1], [4, 3, 1, 2], [1, 4, 2, 3]]
        cages = [{"cells": [[r, c]], "operation": "=", "target": sol[r][c]}
                 for r in range(4) for c in range(4)]
        puzzle = puzzle_from_dict({"size": 4, "cages": cages})
        for algo in ("Backtracking", "Genetic Algorithm", "Memetic Algorithm"):
            app.algorithm.set(algo)
            m = app._run_solver(puzzle, "custom")
            assert m.solved and puzzle.solved_with(m.solution)
    finally:
        root.destroy()


def test_ga_solves_6x6_with_gui_defaults(monkeypatch, tmp_path):
    """The GUI must use the tuned 6x6 preset, not the old hardcoded small budget."""
    root, app = make_app(monkeypatch, tmp_path)
    try:
        puzzle = load_puzzle_from_json(os.path.join(PUZZLE_DIR, "6x6_medium.json"))
        app.active_data = puzzle_to_dict(puzzle)
        app.active_name = "6x6_medium"
        app.algorithm.set("Genetic Algorithm")
        m = app._run_solver(puzzle, "6x6_medium")
        assert m.solved and puzzle.solved_with(m.solution)
    finally:
        root.destroy()


def test_solve_settings_seed_time_and_9x9_warning(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.active_data = puzzle_to_dict(
            load_puzzle_from_json(os.path.join(PUZZLE_DIR, "9x9_hard.json")))
        app.size_choice.set("9x9")
        app.algorithm.set("Genetic Algorithm")
        app._update_algo_note()
        assert "9x9 is hard" in app.algo_note_var.get()
        params = app._solver_params(app._active_puzzle())
        assert params["seed"] == 2
        assert params["time_limit"] == 30.0
        assert params["max_evaluations"] == ui.settings_for(9)["budget"]
        assert "9x9 is hard" in app.algo_note_var.get()

        # a bad seed must be reported before any worker starts
        app.seed_var.set("not a number")
        app.solve()
        assert "Seed" in app.status.cget("text")
        assert app.progress_queue is None
    finally:
        root.destroy()


def test_solve_backtracking_direct():
    puzzle = _get_solver_test_puzzle()
    assert solve_backtracking(puzzle) and puzzle.is_solved()


# ---------- compare all ----------

def test_compare_all_uses_experiments_backend(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.puzzle_path = os.path.join(PUZZLE_DIR, "4x4_easy.json")
        ref = app._puzzle_ref_for_compare()
        summary, rows = run_experiments([ref], trials=1, bt_runs=1, quick=True,
                                        log=lambda *_: None)
        assert [s["algorithm"] for s in sorted(summary, key=lambda s: s["algorithm"])] == \
            sorted(ALGORITHMS)
        assert {s["algorithm"] for s in summary} == set(ALGORITHMS)
        assert len(summary) == 3
        # comparison table rendering
        app._compare_done(summary, None)
        assert len(app.tree.get_children()) == 3
    finally:
        root.destroy()


def test_compare_all_on_custom_puzzle(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        build_valid_4x4(app)
        app.active_name = "custom4"
        app.puzzle_path = None
        ref = app._puzzle_ref_for_compare()        # saved temp JSON for experiments backend
        assert os.path.exists(ref)
        summary, _ = run_experiments([ref], trials=1, bt_runs=1, quick=True, log=lambda *_: None)
        assert len(summary) == 3
        assert all(s["puzzle"] == "_compare_tmp" or s["puzzle"] == "custom4" or s["puzzle"]
                   for s in summary)
    finally:
        root.destroy()


# ---------- live solving view ----------

def test_live_solve_animates_and_finishes(monkeypatch, tmp_path):
    root, app = make_app(monkeypatch, tmp_path)
    try:
        app.algorithm.set("Backtracking")
        app.speed_var.set("Fast")
        app._on_speed_change()
        app.solve()
        deadline = time.time() + 15
        while app.progress_queue is not None and time.time() < deadline:
            root.update()
            time.sleep(0.01)
        assert app.progress_queue is None
        assert app.last_solution is not None
        assert app.result_var.get().splitlines()[0].startswith("Algorithm: Backtracking")
        assert "finished" in app.progress_var.get()
        assert app.solve_btn.state() == ()
        assert app.compare_btn.state() == ()
    finally:
        root.destroy()


# ---------- no web framework ----------

def test_no_streamlit_dependency():
    src = open(os.path.join(ROOT, "src", "ui.py")).read()
    assert "streamlit" not in src
    req = open(os.path.join(ROOT, "requirements.txt")).read().lower()
    assert "streamlit" not in req


def test_main_launches_tkinter_gui_and_preserves_cli():
    main_src = open(os.path.join(ROOT, "main.py")).read()
    assert "--cli" in main_src and "src.ui" in main_src
