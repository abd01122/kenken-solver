"""Tests for the optional live-progress hooks in the three solvers.

The hooks must be invisible when unused: results, histories and seeds stay
identical with and without an ``on_progress`` callback.
"""
import os

from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.kenken import load_puzzle_from_json
from src.memetic import solve_memetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLE_DIR = os.path.join(ROOT, "data", "puzzles")


def load(name):
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name))


def test_backtracking_emits_assignments_and_solution_snapshots():
    puzzle = load("4x4_easy.json")
    events = []
    assert solve_backtracking(puzzle, on_progress=events.append)

    types = [e.event_type for e in events]
    assert types[0] == "start"
    assert types[-1] == "solution_found"
    assert "assign" in types

    assigns = [e for e in events if e.event_type == "assign"]
    for event in assigns:
        assert event.grid is not None
        assert {"row", "col", "value", "node"} <= set(event.details)
        assert event.grid[event.details["row"]][event.details["col"]] == event.details["value"]

    # snapshots are independent copies: mutating an old event cannot touch the puzzle
    before = [row[:] for row in puzzle.grid]
    assigns[-1].grid[0][0] = 99
    assert puzzle.grid == before


def test_backtracking_progress_callback_does_not_change_the_result():
    a = load("6x6_medium.json")
    b = load("6x6_medium.json")
    assert solve_backtracking(a)
    assert solve_backtracking(b, on_progress=lambda event: None)
    assert a.grid == b.grid


def test_ga_emits_generation_events():
    puzzle = load("4x4_easy.json")
    events = []
    best, fitness, history = solve_ga(puzzle, seed=1, pop_size=20, generations=5,
                                      on_progress=events.append)

    types = [e.event_type for e in events]
    assert types[0] == "start"
    assert types[-1] in ("solution_found", "stopped")
    generations = [e for e in events if e.event_type == "generation"]
    assert generations
    assert generations[-1].details["generation"] == len(history)
    for event in generations:
        assert event.grid is not None
        assert "best_fitness" in event.details
        assert "evaluations" in event.details
    assert fitness == max(history)


def test_memetic_emits_generation_and_local_search_statistics():
    puzzle = load("4x4_easy.json")
    events = []
    best, fitness, history = solve_memetic(puzzle, seed=1, pop_size=10, generations=5,
                                           local_search_steps=5,
                                           on_progress=events.append)

    generations = [e for e in events if e.event_type == "generation"]
    assert generations
    assert "local_search_steps" in generations[-1].details
    assert "restarts" in generations[-1].details
    assert events[-1].event_type in ("solution_found", "stopped")


def test_callbacks_do_not_change_ga_or_memetic_results():
    a = load("4x4_easy.json")
    b = load("4x4_easy.json")
    ga_plain = solve_ga(a, seed=1, pop_size=20, generations=10)
    ga_events = solve_ga(b, seed=1, pop_size=20, generations=10,
                         on_progress=lambda event: None)
    assert ga_plain == ga_events

    c = load("4x4_easy.json")
    d = load("4x4_easy.json")
    ma_plain = solve_memetic(c, seed=1, pop_size=10, generations=10)
    ma_events = solve_memetic(d, seed=1, pop_size=10, generations=10,
                              on_progress=lambda event: None)
    assert ma_plain == ma_events
