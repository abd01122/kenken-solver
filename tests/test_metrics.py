"""Tests for metrics.py: what is measured, and that it is measured honestly."""
import math

import pytest

from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.metrics import metrics_row, run_trials, run_with_metrics, summarize, wilson_interval
from tests.helpers import SOLUTION_4

GA_KW = dict(pop_size=40, generations=10 ** 6, max_evaluations=3000)
MA_KW = dict(pop_size=20, generations=10 ** 6, max_evaluations=3000)


def test_backtracking_metrics(puzzle4):
    m = run_with_metrics("Backtracking", solve_backtracking, puzzle4, "4x4")
    assert m.solved and m.reported_solved and m.puzzle == "4x4" and m.puzzle_size == 4
    assert m.solution == SOLUTION_4
    assert m.nodes > 0 and m.constraint_checks > 0 and m.backtracks >= 0
    assert m.evaluations is None and m.generations is None and m.restarts is None
    assert m.fitness == 1.0 and m.stopped_by == "solved" and m.time_seconds >= 0


@pytest.mark.parametrize("solver, kwargs", [(solve_ga, GA_KW), (solve_memetic, MA_KW)])
def test_evolutionary_metrics(puzzle6, solver, kwargs):
    m = run_with_metrics("X", solver, puzzle6, "6x6", seed=3, **kwargs)
    assert m.seed == 3
    assert m.evaluations > 0 and m.generations > 0 and m.restarts >= 0
    assert m.nodes is None and m.backtracks is None
    assert m.constraint_checks is None, "constraint checks are a backtracking measure"
    assert len(m.history) == len(m.eval_history) > 0
    assert 0.0 < m.fitness <= 1.0
    assert m.solved == (m.fitness == 1.0)
    assert m.reported_solved == m.solved


def test_the_puzzle_that_is_passed_in_is_never_changed(puzzle4):
    for solver, kwargs in ((solve_backtracking, {}), (solve_ga, GA_KW), (solve_memetic, MA_KW)):
        run_with_metrics("X", solver, puzzle4, **kwargs)
        assert all(v == 0 for row in puzzle4.grid for v in row)


def test_every_run_gets_a_fresh_copy_of_the_puzzle(puzzle4):
    seen = []

    def spy(work, stats=None, **kwargs):
        seen.append(work)
        work.grid[0][0] = 4
        return False

    run_with_metrics("spy", spy, puzzle4)
    run_with_metrics("spy", spy, puzzle4)
    assert seen[0] is not seen[1] and seen[0] is not puzzle4
    assert all(v == 0 for row in puzzle4.grid for v in row)


def test_a_false_claim_is_not_counted_as_solved(puzzle4):
    def liar(work, stats=None, **kwargs):
        return [[1, 1, 1, 1]] * 4, 1.0, [1.0]

    m = run_with_metrics("liar", liar, puzzle4)
    assert m.reported_solved and not m.solved
    assert summarize([m])["reported_but_invalid"] == 1
    assert summarize([m])["success_rate"] == 0.0


def test_a_backtracking_claim_is_checked_too(puzzle4):
    def liar(work, stats=None, **kwargs):
        return True

    m = run_with_metrics("liar", liar, puzzle4)
    assert m.reported_solved and not m.solved and m.solution is None


def test_unsolvable_puzzle_is_reported_as_not_solved(unsolvable4):
    m = run_with_metrics("Backtracking", solve_backtracking, unsolvable4)
    assert not m.solved and m.stopped_by == "no solution" and m.nodes > 0


def test_a_search_limit_is_reported_as_limit_reached(puzzle9):
    m = run_with_metrics("Backtracking", solve_backtracking, puzzle9, max_nodes=5)
    assert not m.solved and m.stopped_by == "limit reached"


def test_trials_use_consecutive_seeds_for_stochastic_solvers(puzzle6):
    runs = run_trials("GA", solve_ga, puzzle6, 4, 10, "p", **GA_KW)
    assert [r.seed for r in runs] == [10, 11, 12, 13]
    assert len(set(id(r) for r in runs)) == 4


def test_backtracking_trials_have_no_seed_and_identical_search(puzzle6):
    runs = run_trials("Backtracking", solve_backtracking, puzzle6, 3, 5, "p")
    assert all(r.seed is None for r in runs)
    assert len(set((r.nodes, r.backtracks, r.constraint_checks) for r in runs)) == 1


def test_same_seed_same_numbers_apart_from_time(puzzle6):
    def numbers(m):
        row = metrics_row(m)
        row.pop("time_seconds")
        return row, m.history, m.eval_history, m.solution

    a = run_with_metrics("GA", solve_ga, puzzle6, seed=5, **GA_KW)
    b = run_with_metrics("GA", solve_ga, puzzle6, seed=5, **GA_KW)
    c = run_with_metrics("GA", solve_ga, puzzle6, seed=6, **GA_KW)
    assert numbers(a) == numbers(b)
    assert numbers(a) != numbers(c)


def test_metrics_row_is_flat_and_has_no_grids_or_curves(puzzle4):
    row = metrics_row(run_with_metrics("Backtracking", solve_backtracking, puzzle4, "4x4"))
    assert all(not isinstance(v, (list, dict)) for v in row.values())
    for key in ("puzzle", "algorithm", "seed", "solved", "reported_solved", "time_seconds",
                "best_fitness", "nodes", "evaluations", "generations", "constraint_checks"):
        assert key in row
    assert "iterations" not in row and "generations" in row and "nodes" in row


# ---------- summaries ----------

def fake(solved, time, fitness=None, evaluations=None, nodes=None):
    from src.metrics import Metrics
    return Metrics(algorithm="A", solved=solved, time_seconds=time,
                   fitness=fitness if fitness is not None else (1.0 if solved else 0.5),
                   puzzle_size=4, puzzle="p", reported_solved=solved,
                   evaluations=evaluations, nodes=nodes,
                   generations=None if evaluations is None else 2)


def test_summary_averages_by_hand():
    runs = [fake(True, 1.0, 1.0, 100), fake(False, 3.0, 0.8, 400), fake(True, 2.0, 1.0, 200),
            fake(False, 6.0, 0.6, 400)]
    s = summarize(runs)
    assert s["trials"] == 4 and s["solved_runs"] == 2 and s["success_rate"] == 0.5
    assert s["avg_time"] == 3.0 and s["median_time"] == 2.5
    assert s["min_time"] == 1.0 and s["max_time"] == 6.0
    assert s["std_time"] == round(math.sqrt(((2) ** 2 + 0 + 1 + 9) / 4), 4)
    assert s["avg_time_solved"] == 1.5
    assert s["avg_best_fitness"] == 0.85 and s["max_best_fitness"] == 1.0 and s["min_best_fitness"] == 0.6
    assert s["avg_evaluations"] == 275.0 and s["avg_evaluations_solved"] == 150.0
    assert s["avg_nodes"] is None and s["avg_backtracks"] is None
    assert s["reported_but_invalid"] == 0


def test_summary_with_no_solved_run_has_no_solved_time():
    s = summarize([fake(False, 1.0), fake(False, 2.0)])
    assert s["success_rate"] == 0.0 and s["avg_time_solved"] is None
    assert s["avg_evaluations_solved"] is None


def test_summary_of_a_single_run_has_zero_deviation():
    assert summarize([fake(True, 0.5)])["std_time"] == 0.0


def test_ga_and_backtracking_summaries_keep_their_own_effort_columns(puzzle4):
    bt = summarize(run_trials("Backtracking", solve_backtracking, puzzle4, 2))
    ga = summarize(run_trials("GA", solve_ga, puzzle4, 2, 0, **GA_KW))
    assert bt["avg_nodes"] == 16.0 and bt["avg_evaluations"] is None and bt["avg_generations"] is None
    assert ga["avg_nodes"] is None and ga["avg_evaluations"] > 0 and ga["avg_generations"] > 0
    assert ga["avg_constraint_checks"] is None


# ---------- confidence interval ----------

def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 10)
    assert (low, high) == (0.2366, 0.7634)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_wilson_interval_gets_narrower_with_more_trials():
    small = wilson_interval(5, 10)
    big = wilson_interval(50, 100)
    assert big[1] - big[0] < small[1] - small[0]
    assert all(low <= 0.5 <= high for low, high in (small, big))
