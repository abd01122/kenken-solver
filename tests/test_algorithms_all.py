"""All three algorithms on several sizes, on predefined and custom puzzles, solvable and unsolvable."""
import pytest

from src.backtracking import count_solutions, solve_backtracking
from src.genetic import solve_ga
from src.kenken import puzzle_from_dict, puzzle_to_dict
from src.memetic import solve_memetic
from src.metrics import run_trials, run_with_metrics
from tests.helpers import generate_puzzle, load

ALGORITHMS = [("Backtracking", solve_backtracking, {}),
              ("GA", solve_ga, dict(pop_size=60, generations=10 ** 6, max_evaluations=4000)),
              ("Memetic", solve_memetic, dict(pop_size=20, generations=10 ** 6, max_evaluations=4000))]


def custom_copy(puzzle):
    """A puzzle rebuilt from plain data, like one made in the puzzle editor."""
    return puzzle_from_dict(puzzle_to_dict(puzzle))


@pytest.mark.parametrize("name", ["4x4_easy", "6x6_medium", "9x9_hard"])
@pytest.mark.parametrize("label, solver, kwargs", ALGORITHMS)
def test_every_algorithm_gives_a_checked_answer_on_every_predefined_puzzle(name, label, solver, kwargs):
    puzzle = load(name)
    result = run_with_metrics(label, solver, puzzle, **kwargs)
    assert all(v == 0 for row in puzzle.grid for v in row), "the puzzle passed in is never changed"
    assert result.puzzle_size == puzzle.size
    if result.solved:
        assert puzzle.solved_with(result.solution)
    if label == "Backtracking":
        assert result.solved and result.nodes > 0 and result.constraint_checks > 0
    else:
        assert 0.0 < result.fitness <= 1.0
        assert result.evaluations > 0 and result.generations > 0
        assert (result.fitness == 1.0) == result.solved


@pytest.mark.parametrize("label, solver, kwargs", ALGORITHMS[1:])
def test_ga_and_memetic_solve_4x4_for_at_least_one_of_a_few_seeds(label, solver, kwargs):
    runs = run_trials(label, solver, load("4x4_easy"), 4, 0, "4x4", **dict(kwargs, max_evaluations=20000))
    assert any(r.solved for r in runs)


def test_memetic_solves_6x6_for_at_least_one_of_a_few_seeds():
    runs = run_trials("Memetic", solve_memetic, load("6x6_medium"), 4, 0, "6x6",
                      pop_size=50, generations=10 ** 6, max_evaluations=30000)
    assert any(r.solved for r in runs)


def test_ga_reaches_a_high_fitness_on_6x6():
    runs = run_trials("GA", solve_ga, load("6x6_medium"), 3, 0, "6x6",
                      pop_size=300, generations=10 ** 6, max_evaluations=40000,
                      mutation_rate=0.05, tournament_size=5, patience=15)
    assert max(r.fitness for r in runs) >= 0.95


CUSTOM_BUDGETS = {4: 4000, 6: 20000, 9: 60000}


@pytest.mark.parametrize("size,pseed", [(4, 0), (4, 1), (6, 0), (6, 1)])
def test_custom_puzzles_are_solved_by_all_three_algorithms(size, pseed):
    puzzle = custom_copy(generate_puzzle(size, pseed)[0])
    assert solve_backtracking(puzzle.copy())
    for label, solver, kwargs in ALGORITHMS[1:]:
        runs = run_trials(label, solver, puzzle, 3, 0, "custom",
                          **dict(kwargs, max_evaluations=CUSTOM_BUDGETS[size]))
        assert any(r.solved for r in runs), \
            "%s found no solution on a %dx%d custom puzzle" % (label, size, size)


def test_9x9_custom_puzzle_is_solved_by_backtracking_and_memetic():
    """GA is a heuristic and is not expected to solve every 9x9 custom puzzle."""
    puzzle = custom_copy(generate_puzzle(9, 1)[0])
    assert solve_backtracking(puzzle.copy())
    runs = run_trials("Memetic", solve_memetic, puzzle, 3, 0, "custom",
                      **dict(ALGORITHMS[2][2], max_evaluations=CUSTOM_BUDGETS[9]))
    assert any(r.solved for r in runs), "Memetic found no solution on a 9x9 custom puzzle"


@pytest.mark.xfail(reason="GA is not expected to solve 9x9 custom puzzles on a small budget",
                   strict=False)
def test_ga_on_9x9_custom_puzzle_is_a_documented_limitation():
    puzzle = custom_copy(generate_puzzle(9, 1)[0])
    runs = run_trials("GA", solve_ga, puzzle, 3, 0, "custom",
                      **dict(ALGORITHMS[1][2], max_evaluations=4000))
    assert any(r.solved for r in runs)


@pytest.mark.parametrize("size", [6, 9])
def test_larger_custom_puzzles_give_consistent_answers(size):
    puzzle = custom_copy(generate_puzzle(size, 3)[0])
    for label, solver, kwargs in ALGORITHMS:
        result = run_with_metrics(label, solver, puzzle, **kwargs)
        assert result.solved == (result.solution is not None and puzzle.solved_with(result.solution))


def test_unsolvable_4x4_is_reported_by_all_three(unsolvable4):
    assert not solve_backtracking(unsolvable4.copy())
    for label, solver, kwargs in ALGORITHMS:
        assert not run_with_metrics(label, solver, unsolvable4, **kwargs).solved


def test_unsolvable_6x6_is_reported_by_all_three(unsolvable6):
    stats = {}
    assert not solve_backtracking(unsolvable6.copy(), stats=stats)
    assert stats["aborted"] is False, "backtracking has to finish the search to prove it"
    assert count_solutions(unsolvable6, limit=2) == 0
    for label, solver, kwargs in ALGORITHMS:
        result = run_with_metrics(label, solver, unsolvable6, **dict(kwargs, **(
            {} if label == "Backtracking" else {"max_evaluations": 20000})))
        assert not result.solved
        if label != "Backtracking":
            assert result.fitness < 1.0


def test_backtracking_proves_unsolvable_and_says_so():
    puzzle = load("4x4_easy")
    puzzle.cages[0].target += 5
    result = run_with_metrics("Backtracking", solve_backtracking, puzzle)
    assert not result.solved and result.stopped_by == "no solution"


def test_same_seeds_give_ga_and_memetic_the_same_run_numbers_every_time():
    puzzle = load("6x6_medium")
    for solver, kwargs in ((solve_ga, ALGORITHMS[1][2]), (solve_memetic, ALGORITHMS[2][2])):
        first = run_trials("x", solver, puzzle, 3, 7, "p", **kwargs)
        second = run_trials("x", solver, puzzle, 3, 7, "p", **kwargs)
        assert [(r.seed, r.solved, r.evaluations, r.fitness, r.history) for r in first] == \
               [(r.seed, r.solved, r.evaluations, r.fitness, r.history) for r in second]
        assert [r.seed for r in first] == [7, 8, 9]
