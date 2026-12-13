"""Tests merged from test_memetic.py, test_algorithm_improvements.py, test_algorithms_all.py.

- Tests for the Phase 2 algorithm changes: guided mutation, pruned local search, verification.
- All three algorithms on several sizes, on predefined and custom puzzles, solvable and unsolvable.
"""

import inspect
import os
import pytest
import random
from src.backtracking import count_solutions, solve_backtracking
from src.genetic import (compute_fitness, conflicted_cells, conflicted_rows, mutate, random_individual,
                         solve_ga, swap_allowed)
from src.genetic import random_individual, compute_fitness
from src.genetic import solve_ga
from src.kenken import load_puzzle_from_json
from src.kenken import puzzle_from_dict, puzzle_to_dict
from src.memetic import hill_climb, solve_memetic
from src.memetic import solve_memetic
from src.memetic import solve_memetic, local_search
from src.metrics import run_trials, run_with_metrics
from tests.helpers import SOLUTION_6, is_permutation_rows
from tests.helpers import generate_puzzle, load


# ---- from test_memetic.py ----

PUZZLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles")


def load_mem_file(name):
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name))


def run_memetic(puzzle, tries, **kwargs):
    best_fitness = -1
    for seed in range(tries):
        random.seed(seed)
        best, fitness, history = solve_memetic(puzzle, **kwargs)
        best_fitness = max(best_fitness, fitness)
        if fitness >= 0.99:
            break
    return best_fitness


def test_memetic_4x4():
    puzzle = load_mem_file("4x4_easy.json")
    assert run_memetic(puzzle, 3, pop_size=30, generations=100) >= 0.99


def test_memetic_6x6():
    puzzle = load_mem_file("6x6_medium.json")
    assert run_memetic(puzzle, 3, pop_size=50, generations=100) >= 0.99


def test_local_search_does_not_make_it_worse():
    random.seed(1)
    puzzle = load_mem_file("6x6_medium.json")
    ind = random_individual(6)
    before = compute_fitness(ind, puzzle)
    ind = local_search(ind, puzzle)
    assert compute_fitness(ind, puzzle) >= before


# ---- from test_algorithm_improvements.py ----

# ---------- guided mutation ----------

def test_conflicted_cells_are_exactly_the_cells_in_a_violation(puzzle6):
    assert conflicted_cells(SOLUTION_6, puzzle6) == set()
    broken = [row[:] for row in SOLUTION_6]
    broken[2][0], broken[2][1] = broken[2][1], broken[2][0]
    cells = conflicted_cells(broken, puzzle6)
    assert (2, 0) in cells and (2, 1) in cells
    assert conflicted_rows(broken, puzzle6) == sorted(set(r for r, c in cells))
    assert puzzle6.solved_with(broken) is False
    assert puzzle6.solved_with(SOLUTION_6) is True


def test_guided_mutation_only_touches_the_hot_rows_when_cold_rate_is_zero():
    rng = random.Random(0)
    ind = random_individual(6, rng)
    before = [row[:] for row in ind]
    mutate(ind, 1.0, rng, None, hot_rows={2, 4}, hot_factor=1.0, cold_factor=0.0)
    for r in range(6):
        assert (ind[r] != before[r]) == (r in (2, 4))
    assert is_permutation_rows(ind, 6)


def test_guided_mutation_with_no_hot_rows_and_zero_cold_rate_changes_nothing():
    rng = random.Random(0)
    ind = random_individual(6, rng)
    before = [row[:] for row in ind]
    mutate(ind, 1.0, rng, None, hot_rows=set(), cold_factor=0.0)
    assert ind == before


def test_mutation_without_hot_rows_is_the_old_uniform_mutation():
    base = random_individual(6, random.Random(1))
    a = mutate([row[:] for row in base], 0.5, random.Random(9))
    b = mutate([row[:] for row in base], 0.5, random.Random(9), None, None)
    assert a == b


def test_guided_mutation_keeps_values_inside_their_cage_domains(puzzle6):
    rng = random.Random(3)
    ind = random_individual(6, rng, puzzle6.domains)
    for _ in range(50):
        hot = set(r for r, c in conflicted_cells(ind, puzzle6))
        mutate(ind, 0.3, rng, puzzle6.domains, hot)
        assert all(ind[r][c] in puzzle6.domains[(r, c)] for r in range(6) for c in range(6))


def test_default_settings_follow_the_measurements():
    assert inspect.signature(solve_ga).parameters["guided_mutation"].default is True
    assert inspect.signature(solve_memetic).parameters["guided_mutation"].default is False


@pytest.mark.parametrize("solver", [solve_ga, solve_memetic])
@pytest.mark.parametrize("guided", [True, False])
def test_both_mutation_modes_work_and_are_reproducible(puzzle6, solver, guided):
    kwargs = dict(pop_size=20, generations=10 ** 6, max_evaluations=1500, guided_mutation=guided)
    first = solver(puzzle6, seed=4, **kwargs)
    assert first == solver(puzzle6, seed=4, **kwargs)
    assert (first[1] == 1.0) == puzzle6.solved_with(first[0])


def test_the_two_mutation_modes_really_search_differently(puzzle6):
    kwargs = dict(pop_size=30, generations=10 ** 6, max_evaluations=2500, seed=2)
    assert solve_ga(puzzle6, guided_mutation=True, **kwargs) != solve_ga(puzzle6, guided_mutation=False, **kwargs)


# ---------- pruned local search ----------

def full_hill_climb(ind, fit, puzzle, max_steps, rng, counter):
    """The earlier local search: tries every swap of every conflicted row."""
    n = puzzle.size
    domains = puzzle.domains
    for _ in range(max_steps):
        if fit >= 1.0:
            break
        rows = conflicted_rows(ind, puzzle)
        rng.shuffle(rows)
        moved = False
        for row in rows:
            best_swap, best_fit = None, fit
            for i in range(n):
                for j in range(i + 1, n):
                    if not swap_allowed(ind[row], row, i, j, domains):
                        continue
                    ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                    new_fit = compute_fitness(ind, puzzle, counter)
                    ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                    if new_fit > best_fit:
                        best_fit, best_swap = new_fit, (i, j)
            if best_swap is not None:
                i, j = best_swap
                ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                fit = best_fit
                moved = True
                break
        if not moved:
            break
    return ind, fit


@pytest.mark.parametrize("fixture, size", [("puzzle4", 4), ("puzzle6", 6), ("puzzle9", 9)])
def test_pruned_local_search_finds_exactly_the_same_result_with_fewer_evaluations(request, fixture, size):
    puzzle = request.getfixturevalue(fixture)
    pruned_total = full_total = 0
    for seed in range(25):
        ind = random_individual(size, random.Random(seed), puzzle.domains)
        fit = compute_fitness(ind, puzzle)
        pruned_counter, full_counter = {"evaluations": 0}, {"evaluations": 0}
        a, fit_a = hill_climb([row[:] for row in ind], fit, puzzle, 20, random.Random(seed), pruned_counter)
        b, fit_b = full_hill_climb([row[:] for row in ind], fit, puzzle, 20, random.Random(seed), full_counter)
        assert (a, fit_a) == (b, fit_b), "pruning must not change which moves are made"
        assert pruned_counter["evaluations"] <= full_counter["evaluations"]
        pruned_total += pruned_counter["evaluations"]
        full_total += full_counter["evaluations"]
    assert pruned_total < full_total


def test_hill_climbing_with_a_hand_checked_example(puzzle6):
    # two values of row 3 are swapped; the climb must find a better individual and keep rows legal
    broken = [row[:] for row in SOLUTION_6]
    broken[3][0], broken[3][5] = broken[3][5], broken[3][0]
    before = compute_fitness(broken, puzzle6)
    fixed, after = hill_climb(broken, before, puzzle6, 20, random.Random(0))
    assert after > before and is_permutation_rows(fixed, 6)
    assert after == compute_fitness(fixed, puzzle6)


# ---- from test_algorithms_all.py ----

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
