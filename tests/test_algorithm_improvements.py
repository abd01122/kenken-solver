"""Tests for the Phase 2 algorithm changes: guided mutation, pruned local search, verification."""
import inspect
import random

import pytest

from src.genetic import (compute_fitness, conflicted_cells, conflicted_rows, mutate, random_individual,
                         solve_ga, swap_allowed)
from src.memetic import hill_climb, solve_memetic
from tests.helpers import SOLUTION_6, is_permutation_rows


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
