"""Tests for the GA operator options added for the discussion experiments."""
import random

import pytest

from src.genetic import (inversion_mutation, one_point_row_crossover,
                         random_individual, roulette_selection, solve_ga)
from src.kenken import load_puzzle_from_json
from src.memetic import solve_memetic
import os

PUZZLE = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles", "4x4_easy.json")


def _is_permutation_grid(grid, n):
    return all(sorted(row) == list(range(1, n + 1)) for row in grid)


def test_one_point_crossover_keeps_rows_as_permutations():
    rng = random.Random(3)
    a = random_individual(6, rng)
    b = random_individual(6, rng)
    for _ in range(50):
        child = one_point_row_crossover(a, b, rng)
        assert _is_permutation_grid(child, 6)
        # every row comes from one of the parents, in order
        assert all(child[r] in (a[r], b[r]) for r in range(6))


def test_inversion_mutation_keeps_rows_as_permutations():
    rng = random.Random(7)
    ind = random_individual(6, rng)
    for _ in range(50):
        inversion_mutation(ind, 1.0, rng)
        assert _is_permutation_grid(ind, 6)


def test_roulette_prefers_fitter_individuals():
    rng = random.Random(1)
    pop = ["bad", "good"]
    fits = [-5.0, 1.0]
    picks = [roulette_selection(pop, fits, rng) for _ in range(500)]
    assert picks.count("good") > picks.count("bad")


@pytest.mark.parametrize("option", [
    {"selection": "roulette"},
    {"crossover_method": "one_point"},
    {"mutation": "inversion"},
    {"mutation": "swap_uniform"},
    {"survivor": "mu_plus_lambda"},
])
def test_ga_options_return_valid_solutions(option):
    puzzle = load_puzzle_from_json(PUZZLE)
    best, fitness, _ = solve_ga(puzzle, pop_size=100, generations=200, seed=1,
                                max_evaluations=20000, **option)
    assert fitness <= 1.0
    if fitness >= 0.9999:
        assert puzzle.is_solution(best)


def test_unknown_option_is_rejected():
    puzzle = load_puzzle_from_json(PUZZLE)
    with pytest.raises(ValueError):
        solve_ga(puzzle, selection="bogus")


def test_memetic_runs_with_local_search_off():
    puzzle = load_puzzle_from_json(PUZZLE)
    best, fitness, _ = solve_memetic(puzzle, pop_size=30, generations=50, seed=2,
                                     local_search_rate=0.0, max_evaluations=5000)
    assert fitness <= 1.0
