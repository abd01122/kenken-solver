"""Checks that do not trust the solver code: brute force over all Latin squares and a separate cage rule."""
import itertools
import random

import pytest

from src.backtracking import count_solutions, solve_backtracking
from src.genetic import compute_fitness, random_individual
from tests.helpers import SOLUTION_4, SOLUTION_6, cage, generate_puzzle, make_puzzle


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
