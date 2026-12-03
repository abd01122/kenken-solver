import os
import random
from src.kenken import load_puzzle_from_json
from src.memetic import solve_memetic, local_search
from src.genetic import random_individual, compute_fitness

PUZZLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles")


def load(name):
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
    puzzle = load("4x4_easy.json")
    assert run_memetic(puzzle, 3, pop_size=30, generations=100) >= 0.99


def test_memetic_6x6():
    puzzle = load("6x6_medium.json")
    assert run_memetic(puzzle, 3, pop_size=50, generations=100) >= 0.99


def test_local_search_does_not_make_it_worse():
    random.seed(1)
    puzzle = load("6x6_medium.json")
    ind = random_individual(6)
    before = compute_fitness(ind, puzzle)
    ind = local_search(ind, puzzle)
    assert compute_fitness(ind, puzzle) >= before
