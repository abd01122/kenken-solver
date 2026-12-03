import os
import random
from src.kenken import load_puzzle_from_json
from src.genetic import solve_ga, compute_fitness

PUZZLE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "puzzles")


def load(name):
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name))


def run_ga(puzzle, tries, **kwargs):
    best_fitness = -1
    for seed in range(tries):
        random.seed(seed)
        best, fitness, history = solve_ga(puzzle, **kwargs)
        best_fitness = max(best_fitness, fitness)
        if fitness >= 0.99:
            break
    return best_fitness


def test_ga_4x4():
    puzzle = load("4x4_easy.json")
    assert run_ga(puzzle, 3, pop_size=100, generations=200) >= 0.99


def test_ga_6x6():
    puzzle = load("6x6_medium.json")
    assert run_ga(puzzle, 6, pop_size=300, generations=500) >= 0.99


def test_fitness_of_known_solution():
    puzzle = load("6x6_medium.json")
    solution = [[5, 6, 3, 4, 1, 2],
                [6, 1, 4, 5, 2, 3],
                [4, 5, 2, 3, 6, 1],
                [3, 4, 1, 2, 5, 6],
                [2, 3, 6, 1, 4, 5],
                [1, 2, 5, 6, 3, 4]]
    assert compute_fitness(solution, puzzle) == 1.0
