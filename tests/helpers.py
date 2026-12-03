"""Shared helpers for the tests: puzzle files, small builders and a random puzzle generator."""
import os
import random

from src.kenken import load_puzzle_from_json, puzzle_from_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLE_DIR = os.path.join(ROOT, "data", "puzzles")

SOLUTION_4 = [[2, 1, 3, 4],
              [3, 2, 4, 1],
              [4, 3, 1, 2],
              [1, 4, 2, 3]]

SOLUTION_6 = [[5, 6, 3, 4, 1, 2],
              [6, 1, 4, 5, 2, 3],
              [4, 5, 2, 3, 6, 1],
              [3, 4, 1, 2, 5, 6],
              [2, 3, 6, 1, 4, 5],
              [1, 2, 5, 6, 3, 4]]

# The 4x4 puzzle with one cage changed to 2/ . Every cage is possible on its own,
# but the whole puzzle has no solution, and the solver has to search to find out.
UNSOLVABLE_4 = {
    "size": 4,
    "cages": [
        {"cells": [[0, 0], [1, 0]], "operation": "-", "target": 1},
        {"cells": [[0, 1], [0, 2]], "operation": "+", "target": 4},
        {"cells": [[0, 3], [1, 3]], "operation": "/", "target": 2},
        {"cells": [[1, 1], [2, 1]], "operation": "*", "target": 6},
        {"cells": [[1, 2], [2, 2]], "operation": "*", "target": 4},
        {"cells": [[2, 0], [3, 0]], "operation": "+", "target": 5},
        {"cells": [[2, 3], [3, 3]], "operation": "-", "target": 1},
        {"cells": [[3, 1], [3, 2]], "operation": "+", "target": 6},
    ],
}


def load(name):
    """Load one of the puzzle files that ship with the project."""
    return load_puzzle_from_json(os.path.join(PUZZLE_DIR, name + ".json"))


def cage(cells, operation, target):
    return {"cells": [list(cell) for cell in cells], "operation": operation, "target": target}


def single(row, col, target):
    return cage([(row, col)], "=", target)


def make_puzzle(size, cages):
    return puzzle_from_dict({"size": size, "cages": cages})


def latin_square(size, rng):
    """A random Latin square (rows and columns are permutations of 1..size)."""
    base = [[(r + c) % size + 1 for c in range(size)] for r in range(size)]
    rows = list(range(size))
    cols = list(range(size))
    rng.shuffle(rows)
    rng.shuffle(cols)
    return [[base[r][c] for c in cols] for r in rows]


def generate_puzzle(size, seed, max_cage=3):
    """Build a random valid puzzle from a random Latin square.

    Returns (puzzle, solution). The square is always a solution of the puzzle
    (the puzzle may have other solutions too). The same seed gives the same puzzle.
    """
    rng = random.Random(seed)
    solution = latin_square(size, rng)
    cells = [(r, c) for r in range(size) for c in range(size)]
    rng.shuffle(cells)
    owner = {}
    groups = []
    for start in cells:
        if start in owner:
            continue
        group = [start]
        owner[start] = len(groups)
        wanted = rng.randint(1, max_cage)
        while len(group) < wanted:
            options = []
            for r, c in group:
                for nxt in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                    if 0 <= nxt[0] < size and 0 <= nxt[1] < size and nxt not in owner:
                        options.append(nxt)
            if not options:
                break
            chosen = rng.choice(options)
            owner[chosen] = len(groups)
            group.append(chosen)
        groups.append(group)
    cages = []
    for group in groups:
        values = [solution[r][c] for r, c in group]
        if len(group) == 1:
            operation, target = "=", values[0]
        elif len(group) == 2:
            big, small = max(values), min(values)
            choices = ["+", "*", "-"] + (["/"] if big % small == 0 else [])
            operation = rng.choice(choices)
            target = {"+": big + small, "*": big * small, "-": big - small,
                      "/": big // small}[operation]
        else:
            operation = rng.choice(["+", "*"])
            target = sum(values)
            if operation == "*":
                target = 1
                for v in values:
                    target *= v
        cages.append(cage(sorted(group), operation, target))
    return make_puzzle(size, cages), solution


def is_permutation_rows(grid, size):
    return all(sorted(row) == list(range(1, size + 1)) for row in grid)
