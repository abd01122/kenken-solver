"""Entry point for the KenKen solver.

- ``python main.py``          -> launch the Tkinter desktop GUI ("KenKen Solver")
- ``python main.py --cli ...`` -> original command-line interface (unchanged args)

CLI args (all preserved): --puzzle, --algo {backtracking,ga,memetic}, --verbose,
--generations, --pop-size.
"""
import argparse
import os
import sys

from src.kenken import load_puzzle_from_json
from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.metrics import run_with_metrics

BASE = os.path.dirname(os.path.abspath(__file__))


def find_puzzle(name):
    if os.path.exists(name):
        return name
    path = os.path.join(BASE, "data", "puzzles", name + ".json")
    if os.path.exists(path):
        return path
    path = os.path.join(BASE, name)
    if os.path.exists(path):
        return path
    raise SystemExit("puzzle not found: " + name)


def cli_main(argv=None):
    """Original command-line interface; reachable via ``python main.py --cli``."""
    parser = argparse.ArgumentParser(description="KenKen puzzle solver")
    parser.add_argument("--puzzle", default="4x4_easy")
    parser.add_argument("--algo", choices=["backtracking", "ga", "memetic"],
                        default="backtracking")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--pop-size", type=int, default=None)
    args = parser.parse_args(argv)

    puzzle = load_puzzle_from_json(find_puzzle(args.puzzle))
    kwargs = {}
    if args.algo == "backtracking":
        solver = solve_backtracking
        name = "Backtracking"
    else:
        if args.algo == "ga":
            solver = solve_ga
            name = "GA"
        else:
            solver = solve_memetic
            name = "Memetic"
        kwargs["verbose"] = args.verbose
        if args.generations is not None:
            kwargs["generations"] = args.generations
        if args.pop_size is not None:
            kwargs["pop_size"] = args.pop_size

    metrics = run_with_metrics(name, solver, puzzle, **kwargs)

    print("Solution:")
    if metrics.solved and metrics.solution is not None:
        for row in metrics.solution:
            print(" ".join(str(v) for v in row))
    else:
        print(puzzle)  # original fallback; puzzle itself is never modified
    print()
    print("Algorithm:", metrics.algorithm)
    print("Puzzle size:", str(metrics.puzzle_size) + "x" + str(metrics.puzzle_size))
    print("Solved:", metrics.solved)
    print("Time (s):", metrics.time_seconds)
    print("Fitness:", metrics.fitness)
    print("Iterations:", metrics.iterations)
    return metrics


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--cli":
        return cli_main(argv[1:])
    # default: launch the Tkinter desktop GUI
    from src.ui import main as gui_main
    return gui_main()


if __name__ == "__main__":
    main()
