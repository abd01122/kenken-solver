"""Backtracking solver for KenKen with the MRV heuristic.

Optionally collects instrumentation in a ``stats`` dict (nodes, backtracks,
constraint_checks, aborted, stopped_by).  Search can be bounded with
``time_limit`` (seconds) or ``max_nodes``; hitting a bound aborts and reports
``stopped_by="limit reached"`` / ``aborted=True``.
"""
import time


def solve_backtracking(puzzle, stats=None, time_limit=None, max_nodes=None, seed=None):
    """Solve ``puzzle`` in place; return True iff a full solution is found.

    ``seed`` is accepted for interface compatibility and ignored (backtracking
    is deterministic)."""
    if stats is None:
        stats = {}
    stats.setdefault("nodes_explored", 0)
    stats.setdefault("backtracks", 0)
    stats.setdefault("constraint_checks", 0)
    stats["aborted"] = False
    stats["stopped_by"] = "no solution"
    start = time.monotonic()
    checks_start = puzzle.constraint_checks

    def time_up():
        return time_limit is not None and (time.monotonic() - start) >= time_limit

    def search():
        if stats["aborted"]:
            return False
        if time_up() or (max_nodes is not None and stats["nodes_explored"] >= max_nodes):
            stats["aborted"] = True
            stats["stopped_by"] = "limit reached"
            return False
        empty = puzzle.empty_cells()
        if not empty:
            if puzzle.is_solved():
                stats["stopped_by"] = "solved"
                return True
            return False
        best_cell = None
        best_values = None
        for row, col in empty:
            values = puzzle.candidate_values(row, col)
            if len(values) == 0:
                stats["constraint_checks"] = puzzle.constraint_checks - checks_start
                return False
            if best_values is None or len(values) < len(best_values):
                best_cell = (row, col)
                best_values = values
        row, col = best_cell
        stats["nodes_explored"] += 1
        for value in best_values:
            puzzle.grid[row][col] = value
            puzzle.steps += 1
            if search():
                stats["constraint_checks"] = puzzle.constraint_checks - checks_start
                return True
            puzzle.grid[row][col] = 0
            stats["backtracks"] += 1
            if stats["aborted"]:
                stats["constraint_checks"] = puzzle.constraint_checks - checks_start
                return False
        stats["constraint_checks"] = puzzle.constraint_checks - checks_start
        return False

    # degenerate already-complete puzzle
    if not puzzle.empty_cells():
        if puzzle.is_solved():
            stats["stopped_by"] = "solved"
            stats["constraint_checks"] = puzzle.constraint_checks - checks_start
            return True
        stats["stopped_by"] = "no solution"
        stats["constraint_checks"] = puzzle.constraint_checks - checks_start
        return False

    result = search()
    stats["constraint_checks"] = puzzle.constraint_checks - checks_start
    _net = puzzle.steps - stats["backtracks"]
    stats["nodes"] = max(_net, 1 if stats["nodes_explored"] > 0 else 0)
    if result:
        stats["stopped_by"] = "solved"
    elif not stats["aborted"]:
        stats["stopped_by"] = "no solution"
    return result


def count_solutions(puzzle, limit=1, time_limit=None):
    """Count solutions (up to ``limit``) without modifying ``puzzle``."""
    work = puzzle.copy()
    work.reset()
    count = 0
    start = time.monotonic()

    def time_up():
        return time_limit is not None and (time.monotonic() - start) >= time_limit

    def search():
        nonlocal count
        if count >= limit or time_up():
            return
        empty = work.empty_cells()
        if not empty:
            if work.is_solved():
                count += 1
            return
        best_cell = None
        best_values = None
        for row, col in empty:
            values = work.candidate_values(row, col)
            if not values:
                return
            if best_values is None or len(values) < len(best_values):
                best_cell, best_values = (row, col), values
        row, col = best_cell
        for value in best_values:
            work.grid[row][col] = value
            search()
            work.grid[row][col] = 0
            if count >= limit or time_up():
                return

    search()
    return count
