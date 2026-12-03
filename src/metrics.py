"""Run a solver and collect honest metrics.

The solver's own claim is recorded as ``reported_solved``; ``solved`` is
*independently verified* with :meth:`KenKenPuzzle.solved_with`.  ``fitness`` is
1.0 iff solved.  The puzzle passed in is never modified: every run uses a
fresh reset copy.  Backtracking reports nodes/backtracks/constraint_checks;
evolutionary solvers report evaluations/generations/restarts + fitness curves.
``time_seconds`` is measured wall time; ``stopped_by`` says why it stopped.
"""
import time
from dataclasses import dataclass, field, asdict


@dataclass
class Metrics:
    algorithm: str
    solved: bool
    time_seconds: float
    fitness: float
    puzzle_size: int
    puzzle: str = ""
    reported_solved: bool = False
    seed: object = None
    nodes: object = None
    backtracks: object = None
    constraint_checks: object = None
    evaluations: object = None
    generations: object = None
    restarts: object = None
    history: list = field(default_factory=list)
    eval_history: list = field(default_factory=list)
    solution: object = None
    stopped_by: str = ""
    iterations: int = 0


def _is_evolutionary_result(result):
    return isinstance(result, tuple) and len(result) == 3


def run_with_metrics(algorithm, solver, puzzle, puzzle_name="", seed=None, **kwargs):
    """Run ``solver`` on a fresh copy of ``puzzle`` and return :class:`Metrics`."""
    work = puzzle.copy()
    work.reset()
    stats = {}
    start = time.monotonic()
    try:
        result = solver(work, stats=stats, seed=seed, **kwargs)
    finally:
        elapsed = time.monotonic() - start

    solution = None
    reported_solved = False
    reported_fitness = 0.0
    history = list(stats.get("history", []))
    eval_history = list(stats.get("eval_history", []))

    if _is_evolutionary_result(result):
        best, fitness, hist = result
        solution = [row[:] for row in best] if best is not None else None
        reported_fitness = float(fitness)
        reported_solved = reported_fitness >= 0.9999
        if hist is not None and not history:
            history = list(hist)
    else:
        reported_solved = bool(result)
        # solution is whatever the solver left in the working grid
        solution = [row[:] for row in work.grid]
        reported_fitness = 1.0 if reported_solved else 0.0

    solved = puzzle.is_solution(solution) if solution is not None else False
    fitness = 1.0 if solved else min(max(reported_fitness, 1e-4), 0.9999)
    if solved:
        fitness = 1.0
        stopped_by = "solved"
    else:
        stopped_by = stats.get("stopped_by", "")

    is_bt = not _is_evolutionary_result(result)
    return Metrics(
        algorithm=algorithm,
        solved=solved,
        time_seconds=round(elapsed, 4),
        fitness=round(fitness, 4),
        puzzle_size=puzzle.size,
        puzzle=puzzle_name,
        reported_solved=bool(reported_solved),
        seed=seed,
        nodes=stats.get("nodes") if is_bt else None,
        backtracks=stats.get("backtracks") if is_bt else None,
        constraint_checks=stats.get("constraint_checks") if is_bt else None,
        evaluations=None if is_bt else stats.get("evaluations", 0),
        generations=None if is_bt else stats.get("generations", len(history)),
        restarts=None if is_bt else stats.get("restarts", 0),
        history=history,
        eval_history=eval_history,
        solution=[row[:] for row in solution] if solved else None,
        stopped_by=stopped_by,
        iterations=(stats.get("nodes", puzzle.steps) if is_bt else len(history)),
    )


def run_trials(algorithm, solver, puzzle, trials, base_seed=0, puzzle_name="", **kwargs):
    """Run ``trials`` times; evolutionary solvers use consecutive seeds.

    Backtracking (algorithm == "Backtracking") is deterministic, uses no seed,
    and is not passed one.
    """
    runs = []
    seedless = algorithm == "Backtracking"
    for i in range(trials):
        seed = None if seedless else base_seed + i
        if seedless:
            runs.append(run_with_metrics(algorithm, solver, puzzle, puzzle_name, **kwargs))
        else:
            runs.append(run_with_metrics(algorithm, solver, puzzle, puzzle_name,
                                         seed=seed, **kwargs))
    return runs


def metrics_row(m):
    """Flat dict (no lists/dicts/grids) for tables and CSV."""
    row = asdict(m)
    row.pop("history", None)
    row.pop("eval_history", None)
    row.pop("solution", None)
    row.pop("iterations", None)
    row["best_fitness"] = m.fitness
    row["success"] = m.solved
    return row


def _mean(values):
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals)) if vals else None


def _std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    return (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5


def wilson_interval(successes, trials, z=1.96):
    """Wilson score confidence interval for a proportion; rounded to 4 dp."""
    if trials <= 0:
        return (0.0, 0.0)
    phat = successes / trials
    denom = 1 + z * z / trials
    center = (phat + z * z / (2 * trials)) / denom
    half = (z * ((phat * (1 - phat) + z * z / (4 * trials)) / trials) ** 0.5) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return (round(low, 4), round(high, 4))


def summarize(runs):
    """Summary statistics for a list of :class:`Metrics`."""
    runs = list(runs)
    trials = len(runs)
    solved_runs = sum(1 for r in runs if r.solved)
    times = [r.time_seconds for r in runs]
    times_solved = [r.time_seconds for r in runs if r.solved]
    fits = [r.fitness for r in runs]
    evals = [r.evaluations for r in runs if r.evaluations is not None]
    evals_solved = [r.evaluations for r in runs if r.solved and r.evaluations is not None]
    nodes = [r.nodes for r in runs if r.nodes is not None]
    backtracks = [r.backtracks for r in runs if r.backtracks is not None]
    checks = [r.constraint_checks for r in runs if r.constraint_checks is not None]
    gens = [r.generations for r in runs if r.generations is not None]
    ci_low, ci_high = wilson_interval(solved_runs, trials)
    avg_time = (sum(times) / trials) if trials else None
    sorted_times = sorted(times)
    if trials == 0:
        median = None
    elif trials % 2 == 1:
        median = sorted_times[trials // 2]
    else:
        median = (sorted_times[trials // 2 - 1] + sorted_times[trials // 2]) / 2
    return {
        "trials": trials,
        "solved_runs": solved_runs,
        "success_rate": round(solved_runs / trials, 4) if trials else 0.0,
        "success_ci_low": ci_low,
        "success_ci_high": ci_high,
        "avg_time": round(avg_time, 4) if avg_time is not None else None,
        "median_time": round(median, 4) if median is not None else None,
        "min_time": round(min(times), 4) if times else None,
        "max_time": round(max(times), 4) if times else None,
        "std_time": round(_std(times), 4) if _std(times) is not None else 0.0,
        "avg_time_solved": round(_mean(times_solved), 4) if times_solved else None,
        "avg_best_fitness": round(_mean(fits), 4) if fits else None,
        "max_best_fitness": round(max(fits), 4) if fits else None,
        "min_best_fitness": round(min(fits), 4) if fits else None,
        "avg_evaluations": round(_mean(evals), 4) if evals else None,
        "avg_evaluations_solved": round(_mean(evals_solved), 4) if evals_solved else None,
        "avg_nodes": round(_mean(nodes), 4) if nodes else None,
        "avg_backtracks": round(_mean(backtracks), 4) if backtracks else None,
        "avg_constraint_checks": round(_mean(checks), 4) if checks else None,
        "avg_generations": round(_mean(gens), 4) if gens else None,
        "avg_restarts": round(_mean([r.restarts for r in runs if r.restarts is not None]), 4)
        if any(r.restarts is not None for r in runs) else None,
        "reported_but_invalid": sum(1 for r in runs if r.reported_solved and not r.solved),
    }
