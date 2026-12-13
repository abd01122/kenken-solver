"""Discussion experiments: how each design choice affects GA and Memetic.

Each experiment changes ONE factor and keeps every other factor at its
baseline value, so the effect of that factor can be read directly.  Every
setting runs with the same seeds and the same evaluation budget.

Outputs (default folder ``data/results/discussion``):
  sensitivity_runs.csv      one row per run
  sensitivity_summary.csv   one row per setting (aggregated)
  sensitivity_summary.md    the summary table used in the discussion
  generation_history.csv    best and average fitness per generation (baseline runs)
  GA_performance.png        GA best/average fitness per generation (baseline)
  MA_performance.png        MA best/average fitness per generation (baseline)
  sensitivity_ga.png, sensitivity_ma.png   success rate per setting

Run:  python -m src.sensitivity            (full run, about 10 minutes)
      python -m src.sensitivity --quick    (2 seeds, for a smoke test)
"""
import argparse
import csv
import os
import statistics
import time

from src.kenken import load_puzzle_from_json
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.settings import settings_for

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:  # pragma: no cover
    _HAVE_MPL = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLE_DIR = os.path.join(ROOT, "data", "puzzles")
OUT_DIR = os.path.join(ROOT, "data", "results", "discussion")
PUZZLES = ["4x4_easy", "6x6_medium"]
TIME_LIMIT = 30.0

# Baseline GA: the same defaults as src/genetic.py, with a 500-generation cap.
GA_BASE = dict(pop_size=100, generations=500, mutation_rate=0.15, elitism=2,
               tournament_size=3, patience=30, guided_mutation=True,
               selection="tournament", crossover_method="row", mutation="swap",
               survivor="generational")

# Baseline Memetic: the GA settings above plus the local-search defaults.
MA_BASE = dict(pop_size=50, generations=500, mutation_rate=0.15, elitism=2,
               tournament_size=3, patience=20, guided_mutation=False,
               local_search_rate=0.2, local_search_steps=5, local_search_freq=1)


def _ga_settings():
    """(experiment, setting label, parameter overrides) for the GA."""
    return [
        ("Parent selection", "Tournament k=3 (baseline)", {}),
        ("Parent selection", "Tournament k=2", {"tournament_size": 2}),
        ("Parent selection", "Roulette wheel", {"selection": "roulette"}),
        ("Crossover", "Row-wise uniform (baseline)", {}),
        ("Crossover", "One-point on rows", {"crossover_method": "one_point"}),
        ("Mutation", "Swap, guided (baseline)", {}),
        ("Mutation", "Swap, uniform", {"guided_mutation": False}),
        ("Mutation", "Inversion inside a row", {"mutation": "inversion"}),
        ("Mutation rate", "Rate 0.15 (baseline)", {}),
        ("Mutation rate", "Rate 0.05", {"mutation_rate": 0.05}),
        ("Mutation rate", "Rate 0.30", {"mutation_rate": 0.30}),
        ("Population size", "Population 100 (baseline)", {}),
        ("Population size", "Population 50", {"pop_size": 50}),
        ("Population size", "Population 200", {"pop_size": 200}),
        ("Elitism / survivors", "Elitism 2 (baseline)", {}),
        ("Elitism / survivors", "Elitism 0", {"elitism": 0}),
        ("Elitism / survivors", "Elitism 10", {"elitism": 10}),
        ("Elitism / survivors", "Mu + lambda survivors", {"survivor": "mu_plus_lambda"}),
    ]


def _ma_settings():
    """(experiment, setting label, overrides) for the Memetic algorithm.

    Mu+lambda survivor selection exists only for the GA, so MA has no survivor row.
    """
    return [
        ("Parent selection", "Tournament k=3 (baseline)", {}),
        ("Parent selection", "Tournament k=2", {"tournament_size": 2}),
        ("Parent selection", "Roulette wheel", {"selection": "roulette"}),
        ("Crossover", "Row-wise uniform (baseline)", {}),
        ("Crossover", "One-point on rows", {"crossover_method": "one_point"}),
        ("Mutation", "Swap, uniform (baseline)", {}),
        ("Mutation", "Swap, guided", {"guided_mutation": True}),
        ("Mutation", "Inversion inside a row", {"mutation": "inversion"}),
        ("Mutation rate", "Rate 0.15 (baseline)", {}),
        ("Mutation rate", "Rate 0.15 (baseline)", {}),
        ("Mutation rate", "Rate 0.05", {"mutation_rate": 0.05}),
        ("Mutation rate", "Rate 0.30", {"mutation_rate": 0.30}),
        ("Population size", "Population 50 (baseline)", {}),
        ("Population size", "Population 30", {"pop_size": 30}),
        ("Population size", "Population 100", {"pop_size": 100}),
        ("Elitism / survivors", "Elitism 2 (baseline)", {}),
        ("Elitism / survivors", "Elitism 2 (baseline)", {}),
        ("Elitism / survivors", "Elitism 0", {"elitism": 0}),
        ("Elitism / survivors", "Elitism 10", {"elitism": 10}),
        ("Local search", "Local search rate 0.2 (baseline)", {}),
        ("Local search", "Local search off (rate 0)", {"local_search_rate": 0.0}),
        ("Local search", "Local search on every child (rate 1.0)", {"local_search_rate": 1.0}),
        ("Local search", "Local search 20 steps", {"local_search_steps": 20}),
    ]


# The one row per algorithm whose per-generation history is saved for the plots.
HISTORY_ROWS = {("GA", "Tournament k=3 (baseline)"), ("MA", "Local search rate 0.2 (baseline)")}


def _budget(size):
    return settings_for(size)["budget"]


def _run(algorithm, puzzle, params, seed, budget, collect_history=False):
    """Run one solver; returns a dict of metrics (and history if requested)."""
    events = []

    def on_progress(event):
        if event.event_type == "generation" and collect_history:
            events.append({
                "generation": event.details.get("generation"),
                "best_fitness": event.details.get("best_fitness"),
                "average_fitness": event.details.get("average_fitness"),
                "evaluations": event.details.get("evaluations"),
            })

    work = puzzle.copy()
    work.reset()
    kwargs = dict(params, seed=seed, max_evaluations=budget, time_limit=TIME_LIMIT)
    stats = {}
    start = time.perf_counter()
    if algorithm == "GA":
        best, fitness, _ = solve_ga(work, stats=stats, on_progress=on_progress, **kwargs)
    else:
        best, fitness, _ = solve_memetic(work, stats=stats, on_progress=on_progress, **kwargs)
    elapsed = time.perf_counter() - start
    solved = best is not None and work.is_solution(best)
    return {
        "solved": solved,
        "final_fitness": 1.0 if solved else float(fitness),
        "time": elapsed,
        "generations": stats.get("generations", 0),
        "evaluations": stats.get("evaluations", 0),
        "stopped_by": stats.get("stopped_by", ""),
        "history": events,
    }


def run_sweep(seeds, log=print):
    """Run every setting on every puzzle; returns (run_rows, history_rows)."""
    run_rows, history_rows = [], []
    for puzzle_name in PUZZLES:
        puzzle = load_puzzle_from_json(os.path.join(PUZZLE_DIR, puzzle_name + ".json"))
        budget = _budget(puzzle.size)
        plans = [("GA", _ga_settings(), GA_BASE), ("MA", _ma_settings(), MA_BASE)]
        for algorithm, settings, base in plans:
            for experiment, label, overrides in settings:
                params = dict(base, **overrides)
                collect_here = (algorithm, label) in HISTORY_ROWS
                for seed in seeds:
                    collect = collect_here
                    result = _run(algorithm, puzzle, params, seed, budget, collect)
                    run_rows.append({
                        "puzzle": puzzle_name, "algorithm": algorithm,
                        "experiment": experiment, "setting": label, "seed": seed,
                        "solved": result["solved"],
                        "final_fitness": round(result["final_fitness"], 4),
                        "time_s": round(result["time"], 4),
                        "generations": result["generations"],
                        "evaluations": result["evaluations"],
                        "stopped_by": result["stopped_by"],
                    })
                    if collect:
                        for event in result["history"]:
                            history_rows.append(dict(event, puzzle=puzzle_name,
                                                     algorithm=algorithm, seed=seed))
                log("%s %s | %s done" % (puzzle_name, algorithm, label))
    return run_rows, history_rows


def summarize(run_rows):
    """Aggregate per (puzzle, algorithm, setting); Fisher exact p-value vs baseline."""
    from scipy.stats import fisher_exact

    groups = {}
    for row in run_rows:
        key = (row["puzzle"], row["algorithm"], row["experiment"], row["setting"])
        groups.setdefault(key, []).append(row)

    def counts(rows):
        return sum(1 for r in rows if r["solved"]), len(rows)

    baselines = {}
    for (puzzle, algorithm, experiment, setting), rows in groups.items():
        if "(baseline)" in setting:
            baselines[(puzzle, algorithm, experiment)] = counts(rows)

    summary = []
    for (puzzle, algorithm, experiment, setting), rows in groups.items():
        solved_rows = [r for r in rows if r["solved"]]
        n = len(rows)
        base = baselines.get((puzzle, algorithm, experiment))
        if base is None or "(baseline)" in setting:
            p_value = ""
        else:
            solved_alt, n_alt = counts(rows)
            solved_base, n_base = base
            table = [[solved_alt, n_alt - solved_alt], [solved_base, n_base - solved_base]]
            p_value = round(float(fisher_exact(table)[1]), 4)
        summary.append({
            "p_value_vs_baseline": p_value,
            "puzzle": puzzle,
            "algorithm": algorithm,
            "experiment": experiment,
            "setting": setting,
            "runs": n,
            "success_rate": round(len(solved_rows) / n, 3),
            "avg_final_fitness": round(statistics.mean(r["final_fitness"] for r in rows), 3),
            "avg_evaluations": round(statistics.mean(r["evaluations"] for r in rows), 1),
            "avg_evaluations_solved": (round(statistics.mean(r["evaluations"] for r in solved_rows), 1)
                                       if solved_rows else ""),
            "avg_time_s": round(statistics.mean(r["time_s"] for r in rows), 4),
        })
    return summary


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(summary, path, seeds):
    lines = ["# Discussion experiments", "",
             "One factor changes per row; all other factors stay at the baseline.",
             "Fisher p-value: two-sided exact test of success counts against the baseline row of the same experiment.",
             "Each setting runs with seeds %s and the same evaluation budget "
             "(4x4: %d, 6x6: %d); time limit %.0f s."
             % (", ".join(str(s) for s in seeds), _budget(4), _budget(6), TIME_LIMIT),
             ""]
    for puzzle in PUZZLES:
        for algorithm in ("GA", "MA"):
            rows = [r for r in summary if r["puzzle"] == puzzle and r["algorithm"] == algorithm]
            if not rows:
                continue
            lines += ["## %s on %s" % (algorithm, puzzle), "",
                      "| Experiment | Setting | Success rate | Fisher p vs baseline | Avg final best fitness | Avg evaluations | Avg evaluations (solved runs) | Avg time (s) |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"]
            for r in rows:
                p = r["p_value_vs_baseline"]
                lines.append("| %s | %s | %.0f%% | %s | %.3f | %.0f | %s | %.3f |" % (
                    r["experiment"], r["setting"], r["success_rate"] * 100,
                    "baseline" if p == "" and "(baseline)" in r["setting"] else (p if p != "" else "-"),
                    r["avg_final_fitness"], r["avg_evaluations"],
                    r["avg_evaluations_solved"] if r["avg_evaluations_solved"] != "" else "-",
                    r["avg_time_s"]))
            lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _plot_history(history_rows, algorithm, path):
    if not _HAVE_MPL:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for puzzle in PUZZLES:
        rows = [r for r in history_rows if r["algorithm"] == algorithm and r["puzzle"] == puzzle]
        if not rows:
            continue
        by_gen = {}
        for r in rows:
            by_gen.setdefault(r["generation"], []).append(r)
        gens = sorted(by_gen)
        best = [statistics.mean(x["best_fitness"] for x in by_gen[g]) for g in gens]
        avg = [statistics.mean(x["average_fitness"] for x in by_gen[g]) for g in gens]
        line, = ax.plot(gens, best, label="%s: best fitness" % puzzle)
        ax.plot(gens, avg, linestyle="--", color=line.get_color(),
                label="%s: average fitness" % puzzle)
    ax.set_xlabel("generation")
    ax.set_ylabel("fitness (1.0 = solution)")
    ax.set_title("%s performance per generation (baseline, mean over seeds)" % algorithm)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_success(summary, algorithm, path):
    if not _HAVE_MPL:
        return
    rows = [r for r in summary if r["algorithm"] == algorithm]
    if not rows:
        return
    fig, axes = plt.subplots(1, len(PUZZLES), figsize=(14, 6), sharey=True)
    for ax, puzzle in zip(axes, PUZZLES):
        sub = [r for r in rows if r["puzzle"] == puzzle]
        ax.barh([r["setting"] for r in sub], [r["success_rate"] for r in sub])
        ax.set_xlim(0, 1)
        ax.set_title("%s on %s" % (algorithm, puzzle))
        ax.set_xlabel("success rate")
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Discussion experiments for GA and MA")
    parser.add_argument("--seeds", type=int, default=10, help="runs per setting")
    parser.add_argument("--quick", action="store_true", help="2 seeds for a smoke test")
    parser.add_argument("--out", default=OUT_DIR)
    args = parser.parse_args(argv)
    seeds = list(range(2 if args.quick else args.seeds))

    os.makedirs(args.out, exist_ok=True)
    run_rows, history_rows = run_sweep(seeds, log=print)
    summary = summarize(run_rows)

    _write_csv(os.path.join(args.out, "sensitivity_runs.csv"), run_rows)
    _write_csv(os.path.join(args.out, "sensitivity_summary.csv"), summary)
    _write_csv(os.path.join(args.out, "generation_history.csv"), history_rows)
    write_markdown(summary, os.path.join(args.out, "sensitivity_summary.md"), seeds)
    _plot_history(history_rows, "GA", os.path.join(args.out, "GA_performance.png"))
    _plot_history(history_rows, "MA", os.path.join(args.out, "MA_performance.png"))
    _plot_success(summary, "GA", os.path.join(args.out, "sensitivity_ga.png"))
    _plot_success(summary, "MA", os.path.join(args.out, "sensitivity_ma.png"))
    print("saved to", args.out)


if __name__ == "__main__":
    main()
