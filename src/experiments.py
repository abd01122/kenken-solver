"""Fair, reproducible comparison of Backtracking, GA, and Memetic.

``experiment_config`` builds a JSON-serialisable config (seeds, budgets,
parameters).  ``run_experiments`` runs every algorithm on every puzzle with the
same evaluation budget for GA and Memetic and consecutive seeds; returns
(summary, rows).  ``save_results`` writes comparison.csv, trials.csv,
results.json, and optional charts.  No puzzle file is modified.

``python -m src.experiments --discussion`` runs the one-factor sweeps used in the
discussion (``run_discussion``): GA and Memetic on 4x4 and 6x6, 10 seeds per setting,
Fisher exact p-values against the baseline, and per-generation plots.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone

import pandas as pd

from src.kenken import load_puzzle_from_json, find_puzzle_path, PuzzleError
from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.metrics import run_trials, summarize, metrics_row

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:  # pragma: no cover
    _HAVE_MPL = False


# ---- Default parameters per grid size (formerly src/settings.py) ----
SETTINGS = {
    "small": {
        "budget": 20000,
        "ga": dict(pop_size=100, generations=200, mutation_rate=0.1, elitism=2,
                   tournament_size=3, patience=15),
        "ma": dict(pop_size=30, generations=100, mutation_rate=0.15, elitism=2,
                   tournament_size=3, patience=20, local_search_steps=20,
                   local_search_rate=1.0, local_search_freq=1),
    },
    "medium": {
        "budget": 100000,
        "ga": dict(pop_size=300, generations=500, mutation_rate=0.05, elitism=2,
                   tournament_size=5, patience=15),
        "ma": dict(pop_size=50, generations=200, mutation_rate=0.15, elitism=2,
                   tournament_size=3, patience=20, local_search_steps=20,
                   local_search_rate=1.0, local_search_freq=1),
    },
    "large": {
        "budget": 200000,
        "ga": dict(pop_size=300, generations=1000, mutation_rate=0.05, elitism=2,
                   tournament_size=5, patience=15),
        "ma": dict(pop_size=30, generations=300, mutation_rate=0.15, elitism=2,
                   tournament_size=3, patience=20, local_search_steps=20,
                   local_search_rate=1.0, local_search_freq=1),
    },
}


def settings_for(size):
    """The parameter set that fits a grid size."""
    if size <= 4:
        return SETTINGS["small"]
    if size <= 6:
        return SETTINGS["medium"]
    return SETTINGS["large"]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGORITHMS = ["Backtracking", "GA", "Memetic"]
_SOLVERS = {"Backtracking": solve_backtracking, "GA": solve_ga, "Memetic": solve_memetic}


def _load_puzzle(ref):
    """Return (puzzle, display_name) for a predefined name or a JSON path."""
    path = ref if os.path.exists(ref) else find_puzzle_path(ref)
    puzzle = load_puzzle_from_json(path)
    name = os.path.splitext(os.path.basename(path))[0]
    return puzzle, name


def experiment_config(puzzles, trials=3, base_seed=0, bt_runs=1, quick=False,
                      time_limit=None, **_ignored):
    """JSON-serialisable experiment configuration."""
    seeds = [base_seed + i for i in range(trials)]
    puzzle_cfgs = []
    for ref in puzzles:
        ref_path = ref if os.path.exists(ref) else find_puzzle_path(ref)
        puzzle, name = _load_puzzle(ref_path)
        size = puzzle.size
        s = settings_for(size)
        budget = s["budget"] // 5 if quick else s["budget"]
        ga = dict(s["ga"])
        ma = dict(s["ma"])
        ga_params = {
            "pop_size": ga.get("pop_size", 100),
            "generations": ga.get("generations", 200),
            "mutation_rate": ga.get("mutation_rate", 0.1),
            "elitism": ga.get("elitism", 2),
            "tournament_size": ga.get("tournament_size", 3),
            "patience": ga.get("patience", 15),
            "max_evaluations": budget,
            "time_limit": time_limit,
        }
        ma_params = {
            "pop_size": ma.get("pop_size", 30),
            "generations": ga.get("generations", ma.get("generations", 100)),
            "mutation_rate": ma.get("mutation_rate", 0.15),
            "elitism": ma.get("elitism", 2),
            "tournament_size": ma.get("tournament_size", 3),
            "patience": ma.get("patience", 20),
            "local_search_steps": ma.get("local_search_steps", 20),
            "local_search_rate": ma.get("local_search_rate", 1.0),
            "local_search_freq": ma.get("local_search_freq", 1),
            "max_evaluations": budget,
            "time_limit": time_limit,
        }
        puzzle_cfgs.append({
            "name": name,
            "path": os.path.abspath(ref_path),
            "size": size,
            "evaluation_budget": budget,
            "algorithms": {
                "Backtracking": {"runs": bt_runs, "params": {"time_limit": time_limit}},
                "GA": {"runs": trials, "params": ga_params},
                "Memetic": {"runs": trials, "params": ma_params},
            },
        })
    return {
        "base_seed": base_seed,
        "seeds": seeds,
        "trials": trials,
        "bt_runs": bt_runs,
        "quick": quick,
        "time_limit": time_limit,
        "puzzles": puzzle_cfgs,
        "algorithms": list(ALGORITHMS),
    }


def _clean_params(algo, params):
    """Drop keys a solver doesn't accept; keep budgets identical for GA/MA."""
    params = dict(params or {})
    params.pop("generations_limit", None)
    if algo == "Backtracking":
        return {"time_limit": params.get("time_limit")}
    return params


def run_experiments(puzzles=None, trials=3, base_seed=0, bt_runs=1, quick=False,
                    time_limit=30.0, config=None, log=print, **_ignored):
    """Run all three algorithms; returns (summary, rows)."""
    if config is None:
        if puzzles is None:
            puzzles = ["4x4_easy", "6x6_medium", "9x9_hard"]
        config = experiment_config(puzzles, trials=trials, base_seed=base_seed,
                                   bt_runs=bt_runs, quick=quick, time_limit=time_limit)
    summary = []
    rows = []
    base_seed = config.get("base_seed", 0)
    for pcfg in config["puzzles"]:
        ref = pcfg.get("path") or pcfg["name"]
        puzzle, _name = _load_puzzle(ref)
        name = pcfg["name"]
        budget = pcfg.get("evaluation_budget", settings_for(puzzle.size)["budget"])
        for algo in ALGORITHMS:
            acfg = pcfg["algorithms"][algo]
            n_runs = acfg["runs"]
            params = _clean_params(algo, acfg.get("params"))
            solver = _SOLVERS[algo]
            if log:
                log("running %s on %s" % (algo, name))
            seedless = algo == "Backtracking"
            runs = run_trials(algo, solver, puzzle, n_runs,
                              base_seed=base_seed, puzzle_name=name, **params)
            s = summarize(runs)
            s["puzzle"] = name
            s["algorithm"] = algo
            s["evaluation_budget"] = budget if not seedless else 0
            summary.append(s)
            for r in runs:
                rows.append(metrics_row(r))
    return summary, rows


def deterministic_rows(rows):
    """Rows without timing, for reproducibility checks."""
    out = []
    for r in rows:
        r = dict(r)
        r.pop("time_seconds", None)
        out.append(r)
    return out


def save_results(summary, rows, out_dir, config=None, charts=True):
    """Write comparison.csv, trials.csv, results.json (+ charts)."""
    os.makedirs(out_dir, exist_ok=True)
    summary_df = pd.DataFrame(summary)
    runs_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(out_dir, "comparison.csv"), index=False)
    runs_df.to_csv(os.path.join(out_dir, "trials.csv"), index=False)

    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if obj is None:
            return None
        if isinstance(obj, float) and obj != obj:  # NaN
            return None
        return obj

    try:
        import pandas as _pd
        if not runs_df.empty:
            runs_clean = json.loads(runs_df.where(pd.notnull(runs_df), None).to_json(orient="records"))
        else:
            runs_clean = []
    except Exception:
        runs_clean = [clean(r) for r in rows]

    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    payload = {
        "environment": env,
        "config": clean(config),
        "summary": clean(summary),
        "runs": clean(rows),
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    if charts and _HAVE_MPL:
        _write_charts(summary_df, os.path.join(out_dir, "time_comparison.png"),
                      os.path.join(out_dir, "success_rate.png"))
    return summary_df, runs_df


def _write_charts(summary_df, time_path, success_path):
    if summary_df.empty:
        return
    try:
        df = summary_df.copy()
        order = [a for a in ALGORITHMS if a in set(df["algorithm"])]
        # time chart
        t = df.pivot_table(index="puzzle", columns="algorithm", values="avg_time", aggfunc="mean")
        t = t.reindex(columns=[c for c in order if c in t.columns])
        ax = t.plot(kind="bar")
        ax.set_ylabel("time (seconds)")
        ax.set_xlabel("puzzle")
        ax.set_title("Solving time per algorithm")
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(time_path)
        plt.close(fig)
        # success-rate chart
        s = df.pivot_table(index="puzzle", columns="algorithm", values="success_rate", aggfunc="mean")
        s = s.reindex(columns=[c for c in order if c in s.columns])
        ax = s.plot(kind="bar")
        ax.set_ylabel("success rate")
        ax.set_xlabel("puzzle")
        ax.set_title("Success rate per algorithm")
        ax.set_ylim(0, 1)
        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(success_path)
        plt.close(fig)
    except Exception:
        pass


# ---- Discussion sweep (formerly src/sensitivity.py) ----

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


def summarize_settings(run_rows):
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


def run_discussion(seeds, out=OUT_DIR):
    """Run the one-factor discussion sweep and write its outputs to ``out``."""
    os.makedirs(out, exist_ok=True)
    run_rows, history_rows = run_sweep(seeds, log=print)
    summary = summarize_settings(run_rows)
    _write_csv(os.path.join(out, "sensitivity_runs.csv"), run_rows)
    _write_csv(os.path.join(out, "generation_history.csv"), history_rows)
    write_markdown(summary, os.path.join(out, "sensitivity_summary.md"), seeds)
    _plot_history(history_rows, "GA", os.path.join(out, "GA_performance.png"))
    _plot_history(history_rows, "MA", os.path.join(out, "MA_performance.png"))
    _plot_success(summary, "GA", os.path.join(out, "sensitivity_ga.png"))
    _plot_success(summary, "MA", os.path.join(out, "sensitivity_ma.png"))
    print("saved to", out)


def main(argv=None):
    parser = argparse.ArgumentParser(description="KenKen algorithm comparison")
    parser.add_argument("--puzzles", nargs="+", default=["4x4_easy", "6x6_medium", "9x9_hard"])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--bt-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--out", default=os.path.join(ROOT, "data", "results"))
    parser.add_argument("--time-limit", type=float, default=30.0)
    parser.add_argument("--discussion", action="store_true",
                        help="run the one-factor GA/MA discussion sweep instead")
    parser.add_argument("--seeds", type=int, default=10, help="discussion: runs per setting")
    args = parser.parse_args(argv)

    if args.discussion:
        seeds = list(range(2 if args.quick else args.seeds))
        run_discussion(seeds, out=os.path.join(args.out, "discussion"))
        return

    # validate puzzle files early
    for ref in args.puzzles:
        try:
            _load_puzzle(ref)
        except PuzzleError as e:
            raise SystemExit("Invalid puzzle %s: %s" % (ref, e))

    try:
        config = experiment_config(args.puzzles, trials=args.trials, base_seed=args.seed,
                                   bt_runs=args.bt_runs, quick=args.quick, time_limit=args.time_limit)
    except PuzzleError as e:
        raise SystemExit("Invalid puzzle: %s" % e)

    summary, rows = run_experiments(config=config, log=lambda *_: None)
    save_results(summary, rows, args.out, config, charts=not args.no_charts)

    seeds = config["seeds"]
    print("Note: GA and Memetic share one evaluation budget; "
          "Backtracking has no evaluation budget — do not compare across algorithms on raw work.")
    print("trials: %d, seeds %d to %d" % (args.trials, seeds[0], seeds[-1]))
    print()
    print(pd.DataFrame(summary).to_string(index=False))
    print()
    print("saved results to", args.out)


if __name__ == "__main__":
    main()
