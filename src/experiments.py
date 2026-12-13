"""Fair, reproducible comparison of Backtracking, GA, and Memetic.

``experiment_config`` builds a JSON-serialisable config (seeds, budgets,
parameters).  ``run_experiments`` runs every algorithm on every puzzle with the
same evaluation budget for GA and Memetic and consecutive seeds; returns
(summary, rows).  ``save_results`` writes comparison.csv, trials.csv,
results.json, and optional charts.  No puzzle file is modified.
"""
import argparse
import json
import os
import platform
from datetime import datetime, timezone

import pandas as pd

from src.kenken import load_puzzle_from_json, find_puzzle_path, PuzzleError
from src.backtracking import solve_backtracking
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.metrics import run_trials, summarize, metrics_row
from src.settings import settings_for

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:  # pragma: no cover
    _HAVE_MPL = False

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
    args = parser.parse_args(argv)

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
