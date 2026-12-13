"""Tests merged from test_experiments.py, test_metrics.py.

- Tests for experiments.py: configuration, fairness, reproducibility and saved files.
- Tests for metrics.py: what is measured, and that it is measured honestly.
"""

import json
import math
import os
import pandas as pd
import pytest
from src import experiments
from src.backtracking import solve_backtracking
from src.experiments import (ALGORITHMS, deterministic_rows, experiment_config, run_experiments,
                             save_results)
from src.experiments import settings_for
from src.genetic import solve_ga
from src.kenken import puzzle_to_dict
from src.memetic import solve_memetic
from src.metrics import metrics_row, run_trials, run_with_metrics, summarize, wilson_interval
from tests.helpers import SOLUTION_4
from tests.helpers import generate_puzzle


# ---- from test_experiments.py ----

QUIET = dict(log=lambda *_: None)


def quick_run(puzzles=("4x4_easy",), trials=3, seed=0, **kwargs):
    return run_experiments(list(puzzles), trials=trials, base_seed=seed, bt_runs=2, quick=True,
                           **QUIET, **kwargs)


# ---------- configuration ----------

def test_config_records_seeds_budgets_and_parameters():
    cfg = experiment_config(["4x4_easy", "6x6_medium"], trials=5, base_seed=100, bt_runs=2)
    assert cfg["seeds"] == [100, 101, 102, 103, 104] and cfg["base_seed"] == 100
    assert [p["name"] for p in cfg["puzzles"]] == ["4x4_easy", "6x6_medium"]
    small, medium = cfg["puzzles"]
    assert small["evaluation_budget"] == settings_for(4)["budget"]
    assert medium["evaluation_budget"] == settings_for(6)["budget"]
    assert medium["algorithms"]["GA"]["runs"] == medium["algorithms"]["Memetic"]["runs"] == 5
    assert medium["algorithms"]["Backtracking"]["runs"] == 2


def test_ga_and_memetic_get_exactly_the_same_budget_and_limit():
    cfg = experiment_config(["6x6_medium"], time_limit=7.5)
    algos = cfg["puzzles"][0]["algorithms"]
    for key in ("max_evaluations", "time_limit", "generations"):
        assert algos["GA"]["params"][key] == algos["Memetic"]["params"][key]
    assert algos["Backtracking"]["params"]["time_limit"] == 7.5


def test_quick_mode_shrinks_the_budget_for_both():
    full = experiment_config(["6x6_medium"])["puzzles"][0]["evaluation_budget"]
    quick = experiment_config(["6x6_medium"], quick=True)["puzzles"][0]["evaluation_budget"]
    assert quick == full // 5


def test_config_is_plain_json_data():
    cfg = experiment_config(["4x4_easy"], time_limit=2.0)
    assert json.loads(json.dumps(cfg)) == cfg


# ---------- running ----------

def test_every_algorithm_runs_on_every_puzzle_with_the_right_number_of_runs():
    summary, rows = quick_run(["4x4_easy", "6x6_medium"], trials=3)
    assert [(s["puzzle"], s["algorithm"]) for s in summary] == [
        (p, a) for p in ("4x4_easy", "6x6_medium") for a in ALGORITHMS]
    counts = {(s["puzzle"], s["algorithm"]): s["trials"] for s in summary}
    assert counts[("4x4_easy", "Backtracking")] == 2
    assert counts[("6x6_medium", "GA")] == counts[("6x6_medium", "Memetic")] == 3
    assert len(rows) == 2 * (2 + 3 + 3)


def test_seeds_in_the_rows_follow_the_base_seed():
    _, rows = quick_run(trials=3, seed=40)
    for algo in ("GA", "Memetic"):
        assert [r["seed"] for r in rows if r["algorithm"] == algo] == [40, 41, 42]
    assert all(r["seed"] is None or pd.isna(r["seed"]) for r in rows if r["algorithm"] == "Backtracking")


def test_every_evolutionary_run_respects_the_shared_budget():
    cfg = experiment_config(["6x6_medium"], trials=3, quick=True)
    budget = cfg["puzzles"][0]["evaluation_budget"]
    _, rows = run_experiments(config=cfg, **QUIET)
    for r in rows:
        if r["algorithm"] != "Backtracking":
            assert r["evaluations"] < budget + 8000, "only the last generation may go over"


def test_solved_runs_are_verified_and_unsolved_runs_are_not_counted():
    summary, rows = quick_run(["6x6_medium"], trials=3)
    for r in rows:
        assert r["solved"] == (r["best_fitness"] == 1.0)
    assert all(s["reported_but_invalid"] == 0 for s in summary)
    for s in summary:
        assert s["solved_runs"] == sum(1 for r in rows if r["algorithm"] == s["algorithm"] and r["solved"])


def test_backtracking_is_exact_and_deterministic():
    summary, rows = quick_run(["6x6_medium"], trials=1)
    bt = [r for r in rows if r["algorithm"] == "Backtracking"]
    assert all(r["solved"] for r in bt) and len(set(r["nodes"] for r in bt)) == 1


def test_effort_columns_only_exist_for_the_algorithms_that_have_them():
    summary, _ = quick_run()
    by = {s["algorithm"]: s for s in summary}
    assert by["Backtracking"]["avg_nodes"] is not None and by["Backtracking"]["avg_evaluations"] is None
    for algo in ("GA", "Memetic"):
        assert by[algo]["avg_nodes"] is None and by[algo]["avg_evaluations"] > 0
        assert by[algo]["avg_constraint_checks"] is None
        assert by[algo]["evaluation_budget"] == by["GA"]["evaluation_budget"]


def test_repeating_an_experiment_gives_identical_numbers_apart_from_time():
    cfg = experiment_config(["4x4_easy", "6x6_medium"], trials=3, base_seed=7, bt_runs=2, quick=True)
    _, first = run_experiments(config=cfg, **QUIET)
    _, second = run_experiments(config=cfg, **QUIET)
    assert deterministic_rows(first) == deterministic_rows(second)
    assert "time_seconds" not in deterministic_rows(first)[0]


def test_a_different_base_seed_changes_the_evolutionary_runs():
    _, a = quick_run(["6x6_medium"], trials=3, seed=0)
    _, b = quick_run(["6x6_medium"], trials=3, seed=1000)
    assert deterministic_rows(a) != deterministic_rows(b)


def test_experiments_do_not_change_the_puzzle_files(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(puzzle_to_dict(generate_puzzle(4, 2)[0])))
    before = path.read_text()
    summary, _ = run_experiments([str(path)], trials=2, bt_runs=1, quick=True, **QUIET)
    assert path.read_text() == before
    assert {s["puzzle"] for s in summary} == {"mine"}
    assert all(s["solved_runs"] >= 0 for s in summary)


def test_custom_puzzle_by_path_is_solved_by_backtracking(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps(puzzle_to_dict(generate_puzzle(4, 1)[0])))
    summary, _ = run_experiments([str(path)], trials=2, bt_runs=1, quick=True, **QUIET)
    assert next(s for s in summary if s["algorithm"] == "Backtracking")["success_rate"] == 1.0


def test_an_unsolvable_puzzle_is_reported_as_unsolved_by_everyone(tmp_path, unsolvable4):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(puzzle_to_dict(unsolvable4)))
    summary, rows = run_experiments([str(path)], trials=2, bt_runs=1, quick=True, **QUIET)
    assert all(s["success_rate"] == 0.0 for s in summary)
    assert all(r["stopped_by"] == "no solution" for r in rows if r["algorithm"] == "Backtracking")


# ---------- saved files ----------

@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    cfg = experiment_config(["4x4_easy"], trials=3, base_seed=2, bt_runs=2, quick=True)
    summary, rows = run_experiments(config=cfg, **QUIET)
    summary_df, runs_df = save_results(summary, rows, str(out), cfg, charts=False)
    return out, cfg, summary, rows, summary_df, runs_df


def test_csv_files_match_the_returned_numbers(saved):
    out, _, summary, rows, _, _ = saved
    comparison = pd.read_csv(out / "comparison.csv")
    trials = pd.read_csv(out / "trials.csv")
    assert len(comparison) == len(summary) == 3 and len(trials) == len(rows) == 2 + 3 + 3
    assert list(comparison["algorithm"]) == ALGORITHMS
    assert list(trials["solved"]) == [r["solved"] for r in rows]


def test_json_file_holds_config_environment_summary_and_every_run(saved):
    out, cfg, summary, rows, _, _ = saved
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert set(data) == {"environment", "config", "summary", "runs"}
    assert data["config"] == cfg
    assert data["config"]["seeds"] == [2, 3, 4]
    assert {"python", "platform", "pandas", "created_utc"} <= set(data["environment"])
    assert len(data["summary"]) == 3 and len(data["runs"]) == 8
    assert [r["algorithm"] for r in data["runs"]] == [r["algorithm"] for r in rows]
    ga = next(s for s in data["summary"] if s["algorithm"] == "GA")
    assert ga["avg_nodes"] is None, "missing values are null in the JSON, not NaN"
    assert "NaN" not in (out / "results.json").read_text()


def test_charts_are_written_when_requested(tmp_path):
    summary, rows = quick_run(trials=2)
    save_results(summary, rows, str(tmp_path), None, charts=True)
    for name in ("time_comparison.png", "success_rate.png", "results.json"):
        assert os.path.getsize(tmp_path / name) > 0


def test_save_creates_the_output_folder(tmp_path):
    summary, rows = quick_run(trials=2)
    target = tmp_path / "new" / "deeper"
    save_results(summary, rows, str(target), None, charts=False)
    assert (target / "comparison.csv").exists()


def test_command_line_run_writes_all_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["experiments", "--puzzles", "4x4_easy", "--trials", "2", "--bt-runs", "1",
                                     "--quick", "--no-charts", "--seed", "9", "--out", str(tmp_path)])
    experiments.main()
    text = capsys.readouterr().out
    assert "do not compare across algorithms" in text and "seeds 9 to 10" in text
    for name in ("comparison.csv", "trials.csv", "results.json"):
        assert (tmp_path / name).exists()
    assert not (tmp_path / "success_rate.png").exists()
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert saved["config"]["time_limit"] == 30.0


def test_command_line_rejects_an_invalid_puzzle_file(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"size": 4, "cages": []}))
    monkeypatch.setattr("sys.argv", ["experiments", "--puzzles", str(bad), "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as info:
        experiments.main()
    assert "Invalid puzzle" in str(info.value)


# ---- from test_metrics.py ----

GA_KW = dict(pop_size=40, generations=10 ** 6, max_evaluations=3000)
MA_KW = dict(pop_size=20, generations=10 ** 6, max_evaluations=3000)


def test_backtracking_metrics(puzzle4):
    m = run_with_metrics("Backtracking", solve_backtracking, puzzle4, "4x4")
    assert m.solved and m.reported_solved and m.puzzle == "4x4" and m.puzzle_size == 4
    assert m.solution == SOLUTION_4
    assert m.nodes > 0 and m.constraint_checks > 0 and m.backtracks >= 0
    assert m.evaluations is None and m.generations is None and m.restarts is None
    assert m.fitness == 1.0 and m.stopped_by == "solved" and m.time_seconds >= 0


@pytest.mark.parametrize("solver, kwargs", [(solve_ga, GA_KW), (solve_memetic, MA_KW)])
def test_evolutionary_metrics(puzzle6, solver, kwargs):
    m = run_with_metrics("X", solver, puzzle6, "6x6", seed=3, **kwargs)
    assert m.seed == 3
    assert m.evaluations > 0 and m.generations > 0 and m.restarts >= 0
    assert m.nodes is None and m.backtracks is None
    assert m.constraint_checks is None, "constraint checks are a backtracking measure"
    assert len(m.history) == len(m.eval_history) > 0
    assert 0.0 < m.fitness <= 1.0
    assert m.solved == (m.fitness == 1.0)
    assert m.reported_solved == m.solved


def test_the_puzzle_that_is_passed_in_is_never_changed(puzzle4):
    for solver, kwargs in ((solve_backtracking, {}), (solve_ga, GA_KW), (solve_memetic, MA_KW)):
        run_with_metrics("X", solver, puzzle4, **kwargs)
        assert all(v == 0 for row in puzzle4.grid for v in row)


def test_every_run_gets_a_fresh_copy_of_the_puzzle(puzzle4):
    seen = []

    def spy(work, stats=None, **kwargs):
        seen.append(work)
        work.grid[0][0] = 4
        return False

    run_with_metrics("spy", spy, puzzle4)
    run_with_metrics("spy", spy, puzzle4)
    assert seen[0] is not seen[1] and seen[0] is not puzzle4
    assert all(v == 0 for row in puzzle4.grid for v in row)


def test_a_false_claim_is_not_counted_as_solved(puzzle4):
    def liar(work, stats=None, **kwargs):
        return [[1, 1, 1, 1]] * 4, 1.0, [1.0]

    m = run_with_metrics("liar", liar, puzzle4)
    assert m.reported_solved and not m.solved
    assert summarize([m])["reported_but_invalid"] == 1
    assert summarize([m])["success_rate"] == 0.0


def test_a_backtracking_claim_is_checked_too(puzzle4):
    def liar(work, stats=None, **kwargs):
        return True

    m = run_with_metrics("liar", liar, puzzle4)
    assert m.reported_solved and not m.solved and m.solution is None


def test_unsolvable_puzzle_is_reported_as_not_solved(unsolvable4):
    m = run_with_metrics("Backtracking", solve_backtracking, unsolvable4)
    assert not m.solved and m.stopped_by == "no solution" and m.nodes > 0


def test_a_search_limit_is_reported_as_limit_reached(puzzle9):
    m = run_with_metrics("Backtracking", solve_backtracking, puzzle9, max_nodes=5)
    assert not m.solved and m.stopped_by == "limit reached"


def test_trials_use_consecutive_seeds_for_stochastic_solvers(puzzle6):
    runs = run_trials("GA", solve_ga, puzzle6, 4, 10, "p", **GA_KW)
    assert [r.seed for r in runs] == [10, 11, 12, 13]
    assert len(set(id(r) for r in runs)) == 4


def test_backtracking_trials_have_no_seed_and_identical_search(puzzle6):
    runs = run_trials("Backtracking", solve_backtracking, puzzle6, 3, 5, "p")
    assert all(r.seed is None for r in runs)
    assert len(set((r.nodes, r.backtracks, r.constraint_checks) for r in runs)) == 1


def test_same_seed_same_numbers_apart_from_time(puzzle6):
    def numbers(m):
        row = metrics_row(m)
        row.pop("time_seconds")
        return row, m.history, m.eval_history, m.solution

    a = run_with_metrics("GA", solve_ga, puzzle6, seed=5, **GA_KW)
    b = run_with_metrics("GA", solve_ga, puzzle6, seed=5, **GA_KW)
    c = run_with_metrics("GA", solve_ga, puzzle6, seed=6, **GA_KW)
    assert numbers(a) == numbers(b)
    assert numbers(a) != numbers(c)


def test_metrics_row_is_flat_and_has_no_grids_or_curves(puzzle4):
    row = metrics_row(run_with_metrics("Backtracking", solve_backtracking, puzzle4, "4x4"))
    assert all(not isinstance(v, (list, dict)) for v in row.values())
    for key in ("puzzle", "algorithm", "seed", "solved", "reported_solved", "time_seconds",
                "best_fitness", "nodes", "evaluations", "generations", "constraint_checks"):
        assert key in row
    assert "iterations" not in row and "generations" in row and "nodes" in row


# ---------- summaries ----------

def fake(solved, time, fitness=None, evaluations=None, nodes=None):
    from src.metrics import Metrics
    return Metrics(algorithm="A", solved=solved, time_seconds=time,
                   fitness=fitness if fitness is not None else (1.0 if solved else 0.5),
                   puzzle_size=4, puzzle="p", reported_solved=solved,
                   evaluations=evaluations, nodes=nodes,
                   generations=None if evaluations is None else 2)


def test_summary_averages_by_hand():
    runs = [fake(True, 1.0, 1.0, 100), fake(False, 3.0, 0.8, 400), fake(True, 2.0, 1.0, 200),
            fake(False, 6.0, 0.6, 400)]
    s = summarize(runs)
    assert s["trials"] == 4 and s["solved_runs"] == 2 and s["success_rate"] == 0.5
    assert s["avg_time"] == 3.0 and s["median_time"] == 2.5
    assert s["min_time"] == 1.0 and s["max_time"] == 6.0
    assert s["std_time"] == round(math.sqrt(((2) ** 2 + 0 + 1 + 9) / 4), 4)
    assert s["avg_time_solved"] == 1.5
    assert s["avg_best_fitness"] == 0.85 and s["max_best_fitness"] == 1.0 and s["min_best_fitness"] == 0.6
    assert s["avg_evaluations"] == 275.0 and s["avg_evaluations_solved"] == 150.0
    assert s["avg_nodes"] is None and s["avg_backtracks"] is None
    assert s["reported_but_invalid"] == 0


def test_summary_with_no_solved_run_has_no_solved_time():
    s = summarize([fake(False, 1.0), fake(False, 2.0)])
    assert s["success_rate"] == 0.0 and s["avg_time_solved"] is None
    assert s["avg_evaluations_solved"] is None


def test_summary_of_a_single_run_has_zero_deviation():
    assert summarize([fake(True, 0.5)])["std_time"] == 0.0


def test_ga_and_backtracking_summaries_keep_their_own_effort_columns(puzzle4):
    bt = summarize(run_trials("Backtracking", solve_backtracking, puzzle4, 2))
    ga = summarize(run_trials("GA", solve_ga, puzzle4, 2, 0, **GA_KW))
    assert bt["avg_nodes"] == 16.0 and bt["avg_evaluations"] is None and bt["avg_generations"] is None
    assert ga["avg_nodes"] is None and ga["avg_evaluations"] > 0 and ga["avg_generations"] > 0
    assert ga["avg_constraint_checks"] is None


# ---------- confidence interval ----------

def test_wilson_interval_known_values():
    low, high = wilson_interval(5, 10)
    assert (low, high) == (0.2366, 0.7634)
    assert wilson_interval(0, 10)[0] == 0.0 and wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_wilson_interval_gets_narrower_with_more_trials():
    small = wilson_interval(5, 10)
    big = wilson_interval(50, 100)
    assert big[1] - big[0] < small[1] - small[0]
    assert all(low <= 0.5 <= high for low, high in (small, big))
