"""Memetic algorithm for KenKen: the GA plus hill-climbing local search.

Extends :mod:`src.genetic`; global population-based exploration is combined
with individual learning (local refinement).  ``hill_climb`` is the pruned
local search; ``local_search`` is retained for backwards compatibility.
"""
import random
import time

from src.genetic import (random_individual, compute_fitness, _is_perfect,
                         tournament_selection, crossover, mutate,
                         conflicted_cells, conflicted_rows, swap_allowed,
                         roulette_selection, one_point_row_crossover,
                         inversion_mutation, SELECTIONS, CROSSOVERS, MUTATIONS)
from src.progress import make_progress


def hill_climb(ind, fit, puzzle, max_steps, rng, counter=None, trace=None):
    """Pruned first-improvement hill climbing by row swaps.

    Scans conflicted rows in shuffled order; applies the best domain-preserving
    swap in a row; stops at a local optimum or after ``max_steps`` moves.
    Returns (individual, fitness).  ``counter`` counts evaluations.  ``trace``
    (if given) receives the number of improving swaps.  Produces exactly the
    same result as scanning every swap, with fewer evaluations.
    """
    n = puzzle.size
    domains = puzzle.domains
    steps = 0
    for _ in range(max_steps):
        if fit >= 1.0:
            break
        rows = conflicted_rows(ind, puzzle)
        rng.shuffle(rows)
        moved = False
        for row in rows:
            best_swap = None
            best_fit = fit
            hot = {c for (r, c) in conflicted_cells(ind, puzzle) if r == row}
            for i in range(n):
                for j in range(i + 1, n):
                    if not swap_allowed(ind[row], row, i, j, domains):
                        continue
                    # pruning: a swap of two currently-unconflicted cells in a
                    # conflicted row can never strictly improve fitness.
                    if i not in hot and j not in hot:
                        continue
                    ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                    new_fit = compute_fitness(ind, puzzle, counter)
                    ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                    if new_fit > best_fit:
                        best_fit = new_fit
                        best_swap = (i, j)
            if best_swap is not None:
                i, j = best_swap
                ind[row][i], ind[row][j] = ind[row][j], ind[row][i]
                fit = best_fit
                steps += 1
                moved = True
                break
        if not moved:
            break
    if trace is not None:
        trace["steps"] = steps
    return ind, fit


def local_search(ind, puzzle, max_steps=20, rng=None, counter=None):
    """Backwards-compatible local search; never returns worse fitness."""
    rng = rng if rng is not None else random
    before = compute_fitness(ind, puzzle)
    out, fit = hill_climb(ind, before, puzzle, max_steps, rng, counter)
    return out


def solve_memetic(puzzle, pop_size=50, generations=200, mutation_rate=0.15,
                  elitism=2, local_search_freq=1, verbose=False, seed=None,
                  max_evaluations=None, time_limit=None, tournament_size=3,
                  patience=None, guided_mutation=False, local_search_steps=20,
                  local_search_rate=1.0, stats=None, on_progress=None,
                  selection="tournament", crossover_method="row", mutation="swap",
                  **_ignored):
    """Memetic algorithm; returns (best, best_fitness, history).

    GA (selection/crossover/mutation/elitism/restarts) plus periodic local
    search on children (every ``local_search_freq`` generations, applied to a
    ``local_search_rate`` fraction, up to ``local_search_steps`` moves).
    ``guided_mutation`` defaults to False.  Reproducible with ``seed``;
    ``max_evaluations`` / ``time_limit`` bound the search; ``stats`` collects
    evaluations, generations, restarts, history, eval_history, stopped_by.

    ``on_progress`` is optional: when supplied it receives generation and
    final :class:`src.progress.SolverProgress` events (with local-search
    statistics in the generation details).  With ``None`` the solver behaves
    exactly as before.
    """
    for name, value, allowed in (("selection", selection, SELECTIONS),
                                 ("crossover_method", crossover_method, CROSSOVERS),
                                 ("mutation", mutation, MUTATIONS)):
        if value not in allowed:
            raise ValueError("unknown %s %r; choose from %s" % (name, value, allowed))
    n = puzzle.size
    rng = random.Random(seed) if seed is not None else random
    domains = puzzle.domains
    if patience is None:
        patience = 20
    if local_search_freq is None or local_search_freq < 1:
        local_search_freq = 1
    start = time.monotonic()
    evaluations = 0
    restarts = 0
    history = []
    eval_history = []
    stopped_by = "generations"
    counter = {"evaluations": 0}
    local_steps_total = 0

    def emit(event_type, message, grid=None, **details):
        if on_progress is not None:
            on_progress(make_progress(
                event_type, message, grid,
                time.monotonic() - start, **details))

    def fitness(ind):
        nonlocal evaluations
        evaluations += 1
        counter["evaluations"] = evaluations
        return compute_fitness(ind, puzzle)

    def learn(ind):
        nonlocal evaluations, local_steps_total
        cur = compute_fitness(ind, puzzle, counter)
        evaluations = counter["evaluations"]
        if cur >= 1.0:
            return ind
        trace = {}
        out, _ = hill_climb(ind, cur, puzzle, local_search_steps, rng, counter,
                            trace=trace)
        evaluations = counter["evaluations"]
        local_steps_total += trace.get("steps", 0)
        return out

    pop = []
    for _ in range(pop_size):
        ind = random_individual(n, rng, domains)
        if local_search_rate > 0 and rng.random() < local_search_rate:
            ind = learn(ind)
        pop.append(ind)
    best = None
    best_fitness = -2.0
    stuck = 0
    emit("start", "Memetic algorithm started with a population of %d." % pop_size)

    def budget_left():
        if max_evaluations is not None and evaluations >= max_evaluations:
            return False
        if time_limit is not None and (time.monotonic() - start) >= time_limit:
            return False
        return True

    gen = 0
    while gen < generations:
        fits = [fitness(ind) for ind in pop]
        evaluations = counter["evaluations"]
        order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
        top = fits[order[0]]
        if top > best_fitness:
            best_fitness = top
            best = [row[:] for row in pop[order[0]]]
            stuck = 0
        else:
            stuck += 1
        history.append(best_fitness)
        eval_history.append(evaluations)
        if verbose and gen % 20 == 0:
            print("generation", gen, "best fitness", round(best_fitness, 4))
        emit("generation",
             "Generation %d: best fitness %.4f (%d local-search moves)."
             % (gen + 1, best_fitness, local_steps_total),
             best,
             generation=gen + 1,
             best_fitness=best_fitness,
             generation_best_fitness=top,
             average_fitness=sum(fits) / len(fits),
             evaluations=evaluations,
             local_search_steps=local_steps_total,
             restarts=restarts)
        gen += 1
        if _is_perfect(best_fitness):
            stopped_by = "solved"
            break
        if not budget_left():
            stopped_by = ("time limit"
                          if time_limit is not None and (time.monotonic() - start) >= time_limit
                          else "evaluation budget")
            break
        new_pop = [[row[:] for row in pop[i]] for i in order[:elitism]]
        while len(new_pop) < pop_size:
            if selection == "roulette":
                p1 = roulette_selection(pop, fits, rng)
                p2 = roulette_selection(pop, fits, rng)
            else:
                p1 = tournament_selection(pop, fits, tournament_size, rng)
                p2 = tournament_selection(pop, fits, tournament_size, rng)
            if crossover_method == "one_point":
                child = one_point_row_crossover(p1, p2, rng)
            else:
                child = crossover(p1, p2, rng)
            if mutation == "inversion":
                inversion_mutation(child, mutation_rate, rng, domains)
            elif guided_mutation:
                hot = conflicted_rows(child, puzzle)
                mutate(child, mutation_rate, rng, domains, hot_rows=set(hot),
                       hot_factor=1.0, cold_factor=0.5)
            else:
                mutate(child, mutation_rate, rng, domains)
            if gen % local_search_freq == 0 and local_search_rate > 0 \
                    and rng.random() < local_search_rate:
                child = learn(child)
            new_pop.append(child)
            if not budget_left():
                break
        if stuck >= patience:
            restarts += 1
            for i in range(pop_size // 2, len(new_pop)):
                new_pop[i] = random_individual(n, rng, domains)
            stuck = 0
        pop = new_pop
    else:
        stopped_by = "generations"

    if best is None:
        best = random_individual(n, rng, domains)
        best_fitness = compute_fitness(best, puzzle)
    if _is_perfect(best_fitness):
        stopped_by = "solved"
        emit("solution_found", "Solution found.", best)
    else:
        emit("stopped", "Search stopped: %s." % stopped_by, best)

    if stats is not None:
        stats["evaluations"] = evaluations
        stats["generations"] = len(history)
        stats["restarts"] = restarts
        stats["history"] = history
        stats["eval_history"] = eval_history
        stats["stopped_by"] = stopped_by
        stats["seed"] = seed
        stats["fitness"] = best_fitness
    return best, best_fitness, history
