"""Genetic algorithm for KenKen. Each individual is a list of row permutations.

An individual is a list of N rows, each a permutation of 1..N (so rows are
always valid); the evolutionary process reduces column duplicates and cage
violations.  ``compute_fitness`` returns exactly 1.0 iff the individual is a
full valid solution, always in (0, 1].  Everything is reproducible with
``seed``; when no seed is given the module-level ``random`` is used.
"""
import random
import time

from src.kenken import check_values
from src.progress import make_progress


def _rng(rng):
    return rng if rng is not None else random


# ---------- chromosome construction ----------

def _row_with_domains(n, rng, allowed):
    """One permutation of 1..n where cell c holds a value in allowed[c]."""
    order = list(range(n))
    # simple backtracking assignment honouring per-cell domains
    chosen = [None] * n
    used = [False] * (n + 1)

    def place(c):
        if c == n:
            return True
        values = list(allowed[c])
        rng.shuffle(values)
        for v in values:
            if not used[v]:
                chosen[c] = v
                used[v] = True
                if place(c + 1):
                    return True
                used[v] = False
                chosen[c] = None
        return False

    if place(0):
        return chosen
    # fallback: plain shuffled permutation
    row = list(range(1, n + 1))
    rng.shuffle(row)
    return row


def random_individual(size, rng=None, domains=None):
    """Random individual: N shuffled rows, each a permutation of 1..N.

    ``rng`` is a ``random.Random`` (or None for the global generator).
    ``domains`` optionally maps (row, col) -> allowed values; each cell is then
    kept inside its domain where a row permutation allows.
    """
    rng = _rng(rng)
    ind = []
    for r in range(size):
        if domains is None:
            row = list(range(1, size + 1))
            rng.shuffle(row)
            ind.append(row)
        else:
            allowed = [list(domains.get((r, c), range(1, size + 1))) or list(range(1, size + 1))
                       for c in range(size)]
            ind.append(_row_with_domains(size, rng, allowed))
    return ind


# ---------- fitness and violations ----------

def _cage_ok(cage, ind):
    return check_values([ind[r][c] for r, c in cage.cells], cage.operation, cage.target)


def conflicted_cells(ind, puzzle):
    """Cells inside any violation: unsatisfied cages or row/column duplicates."""
    n = puzzle.size
    bad = set()
    for cage in puzzle.cages:
        if not _cage_ok(cage, ind):
            bad.update(tuple(cell) for cell in cage.cells)
    for r in range(n):
        seen = {}
        for c in range(n):
            v = ind[r][c]
            seen.setdefault(v, []).append(c)
        for v, cols in seen.items():
            if len(cols) > 1:
                for c in cols:
                    bad.add((r, c))
    for c in range(n):
        seen = {}
        for r in range(n):
            v = ind[r][c]
            seen.setdefault(v, []).append(r)
        for v, rows in seen.items():
            if len(rows) > 1:
                for r in rows:
                    bad.add((r, c))
    return bad


def conflicted_rows(ind, puzzle):
    """Sorted row indices that contain at least one conflicted cell."""
    return sorted(set(r for r, c in conflicted_cells(ind, puzzle)))


def compute_fitness(ind, puzzle, counter=None):
    """Fitness; exactly 1.0 iff ``ind`` is a full valid solution.

    Original scale: satisfied-cage ratio minus column-duplicate fraction.
    = (satisfied / num_cages) - (column duplicates)/(n*n).
    If ``counter`` is a dict, its "evaluations" key is incremented by 1.
    """
    if counter is not None:
        counter["evaluations"] = counter.get("evaluations", 0) + 1
    n = puzzle.size
    num_cages = len(puzzle.cages) or 1
    satisfied = sum(1 for cage in puzzle.cages if _cage_ok(cage, ind))
    ratio = satisfied / num_cages
    dups = 0
    for c in range(n):
        column = [ind[r][c] for r in range(n)]
        dups += n - len(set(column))
    return ratio - dups / (n * n)


def _is_perfect(fitness):
    return fitness >= 0.9999


# ---------- selection / crossover / mutation ----------

def tournament_selection(pop, fits, k=3, rng=None):
    rng = _rng(rng)
    k = max(1, min(k, len(pop)))
    picks = rng.sample(range(len(pop)), k)
    best = max(picks, key=lambda i: fits[i])
    return pop[best]


def crossover(parent1, parent2, rng=None):
    """Row-wise uniform crossover; each row is inherited whole."""
    rng = _rng(rng)
    child = []
    for r in range(len(parent1)):
        if rng.random() < 0.5:
            child.append(parent1[r][:])
        else:
            child.append(parent2[r][:])
    return child


def roulette_selection(pop, fits, rng=None):
    """Fitness-proportional (roulette wheel) parent selection.

    Fitness values are shifted so the worst individual still has a small
    chance; higher fitness means a larger slice of the wheel.
    """
    rng = _rng(rng)
    lowest = min(fits)
    weights = [f - lowest + 1e-6 for f in fits]
    return rng.choices(pop, weights=weights, k=1)[0]


def one_point_row_crossover(parent1, parent2, rng=None):
    """One-point crossover on rows: rows before a random cut come from parent 1,
    the rest from parent 2.  Rows stay whole, so they stay permutations."""
    rng = _rng(rng)
    n = len(parent1)
    cut = rng.randint(1, n - 1) if n > 1 else n
    return [parent1[r][:] if r < cut else parent2[r][:] for r in range(n)]


def inversion_mutation(ind, rate, rng=None, domains=None):
    """With probability ``rate`` per row, reverse a random segment of that row.

    A reversal is skipped when it would move a value outside its cell domain.
    """
    rng = _rng(rng)
    n = len(ind)
    for r in range(n):
        if rng.random() >= rate or n < 2:
            continue
        i, j = sorted(rng.sample(range(n), 2))
        reversed_row = ind[r][:i] + ind[r][i:j + 1][::-1] + ind[r][j + 1:]
        if domains is not None and any(
                reversed_row[c] not in domains.get((r, c), range(1, n + 1))
                for c in range(i, j + 1)):
            continue
        ind[r] = reversed_row
    return ind


SELECTIONS = ("tournament", "roulette")
CROSSOVERS = ("row", "one_point")
MUTATIONS = ("swap", "swap_uniform", "inversion")
SURVIVORS = ("generational", "mu_plus_lambda")


def swap_allowed(row_values, row, i, j, domains):
    """Would swapping i,j keep both cells inside their allowed domains?"""
    if domains is None:
        return True
    n = len(row_values)
    swapped = row_values[:]
    swapped[i], swapped[j] = swapped[j], swapped[i]
    di = domains.get((row, i), range(1, n + 1)) if hasattr(domains, "get") else range(1, n + 1)
    dj = domains.get((row, j), range(1, n + 1)) if hasattr(domains, "get") else range(1, n + 1)
    return swapped[i] in di and swapped[j] in dj


def mutate(ind, rate, rng=None, domains=None, hot_rows=None,
           hot_factor=1.0, cold_factor=1.0):
    """In-place row swaps.  Keeps rows as permutations; preserves domains.

    Without ``hot_rows`` this is the original uniform mutation.  With
    ``hot_rows`` (a set of row indices), hot rows mutate at rate*hot_factor and
    other rows at rate*cold_factor (guided mutation).  Swaps that would move a
    value outside its cell domain are skipped.
    """
    rng = _rng(rng)
    n = len(ind)
    for r in range(n):
        row = ind[r]
        if hot_rows is None:
            eff_rate = rate
        else:
            eff_rate = rate * (hot_factor if r in hot_rows else cold_factor)
        if rng.random() < eff_rate:
            # try a few times to find a domain-preserving swap
            for _ in range(8):
                i, j = rng.sample(range(n), 2)
                if swap_allowed(row, r, i, j, domains):
                    row[i], row[j] = row[j], row[i]
                    break
    return ind


# ---------- GA driver ----------

def solve_ga(puzzle, pop_size=100, generations=500, mutation_rate=0.15,
             elitism=2, verbose=False, seed=None, max_evaluations=None,
             time_limit=None, tournament_size=3, patience=None,
             guided_mutation=True, stats=None, on_progress=None,
             selection="tournament", crossover_method="row", mutation="swap",
             survivor="generational", **_ignored):
    """Genetic algorithm; returns (best, best_fitness, history).

    Operator options (defaults reproduce the original GA):
      selection        "tournament" (size ``tournament_size``) or "roulette"
      crossover_method "row" (uniform, per row) or "one_point" (cut between rows)
      mutation         "swap" (guided if ``guided_mutation``), "swap_uniform",
                       or "inversion" (reverse a segment inside one row)
      survivor         "generational" (elitism + children) or "mu_plus_lambda"
                       (best ``pop_size`` of parents and children together)

    ``history`` records best fitness per generation; ``stats`` (if given)
    receives evaluations, generations, restarts, eval_history, history,
    stopped_by, seed.  ``max_evaluations`` caps total fitness evaluations;
    ``time_limit`` caps seconds; ``patience`` restarts half the population
    after that many stagnant generations.  Reproducible with ``seed``.

    ``on_progress`` is optional: when supplied it receives generation and
    final :class:`src.progress.SolverProgress` events.  With ``None`` the
    solver behaves exactly as before.
    """
    for name, value, allowed in (("selection", selection, SELECTIONS),
                                 ("crossover_method", crossover_method, CROSSOVERS),
                                 ("mutation", mutation, MUTATIONS),
                                 ("survivor", survivor, SURVIVORS)):
        if value not in allowed:
            raise ValueError("unknown %s %r; choose from %s" % (name, value, allowed))
    n = puzzle.size
    rng = random.Random(seed) if seed is not None else random
    domains = puzzle.domains
    if patience is None:
        patience = 30
    start = time.monotonic()
    evaluations = 0
    restarts = 0
    history = []
    eval_history = []
    stopped_by = "generations"

    counter = {"evaluations": 0}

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

    pop = [random_individual(n, rng, domains) for _ in range(pop_size)]
    best = None
    best_fitness = -2.0
    stuck = 0
    emit("start", "Genetic algorithm started with a population of %d." % pop_size)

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
        if verbose and gen % 50 == 0:
            print("generation", gen, "best fitness", round(best_fitness, 4))
        emit("generation",
             "Generation %d: best fitness %.4f." % (gen + 1, best_fitness),
             best,
             generation=gen + 1,
             best_fitness=best_fitness,
             generation_best_fitness=top,
             average_fitness=sum(fits) / len(fits),
             evaluations=evaluations)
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
        children = []
        while len(new_pop) + len(children) < pop_size:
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
            elif guided_mutation and mutation == "swap":
                hot = conflicted_rows(child, puzzle)
                mutate(child, mutation_rate, rng, domains, hot_rows=set(hot),
                       hot_factor=1.0, cold_factor=0.5)
            else:
                mutate(child, mutation_rate, rng, domains)
            children.append(child)
            if not budget_left():
                break
        if survivor == "mu_plus_lambda" and children:
            pool = pop + children
            pool_fits = [fitness(ind) for ind in pool]
            evaluations = counter["evaluations"]
            ranked = sorted(range(len(pool)), key=lambda i: pool_fits[i], reverse=True)
            new_pop = [pool[i] for i in ranked[:pop_size]]
        else:
            new_pop.extend(children)
        if stuck >= patience:
            restarts += 1
            for i in range(pop_size // 2, len(new_pop)):
                new_pop[i] = random_individual(n, rng, domains)
            stuck = 0
        pop = new_pop
    else:
        stopped_by = "generations"

    if best is None:  # never evaluated (e.g. empty budget)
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
