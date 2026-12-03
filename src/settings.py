"""Default algorithm parameters for the three grid size classes.

These values were chosen by trying a few settings on the example puzzles.
They are only starting points: GA and Memetic are heuristics and can fail.
"""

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
