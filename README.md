# KenKen Puzzle Solver

## Project overview

This project solves KenKen puzzles with three different algorithms:

- **Backtracking** with the MRV heuristic (always fill the cell with the fewest possible values first)
- **Genetic Algorithm (GA)** where every individual is a grid and every row is a permutation of 1..N
- **Memetic Algorithm (MA)** which is the GA plus a hill climbing local search on each child

The project has a **Tkinter desktop GUI** ("KenKen Solver"), an experiments script that compares the algorithms, and tests.

Puzzles are stored as JSON files in `data/puzzles/` (`4x4_easy.json`, `6x6_medium.json`, `9x9_hard.json`).
The GUI labels predefined puzzles only as **4×4 / 6×6 / 9×9**.
The 6x6 puzzle is the example from the course project description.
Custom puzzles are saved in the same JSON format under `data/puzzles/custom/`.
Only grid sizes 4x4, 6x6, and 9x9 are supported; the backend rejects every other size, and custom puzzle creation/loading/saving accepts only these three.

## Setup

```
python -m venv venv
venv\Scripts\activate        (Windows)
source venv/bin/activate     (Linux / Mac)
pip install -r requirements.txt
```

(Tkinter ships with Python; no web framework. `pandas` + `matplotlib` are used by the experiments backend.)

## Usage

### Desktop GUI (Tkinter)

```
python main.py
```

- Choose grid size **4x4 / 6x6 / 9x9**; predefined puzzles are auto-discovered (`*.json` in `data/puzzles/`); load saved custom puzzles.
- **Custom puzzle editor:** click cells to select / deselect; per-cage operation dropdown (`+`, `-`, `*`, `/`, `Single Cell`); per-cage target; **Save Cage** creates a new cage or updates the selected cage; edit / delete cages; connected cells; no cell in two cages; solving is blocked until every cell is in exactly one valid cage; **save / load** custom puzzles as JSON.
- Choose algorithm **Backtracking / Genetic Algorithm / Memetic Algorithm**; **Solve Puzzle**; the solution is shown and **independently verified**; timing + metrics are shown.
- **Compare All** runs all three algorithms for **3 trials each** via `src.experiments` + `src.metrics`. It shows successful runs, success rate, average execution time, average fitness, average evaluations, plus Backtracking explored nodes or GA/MA generations + restarts; `N/A` marks metrics that do not apply.

### Command line (unchanged arguments, via `--cli`)

```
python main.py --cli --puzzle 4x4_easy --algo backtracking
python main.py --cli --puzzle 6x6_medium --algo ga --pop-size 300 --generations 500
python main.py --cli --puzzle 6x6_medium --algo memetic --verbose
```

`--puzzle`, `--algo {backtracking,ga,memetic}`, `--verbose`, `--generations`, `--pop-size` are preserved. `python main.py` (no `--cli`) launches the GUI.

### Experiments

(saves `data/results/comparison.csv`, `trials.csv`, `results.json`, `time_comparison.png`, `success_rate.png`)

```
python -m src.experiments
```

### Tests

```
pytest
```

Core algorithm / metrics / validation / experiments tests are unchanged; Tkinter GUI tests are in `tests/test_tk_ui.py`.

## Project structure

```
main.py            # `python main.py` -> Tkinter GUI; `python main.py --cli ...` -> CLI
src/
  kenken.py        # puzzle model, validation, JSON
  backtracking.py  # Backtracking (MRV)
  genetic.py       # Genetic Algorithm
  memetic.py       # Memetic Algorithm (GA + local search)
  metrics.py       # Metrics + independent verification + run_trials/summarize
  experiments.py   # Compare-All backend + saved results
  settings.py      # parameter presets
  ui.py            # Tkinter desktop GUI ("KenKen Solver")
data/puzzles/      # predefined JSON; custom/ for saved custom puzzles
data/results/      # experiment outputs
tests/             # core + Tkinter GUI tests
```

## Team members

- Member 1 - name / ID
- Member 2 - name / ID
- Member 3 - name / ID
- Member 4 - name / ID
- Member 5 - name / ID
- Member 6 - name / ID

## License

MIT, see the LICENSE file.
