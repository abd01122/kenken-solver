"""KenKen puzzle classes, validation, and JSON loading/saving.

Puzzles are ``KenKenPuzzle`` objects made of ``Cage`` regions.  Digits in a
cell are 1..N; every row and column is a permutation of 1..N; each cage's
digits satisfy its arithmetic operation against its target.  Digits may repeat
inside a cage as long as they are not in the same row or column.

Cells are (row, col) pairs counted from 0.  Operations are "+", "-", "*", "/",
and "=" for a single cell.  Common aliases (x, X, "×", "÷", "−", surrounding
whitespace) are normalised.  This module has no dependencies beyond the
standard library.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import json
import itertools
import os
import re

# Grid sizes supported by the project (the spec mentions N = 4, 6, 9).
# Supported grid sizes: ONLY 4x4, 6x6, 9x9. (Everything else is rejected.)
SUPPORTED_SIZES = frozenset({4, 6, 9})
MIN_SIZE = 4
MAX_SIZE = 9

OPERATIONS = ("+", "-", "*", "/", "=")
_MULTI_OPERATIONS = ("+", "-", "*", "/")

_OPERATION_ALIASES = {
    "x": "*", "X": "*", "×": "*", "*": "*",
    "÷": "/", "/": "/",
    "−": "-", "–": "-", "—": "-", "-": "-",
    "+": "+",
    "=": "=",
}


class PuzzleError(ValueError):
    """Raised when puzzle data is invalid.  ``errors`` lists every problem."""

    def __init__(self, message, errors=None):
        self.errors = list(errors) if errors is not None else [message]
        super().__init__(message)


def normalize_operation(operation, single_cell=False):
    """Map an operation symbol to one of OPERATIONS (no validation of target)."""
    if single_cell:
        return "="
    if operation is None:
        return None
    if not isinstance(operation, str):
        return None
    key = operation.strip()
    return _OPERATION_ALIASES.get(key, _OPERATION_ALIASES.get(key.lower()))


def check_values(values, operation, target):
    """True when ``values`` combined under ``operation`` equal ``target``."""
    values = list(values)
    if len(values) == 1:
        return values[0] == target
    if operation == "+":
        return sum(values) == target
    if operation == "*":
        total = 1
        for v in values:
            total *= v
        return total == target
    if operation == "-":
        big = max(values)
        return big - (sum(values) - big) == target
    if operation == "/":
        big = max(values)
        small = min(values)
        return small != 0 and big % small == 0 and big // small == target
    return False


class Cage:
    """A region of cells with a target number and an arithmetic operation."""

    def __init__(self, cells, operation, target):
        norm_cells = []
        for cell in cells:
            r, c = cell
            norm_cells.append((int(r), int(c)))
        self.cells = norm_cells
        single = len(norm_cells) == 1
        self.operation = normalize_operation(operation, single_cell=single) or ("=" if single else operation)
        self.target = target

    def is_satisfied(self, grid):
        values = [grid[r][c] for r, c in self.cells]
        if any(v == 0 or v is None for v in values):
            return True  # incomplete cages are not yet violated
        return check_values(values, self.operation, self.target)

    def label(self):
        """Short text such as ``11+`` for the corner of a cage."""
        if len(self.cells) == 1:
            return str(self.target)
        return str(self.target) + self.operation

    def __repr__(self):
        return "Cage(cells=%r, operation=%r, target=%r)" % (
            self.cells, self.operation, self.target)


def partial_possible(values, empty, cage, size):
    """Could ``empty`` still-empty cells complete ``cage`` to its target?"""
    if cage.operation == "+":
        total = sum(values)
        return total + empty <= cage.target <= total + empty * size
    if cage.operation == "*":
        total = 1
        for v in values:
            total *= v
        if total == 0 or cage.target % total != 0:
            return False
        return cage.target // total <= size ** empty
    for fill in itertools.product(range(1, size + 1), repeat=empty):
        if check_values(values + list(fill), cage.operation, cage.target):
            return True
    return False


def is_connected(cells):
    """True when cells form one orthogonally connected region."""
    cells = [tuple(c) for c in cells]
    if not cells:
        return False
    if len(cells) == 1:
        return True
    remaining = set(cells)
    start = remaining.pop()
    stack = [start]
    seen = {start}
    while stack:
        r, c = stack.pop()
        for nxt in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if nxt in remaining and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen) == len(cells)


def validate_cage_definition(cells, operation, target, size, label="Cage"):
    """Return a list of problems with one cage; empty list means valid.

    ``label`` prefixes every message (e.g. "Cage 1").  Cells are (row, col)
    pairs counted from 0.
    """
    errors = []

    def err(msg):
        errors.append(label + ": " + msg)

    # ---- cells ----
    norm = []
    if not isinstance(cells, (list, tuple)) or len(cells) < 1:
        err("at least one cell is required")
        cells_ok = False
    else:
        cells_ok = True
        seen = set()
        for cell in cells:
            if not isinstance(cell, (list, tuple)) or len(cell) != 2:
                err("each cell must be a pair of integers (row, col)")
                cells_ok = False
                continue
            r, c = cell
            if isinstance(r, bool) or isinstance(c, bool) or not isinstance(r, int) or not isinstance(c, int):
                err("each cell must be a pair of integers (row, col); cells are counted from 0")
                cells_ok = False
                continue
            if (r, c) in seen:
                err("cell (%d, %d) is listed more than once" % (r, c))
                cells_ok = False
            seen.add((r, c))
            if not (0 <= r < size and 0 <= c < size):
                err("cell (%d, %d) is outside the %dx%d grid; cells are counted from 0"
                    % (r, c, size, size))
                cells_ok = False
            norm.append((r, c))
        if cells_ok and len(norm) >= 1 and not is_connected(norm):
            err("cells must form a connected region (edge-to-edge), got %r" % (norm,))

    num_cells = len(norm) if norm else 0
    single = num_cells == 1

    # ---- operation ----
    op = normalize_operation(operation, single_cell=single)
    if not single:
        if op not in _MULTI_OPERATIONS:
            err("unknown operation %r; use +, -, x, / (or = for a single cell)" % (operation,))
            op = None
        if op == "=":
            err("operation = is only for a single cell; use +, -, x, /")
            op = None
    if op in ("-", "/") and num_cells != 2:
        err("operation %s needs exactly 2 cells" % op)

    # ---- target ----
    # Any integer target is accepted.  Structural validation is separate from
    # mathematical solvability: a cage may have an impossible target.  Such a
    # puzzle can be created/saved/loaded; the solver will report no solution.
    if isinstance(target, bool) or not isinstance(target, int):
        err("target must be a whole number, got %r" % (target,))

    return errors


def validate_puzzle_data(data, allow_incomplete=False):
    """Return a list of problems with a whole puzzle; empty list means valid."""
    errors = []
    if not isinstance(data, dict):
        return ["puzzle data must be a JSON object with 'size' and 'cages'"]

    size = data.get("size")
    size_ok = isinstance(size, int) and not isinstance(size, bool) and size in SUPPORTED_SIZES
    if not size_ok:
        errors.append("size must be one of 4, 6, or 9 (only 4x4, 6x6, 9x9 are supported), got %r"
                      % (size,))
        size = MAX_SIZE  # keep scanning without crashing

    cages = data.get("cages")
    if not isinstance(cages, list) or len(cages) < 1:
        errors.append("puzzles must have at least one cage in 'cages'")
        return errors

    owner = {}
    for i, cage in enumerate(cages):
        label = "Cage %d" % (i + 1)
        if not isinstance(cage, dict):
            errors.append(label + ": each cage must be an object with cells/operation/target")
            continue
        cells = cage.get("cells")
        if "cells" not in cage:
            cells = None
        errors.extend(validate_cage_definition(
            cells, cage.get("operation"), cage.get("target"), size, label))
        if isinstance(cells, list):
            for cell in cells:
                if (isinstance(cell, (list, tuple)) and len(cell) == 2
                        and all(isinstance(x, int) and not isinstance(x, bool) for x in cell)):
                    r, c = cell
                    if 0 <= r < size and 0 <= c < size:
                        if (r, c) in owner:
                            errors.append(
                                "cell (%d, %d) is used by cage %d and cage %d"
                                % (r, c, owner[(r, c)], i + 1))
                        else:
                            owner[(r, c)] = i + 1

    if size_ok and not allow_incomplete:
        missing = [(r, c) for r in range(size) for c in range(size) if (r, c) not in owner]
        if missing:
            r, c = missing[0]
            errors.append(
                "%d cell(s) are not in any cage; first is row %d, column %d (counted from 1); "
                "cells are counted from 0" % (len(missing), r + 1, c + 1))
    return errors


def _as_cage_dicts(cages):
    out = []
    for cage in cages:
        cells = sorted([list(cell) for cell in cage.cells])
        out.append({"cells": cells, "operation": cage.operation, "target": cage.target})
    out.sort(key=lambda c: (c["cells"][0], c["cells"]))
    return out


class KenKenPuzzle:
    """An N x N KenKen puzzle; ``grid`` holds digits 1..N or 0 for empty."""

    def __init__(self, size, cages):
        self.size = size
        self.cages = list(cages)
        self.grid = [[0] * size for _ in range(size)]
        self.cell_to_cage = {}
        for cage in self.cages:
            for cell in cage.cells:
                self.cell_to_cage[tuple(cell)] = cage
        self.steps = 0
        self.history = []
        self.constraint_checks = 0
        self.domains = self._compute_domains()

    # ---------- construction helpers ----------
    def _compute_domains(self):
        domains = {}
        empty = [[0] * self.size for _ in range(self.size)]
        saved = self.grid
        self.grid = empty
        try:
            for r in range(self.size):
                for c in range(self.size):
                    values = [v for v in range(1, self.size + 1) if self.is_consistent(r, c, v)]
                    domains[(r, c)] = values if values else list(range(1, self.size + 1))
        finally:
            self.grid = saved
        return domains

    # ---------- constraint checks ----------
    def is_row_valid(self, row, col, value):
        for c in range(self.size):
            if c != col and self.grid[row][c] == value:
                return False
        return True

    def is_col_valid(self, row, col, value):
        for r in range(self.size):
            if r != row and self.grid[r][col] == value:
                return False
        return True

    def is_cage_possible(self, row, col, value):
        cage = self.cell_to_cage[(row, col)]
        values = []
        empty = 0
        for r, c in cage.cells:
            if (r, c) == (row, col):
                values.append(value)
            elif self.grid[r][c] == 0:
                empty += 1
            else:
                values.append(self.grid[r][c])
        if empty == 0:
            return check_values(values, cage.operation, cage.target)
        return partial_possible(values, empty, cage, self.size)

    def is_consistent(self, row, col, value):
        self.constraint_checks += 1
        return (self.is_row_valid(row, col, value)
                and self.is_col_valid(row, col, value)
                and self.is_cage_possible(row, col, value))

    def candidate_values(self, row, col):
        values = []
        for value in range(1, self.size + 1):
            if self.is_consistent(row, col, value):
                values.append(value)
        return values

    def empty_cells(self):
        return [(r, c) for r in range(self.size) for c in range(self.size)
                if self.grid[r][c] == 0]

    # ---------- solution checking (independent of any solver) ----------
    def is_solution(self, grid):
        """True when ``grid`` is a complete valid solution; never mutates self."""
        n = self.size
        if not isinstance(grid, (list, tuple)) or len(grid) != n:
            return False
        wanted = set(range(1, n + 1))
        for row in grid:
            if not isinstance(row, (list, tuple)) or len(row) != n:
                return False
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 or v > n for v in row):
                return False
            if set(row) != wanted:
                return False
        for c in range(n):
            if set(grid[r][c] for r in range(n)) != wanted:
                return False
        for cage in self.cages:
            if not check_values([grid[r][c] for r, c in cage.cells], cage.operation, cage.target):
                return False
        return True

    def solved_with(self, grid):
        """Alias of :meth:`is_solution`; does not change the puzzle."""
        return self.is_solution(grid)

    def is_solved(self):
        return self.is_solution(self.grid)

    # ---------- lifecycle ----------
    def reset(self):
        self.grid = [[0] * self.size for _ in range(self.size)]
        self.steps = 0
        self.history = []
        self.constraint_checks = 0

    def copy(self):
        other = KenKenPuzzle(self.size, [Cage(c.cells[:], c.operation, c.target) for c in self.cages])
        other.grid = [row[:] for row in self.grid]
        other.steps = self.steps
        other.history = list(self.history)
        other.constraint_checks = self.constraint_checks
        return other

    def validate(self):
        return validate_puzzle_data(puzzle_to_dict(self))

    def __str__(self):
        lines = []
        for row in self.grid:
            lines.append(" ".join(str(v) if v else "." for v in row))
        return "\n".join(lines)


# ---------- dict / JSON round trip ----------

def puzzle_to_dict(puzzle):
    """Plain JSON-serialisable data for a puzzle (no name)."""
    return {"size": puzzle.size, "cages": _as_cage_dicts(puzzle.cages)}


def puzzle_from_dict(data):
    """Build a :class:`KenKenPuzzle`, raising :class:`PuzzleError` if invalid."""
    errors = validate_puzzle_data(data)
    if errors:
        raise PuzzleError("invalid puzzle: " + " | ".join(errors), errors)
    cages = [Cage(c["cells"], c.get("operation"), c["target"]) for c in data["cages"]]
    return KenKenPuzzle(data["size"], cages)


def puzzle_from_json_text(text):
    """Build a puzzle from a JSON string, raising :class:`PuzzleError`."""
    if isinstance(text, (bytes, bytearray)):
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            raise PuzzleError("not a text file: cannot decode bytes as UTF-8",
                              ["not a text file"])
    if not isinstance(text, str):
        raise PuzzleError("not valid JSON", ["not valid JSON"])
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        raise PuzzleError("not valid JSON", ["not valid JSON"])
    if not isinstance(data, dict):
        raise PuzzleError("JSON object expected: a puzzle is an object with size and cages",
                          ["JSON object expected"])
    return puzzle_from_dict(data)


def load_puzzle_from_json(path):
    """Load a puzzle JSON file, raising :class:`PuzzleError` with clear errors."""
    if not os.path.exists(path):
        raise PuzzleError("puzzle file not found: %s" % path, ["not found: %s" % path])
    if os.path.isdir(path):
        raise PuzzleError("Could not read puzzle file: %s" % path, ["Could not read"])
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except (OSError, UnicodeDecodeError, ValueError):
        raise PuzzleError("Could not read puzzle file: %s" % path, ["Could not read"])
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        raise PuzzleError("not valid JSON in %s" % path, ["not valid JSON"])
    if not isinstance(data, dict):
        raise PuzzleError("JSON object expected in %s" % path, ["JSON object expected"])
    puzzle_data = {"size": data.get("size"), "cages": data.get("cages")}
    errors = validate_puzzle_data(puzzle_data)
    if errors:
        raise PuzzleError("invalid puzzle %s: %s" % (path, " | ".join(errors)), errors)
    return puzzle_from_dict(puzzle_data)


def save_puzzle_to_json(puzzle_or_data, path, name=None):
    """Validate and write a puzzle JSON file; returns ``path``.

    Refuses to write an invalid puzzle (no file is created).  ``name`` is
    stored as metadata; it never affects solving.
    """
    if isinstance(puzzle_or_data, KenKenPuzzle):
        data = puzzle_to_dict(puzzle_or_data)
    else:
        data = {"size": puzzle_or_data.get("size"), "cages": puzzle_or_data.get("cages")}
    errors = validate_puzzle_data(data)
    if errors:
        raise PuzzleError("refusing to save invalid puzzle: " + " | ".join(errors), errors)
    out = {"size": data["size"], "cages": _as_cage_dicts(
        [Cage(c["cells"], c.get("operation"), c["target"]) for c in data["cages"]])}
    if name is not None:
        out["name"] = name
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return path


def safe_file_name(name):
    """A safe file stem from arbitrary text; never escapes a folder."""
    name = (name or "").strip()
    name = name.replace("/", "_").replace("\\", "_")
    name = name.replace("..", "")            # no parent-directory escapes
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_").strip(".").strip("_")
    return name[:60]


def list_puzzle_names(directory):
    """Sorted stems of ``*.json`` puzzle files in ``directory``."""
    try:
        names = [f[:-5] for f in os.listdir(directory) if f.endswith(".json")]
    except OSError:
        return []
    return sorted(names)


def find_puzzle_path(name):
    """Resolve a puzzle name or path to an existing JSON file."""
    if os.path.exists(name):
        return name
    if os.path.exists(name + ".json"):
        return name + ".json"
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    candidates = [
        os.path.join(root, "data", "puzzles", name + ".json"),
        os.path.join(root, "data", "puzzles", name),
        os.path.join(os.getcwd(), "data", "puzzles", name + ".json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise PuzzleError("puzzle not found: %s" % name, ["not found"])


# ---- Progress events for live views (formerly src/progress.py) ----

@dataclass
class SolverProgress:
    """One live update emitted while a solver is running.

    ``grid`` is a snapshot: changing the solver's grid afterwards never changes
    an event that was already sent to the UI.
    """

    event_type: str
    message: str
    grid: Optional[List[List[int]]] = None
    elapsed_time: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


def make_progress(event_type, message, grid=None, elapsed_time=0.0, **details):
    """Build a progress event with an independent copy of ``grid``."""
    snapshot = [row[:] for row in grid] if grid is not None else None
    return SolverProgress(
        event_type=event_type,
        message=message,
        grid=snapshot,
        elapsed_time=elapsed_time,
        details=dict(details),
    )
