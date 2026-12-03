"""Simple Tkinter desktop app for the KenKen solver.  Title: "KenKen Solver".

Pure programmatic Tkinter + ttk + tkinter.Canvas.  No web/HTML/CSS/JS, no
extra dependencies.  Reuses the unchanged backend:

  src.kenken      : KenKenPuzzle/Cage, validation, JSON load/save
  src.backtracking: solve_backtracking
  src.genetic     : solve_ga
  src.memetic     : solve_memetic
  src.metrics     : run_with_metrics (independent verification + metrics)
  src.experiments : run_experiments  ("Compare All" backend)
  src.settings    : (via experiments)

Launch:  python main.py            (this GUI)
CLI:     python main.py --cli ...  (unchanged command-line interface)
"""
import os
import sys
import copy
import json
import tempfile
import threading

import tkinter as tk
from tkinter import ttk, messagebox

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.kenken import (puzzle_from_dict, puzzle_to_dict,
                        load_puzzle_from_json, save_puzzle_to_json,
                        validate_puzzle_data, validate_cage_definition,
                        is_connected, safe_file_name, list_puzzle_names,
                        MIN_SIZE, MAX_SIZE)
from src.backtracking import solve_backtracking, count_solutions
from src.genetic import solve_ga
from src.memetic import solve_memetic
from src.metrics import run_with_metrics
from src.experiments import run_experiments

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PUZZLE_DIR = os.path.join(ROOT, "data", "puzzles")
CUSTOM_DIR = os.environ.get("KENKEN_CUSTOM_DIR", os.path.join(PUZZLE_DIR, "custom"))

# supported grid sizes: ONLY 4x4, 6x6, 9x9 (backend validation matches)
GUI_SIZES = ["4x4", "6x6", "9x9"]
PREDEFINED_LABELS = {"4x4_easy": "4×4", "6x6_medium": "6×6", "9x9_hard": "9×9"}
PREDEFINED_FILES = {v: k for k, v in PREDEFINED_LABELS.items()}

OPERATIONS = [("+ (Addition)", "+"), ("- (Subtraction)", "-"),
              ("* (Multiplication)", "*"), ("/ (Division)", "/"),
              ("Single Cell", "=")]
OP_LABELS = [o[0] for o in OPERATIONS]
OP_TO_SYMBOL = dict(OPERATIONS)
SYMBOL_TO_OP = {v: k for k, v in OPERATIONS}

ALGORITHMS = ["Backtracking", "Genetic Algorithm", "Memetic Algorithm"]
ALGO_SOLVER = {"Backtracking": solve_backtracking, "Genetic Algorithm": solve_ga,
               "Memetic Algorithm": solve_memetic}
ALGO_LABEL = {"Backtracking": "Backtracking", "Genetic Algorithm": "GA",
              "Memetic Algorithm": "Memetic"}

CELL = 46
MARGIN = 8
CAGE_COLORS = ["#a6cee3", "#b2df8a", "#fdbf6f", "#cab2d6", "#ffff99",
               "#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a"]


def list_puzzles(directory=None):
    """Sorted stems of *.json puzzle files (auto-discovered)."""
    return list_puzzle_names(directory or PUZZLE_DIR)


def list_custom_puzzles():
    return list_puzzle_names(CUSTOM_DIR)


# ----------------------------- application -----------------------------

class KenKenApp:
    def __init__(self, root):
        self.root = root
        self.root.title("KenKen Solver")
        self.root.geometry("1000x720")

        self.active_data = None          # {"size":N,"cages":[...]}
        self.active_name = ""
        self.puzzle_path = None
        self.last_solution = None

        # editor state
        self.ed_size = tk.IntVar(value=4)
        self.ed_cages = []               # list of cage dicts
        self.ed_selected = set()         # {(r,c)}
        self.ed_editing = None           # index or None
        self.ed_name = tk.StringVar(value="my_puzzle")

        self.algorithm = tk.StringVar(value=ALGORITHMS[0])
        self.size_choice = tk.StringVar(value=GUI_SIZES[0])
        self.puzzle_choice = tk.StringVar(value="")

        self._build_ui()
        self.refresh_puzzle_list()
        self.load_predefined(first=True)
        self.draw_board()

    # ----- UI construction -----
    def _build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="KenKen Solver", font=("TkDefaultFont", 14, "bold")).pack(side="left")

        # puzzle selection
        sel = ttk.LabelFrame(self.root, text="Puzzle", padding=6)
        sel.pack(fill="x", padx=6, pady=4)
        ttk.Label(sel, text="Size").grid(row=0, column=0, sticky="w")
        self.size_combo = ttk.Combobox(sel, values=GUI_SIZES, textvariable=self.size_choice,
                                       state="readonly", width=6)
        self.size_combo.grid(row=0, column=1, sticky="w")
        ttk.Label(sel, text="Predefined").grid(row=0, column=2, sticky="w", padx=(10, 0))
        self.puzzle_combo = ttk.Combobox(sel, textvariable=self.puzzle_choice, width=24)
        self.puzzle_combo.grid(row=0, column=3, sticky="w")
        ttk.Button(sel, text="Load", command=self.load_predefined).grid(row=0, column=4, padx=4)
        ttk.Button(sel, text="Load Custom...", command=self.load_custom).grid(row=0, column=5, padx=4)

        # main area: board + side panel
        mid = ttk.Frame(self.root)
        mid.pack(fill="both", expand=True, padx=6, pady=4)
        self.canvas = tk.Canvas(mid, width=CELL * 9 + 2 * MARGIN, height=CELL * 9 + 2 * MARGIN,
                                background="white", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.on_cell_click)

        side = ttk.Frame(mid, padding=6)
        side.pack(side="right", fill="y")

        # --- custom puzzle editor ---
        ed = ttk.LabelFrame(side, text="Custom Puzzle Editor", padding=6)
        ed.pack(fill="x", pady=4)
        ttk.Label(ed, text="Grid size").grid(row=0, column=0, sticky="w")
        self.ed_size_combo = ttk.Combobox(ed, values=GUI_SIZES, width=5, state="readonly")
        self.ed_size_combo.set("4x4")
        self.ed_size_combo.grid(row=0, column=1, sticky="w")
        self.ed_size_combo.bind("<<ComboboxSelected>>", lambda e: self.editor_set_size())
        ttk.Button(ed, text="New empty grid", command=self.editor_new).grid(row=0, column=2, padx=4)

        ttk.Label(ed, text="Click cells to select; click again to deselect.").grid(
            row=1, column=0, columnspan=3, sticky="w")
        ttk.Label(ed, text="Operation").grid(row=2, column=0, sticky="w")
        self.op_combo = ttk.Combobox(ed, values=OP_LABELS, state="readonly", width=16)
        self.op_combo.set(OP_LABELS[0])
        self.op_combo.grid(row=2, column=1, columnspan=2, sticky="w")
        ttk.Label(ed, text="Target").grid(row=3, column=0, sticky="w")
        self.target_var = tk.StringVar(value="1")
        ttk.Entry(ed, textvariable=self.target_var, width=8).grid(row=3, column=1, sticky="w")

        btns = ttk.Frame(ed)
        btns.grid(row=4, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Button(btns, text="Save Cage", command=self.save_cage).pack(side="left")
        ttk.Button(btns, text="Cancel", command=self.cancel_selection).pack(side="left", padx=2)

        ttk.Label(ed, text="Cages:").grid(row=5, column=0, sticky="w", pady=(4, 0))
        self.cage_list = tk.Listbox(ed, height=6, width=34)
        self.cage_list.grid(row=6, column=0, columnspan=3, sticky="w")
        cb = ttk.Frame(ed)
        cb.grid(row=7, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Button(cb, text="Edit Cage", command=self.edit_cage).pack(side="left")
        ttk.Button(cb, text="Delete Cage", command=self.delete_cage).pack(side="left", padx=2)
        ttk.Button(cb, text="Clear all", command=self.clear_cages).pack(side="left", padx=2)

        ttk.Label(ed, text="Name").grid(row=8, column=0, sticky="w", pady=(4, 0))
        ttk.Entry(ed, textvariable=self.ed_name, width=20).grid(row=8, column=1, columnspan=2, sticky="w")
        sb = ttk.Frame(ed)
        sb.grid(row=9, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Button(sb, text="Use this puzzle", command=self.use_editor_puzzle).pack(side="left")
        ttk.Button(sb, text="Save custom", command=self.save_custom).pack(side="left", padx=2)
        ttk.Button(sb, text="Check solvable", command=self.check_solvable).pack(side="left", padx=2)

        self.ed_status = ttk.Label(ed, text="", foreground="blue", wraplength=240)
        self.ed_status.grid(row=10, column=0, columnspan=3, sticky="w")

        # --- solving ---
        solve = ttk.LabelFrame(side, text="Solve", padding=6)
        solve.pack(fill="x", pady=4)
        ttk.Label(solve, text="Algorithm").pack(anchor="w")
        self.algo_combo = ttk.Combobox(solve, values=ALGORITHMS, textvariable=self.algorithm,
                                       state="readonly", width=22)
        self.algo_combo.pack(anchor="w")
        self.solve_btn = ttk.Button(solve, text="Solve Puzzle", command=self.solve)
        self.solve_btn.pack(anchor="w", pady=4)
        self.compare_btn = ttk.Button(solve, text="Compare All", command=self.compare_all)
        self.compare_btn.pack(anchor="w")

        # results
        res = ttk.LabelFrame(self.root, text="Results", padding=6)
        res.pack(fill="x", padx=6, pady=4)
        self.result_var = tk.StringVar(value="No run yet.")
        ttk.Label(res, textvariable=self.result_var, justify="left", wraplength=960).pack(anchor="w")

        # comparison table
        cmpf = ttk.LabelFrame(self.root, text="Comparison", padding=6)
        cmpf.pack(fill="both", expand=False, padx=6, pady=4)
        cols = ("Algorithm", "Successful runs", "Success rate", "Average execution time",
                "Average fitness", "Average evaluations", "Explored nodes", "Generations", "Restarts")
        self.tree = ttk.Treeview(cmpf, columns=cols, show="headings", height=4)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=120, anchor="w")
        self.tree.pack(fill="x")

        self.status = ttk.Label(self.root, text="Ready.", relief="sunken", anchor="w")
        self.status.pack(fill="x", side="bottom")

    # ----- puzzle discovery / loading -----
    def refresh_puzzle_list(self):
        predefined = [PREDEFINED_LABELS.get(n, n) for n in list_puzzles()]
        names = predefined + ["[custom] " + n for n in list_custom_puzzles() if n != "_compare_tmp"]
        self.puzzle_combo["values"] = names
        if names and not self.puzzle_choice.get():
            self.puzzle_choice.set(names[0])

    def _resolve_ref(self, name):
        if name.startswith("[custom] "):
            return os.path.join(CUSTOM_DIR, name[len("[custom] "):] + ".json")
        name = PREDEFINED_FILES.get(name, name)
        if os.path.exists(name):
            return name
        return os.path.join(PUZZLE_DIR, name + ".json")

    def load_predefined(self, first=False):
        name = self.puzzle_choice.get()
        if first or not name:
            names = list_puzzles()
            name = PREDEFINED_LABELS.get(names[0], names[0]) if names else ""
            self.puzzle_choice.set(name)
        if not name:
            return
        ref = self._resolve_ref(name)
        try:
            puzzle = load_puzzle_from_json(ref)
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return
        self.puzzle_path = ref
        self.active_name = os.path.splitext(os.path.basename(ref))[0]
        self.active_data = puzzle_to_dict(puzzle)
        self.last_solution = None
        self.draw_board()
        self.set_status("Loaded %s" % self.active_name)

    def load_custom(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(title="Open custom puzzle",
                                          filetypes=[("KenKen JSON", "*.json")],
                                          initialdir=CUSTOM_DIR if os.path.isdir(CUSTOM_DIR) else ROOT)
        if not path:
            return
        try:
            puzzle = load_puzzle_from_json(path)   # only sizes 4x4/6x6/9x9 accepted
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return
        self.puzzle_path = path
        self.active_name = os.path.splitext(os.path.basename(path))[0]
        self.active_data = puzzle_to_dict(puzzle)
        self.last_solution = None
        self.draw_board()
        self.set_status("Loaded custom %s" % self.active_name)

    def _active_puzzle(self):
        return puzzle_from_dict(self.active_data)

    # ----- drawing -----
    def draw_board(self, grid=None, selected=None):
        self.canvas.delete("all")
        data = self.active_data or {"size": 4, "cages": []}
        n = data["size"]
        cages = data["cages"]
        grid = grid or [[0] * n for _ in range(n)]
        selected = selected if selected is not None else self.ed_selected

        owner = {}
        for i, cage in enumerate(cages):
            for cell in cage["cells"]:
                owner[tuple(cell)] = i
        first = {}
        for i, cage in enumerate(cages):
            first[min(tuple(x) for x in cage["cells"])] = i

        size = CELL
        for r in range(n):
            for c in range(n):
                x0 = MARGIN + c * size
                y0 = MARGIN + r * size
                x1 = x0 + size
                y1 = y0 + size
                mine = owner.get((r, c))
                bg = "white" if mine is None else CAGE_COLORS[mine % len(CAGE_COLORS)]
                if (r, c) in selected:
                    bg = "#ffe082"
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=bg, outline="#bbbbbb")
                # cage boundaries (thick)
                def same(dr, dc):
                    o = (r + dr, c + dc)
                    return (mine is not None and 0 <= o[0] < n and 0 <= o[1] < n
                            and owner.get(o) == mine)
                if not same(-1, 0):
                    self.canvas.create_line(x0, y0, x1, y0, width=3, fill="black")
                if not same(1, 0):
                    self.canvas.create_line(x0, y1, x1, y1, width=3, fill="black")
                if not same(0, -1):
                    self.canvas.create_line(x0, y0, x0, y1, width=3, fill="black")
                if not same(0, 1):
                    self.canvas.create_line(x1, y0, x1, y1, width=3, fill="black")
                # selected marker
                if (r, c) in selected:
                    self.canvas.create_rectangle(x0 + 2, y0 + 2, x1 - 2, y1 - 2,
                                                 outline="#e65100", width=2)
                # cage label op+target in first cell
                if (r, c) in first:
                    cage = cages[first[(r, c)]]
                    label = str(cage["target"]) + ("" if cage["operation"] == "=" else cage["operation"])
                    self.canvas.create_text(x0 + 9, y0 + 9, text=label, anchor="nw",
                                            font=("TkDefaultFont", 8, "bold"))
                # digit
                if grid[r][c]:
                    self.canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=str(grid[r][c]),
                                            font=("TkDefaultFont", 16, "bold"))

    def on_cell_click(self, event):
        n = (self.active_data or {"size": 4})["size"]
        size = CELL
        c = int((event.x - MARGIN) // size)
        r = int((event.y - MARGIN) // size)
        if not (0 <= r < n and 0 <= c < n):
            return
        # don't allow grabbing a cell already in a (different) cage
        owned = self._owned_cells(exclude=self.ed_editing)
        if (r, c) in owned:
            self.set_status("Cell (%d,%d) already belongs to a cage." % (r, c))
            return
        if (r, c) in self.ed_selected:
            self.ed_selected.discard((r, c))
        else:
            self.ed_selected.add((r, c))
        self.draw_board(selected=self.ed_selected)

    # ----- custom editor -----
    def _owned_cells(self, exclude=None):
        owned = set()
        for i, cage in enumerate(self.ed_cages):
            if i == exclude:
                continue
            for cell in cage["cells"]:
                owned.add(tuple(cell))
        return owned

    def editor_set_size(self):
        n = int(self.ed_size_combo.get().split("x")[0])
        self.ed_size.set(n)
        self.editor_new()

    def editor_new(self):
        n = int(self.ed_size_combo.get().split("x")[0]) if self.ed_size_combo.get() else self.ed_size.get()
        self.ed_size.set(n)
        self.ed_cages = []
        self.ed_selected = set()
        self.ed_editing = None
        self.active_data = {"size": n, "cages": []}
        self.active_name = "my_puzzle"
        self.puzzle_path = None
        self.last_solution = None
        self.refresh_cage_list()
        self.draw_board()
        self._editor_validate()

    def cancel_selection(self):
        self.ed_selected = set()
        self.ed_editing = None
        self.draw_board(selected=self.ed_selected)

    def _read_target(self):
        raw = self.target_var.get().strip()
        try:
            v = int(raw)
        except (ValueError, TypeError):
            raise ValueError("Target must be a whole number.")
        # any integer target is accepted; achievability is not validated
        return v

    def save_cage(self):
        n = self.ed_size.get()
        cells = sorted([list(c) for c in self.ed_selected])
        if not cells:
            self.set_status("Select at least one cell.")
            return
        op_label = self.op_combo.get()
        operation = OP_TO_SYMBOL.get(op_label, "+")
        try:
            target = self._read_target()
        except ValueError as e:
            self.set_status(str(e))
            return
        # single-cell cage
        single = len(cells) == 1
        if operation == "=" and not single:
            self.set_status("Single Cell operation needs exactly one cell.")
            return
        if single:
            operation = "="   # normalize single cell to '=' for validation + storage
        # validate this cage alone (connectivity, op, target, digits)
        errors = validate_cage_definition(cells, operation, target, n, "Cage")
        # prevent a cell in two cages
        owned = self._owned_cells(exclude=self.ed_editing)
        for cell in cells:
            if tuple(cell) in owned:
                errors.append("Cell %s is already in another cage." % (cell,))
        if not is_connected(cells):
            errors.append("Cage cells must be connected horizontally or vertically.")
        if errors:
            self.set_status("; ".join(errors))
            return
        # convert GUI input into the existing Cage/JSON format used by solvers
        operation = "=" if single else operation
        cage = {"cells": cells, "operation": operation, "target": target}
        if self.ed_editing is not None and 0 <= self.ed_editing < len(self.ed_cages):
            self.ed_cages[self.ed_editing] = cage
        else:
            self.ed_cages.append(cage)
        self.ed_selected = set()
        self.ed_editing = None
        self._sync_editor_to_active()
        self.refresh_cage_list()
        self.draw_board(selected=self.ed_selected)
        self._editor_validate()
        self.set_status("Cage saved.")

    def edit_cage(self):
        sel = self.cage_list.curselection()
        if not sel:
            self.set_status("Select a cage in the list to edit.")
            return
        idx = sel[0]
        cage = self.ed_cages[idx]
        self.ed_editing = idx
        self.ed_selected = set(tuple(x) for x in cage["cells"])
        self.op_combo.set(SYMBOL_TO_OP.get(cage["operation"], OP_LABELS[0]))
        self.target_var.set(str(cage["target"]))
        self.draw_board(selected=self.ed_selected)
        self.set_status("Editing cage %d; change cells/op/target, then Save Cage." % (idx + 1))

    def delete_cage(self):
        sel = self.cage_list.curselection()
        if not sel:
            self.set_status("Select a cage in the list to delete.")
            return
        idx = sel[0]
        self.ed_cages.pop(idx)
        self.ed_editing = None
        self.ed_selected = set()
        self._sync_editor_to_active()
        self.refresh_cage_list()
        self.draw_board(selected=self.ed_selected)
        self._editor_validate()

    def clear_cages(self):
        self.ed_cages = []
        self.ed_selected = set()
        self.ed_editing = None
        self._sync_editor_to_active()
        self.refresh_cage_list()
        self.draw_board(selected=self.ed_selected)
        self._editor_validate()

    def _sync_editor_to_active(self):
        n = self.ed_size.get()
        self.active_data = {"size": n, "cages": copy.deepcopy(self.ed_cages)}

    def refresh_cage_list(self):
        self.cage_list.delete(0, tk.END)
        for i, cage in enumerate(self.ed_cages):
            op = "" if cage["operation"] == "=" else cage["operation"]
            self.cage_list.insert(tk.END, "Cage %d: %s cells=%s target=%d%s"
                                  % (i + 1, cage["operation"], cage["cells"], cage["target"], op))

    def _editor_validate(self):
        self._sync_editor_to_active()
        errors = validate_puzzle_data(self.active_data, allow_incomplete=True)
        complete = not validate_puzzle_data(self.active_data)
        self.solve_btn.state(["!disabled"] if complete else ["disabled"])
        if complete:
            self.ed_status.config(text="Valid puzzle: every cell in exactly one cage.", foreground="green")
        else:
            short = [e for e in errors if "not in any cage" not in e and "at least one cage" not in e]
            self.ed_status.config(text=("; ".join(short[:2]) if short else "Incomplete puzzle."),
                                  foreground="blue")

    def use_editor_puzzle(self):
        self._sync_editor_to_active()
        errors = validate_puzzle_data(self.active_data)
        if errors:
            self.set_status("Cannot use: " + "; ".join(errors))
            return
        self.active_name = self.ed_name.get().strip() or "my_puzzle"
        self.puzzle_path = None
        self.last_solution = None
        self.draw_board()
        self.solve_btn.state(["!disabled"])
        self.set_status("Using editor puzzle '%s'." % self.active_name)

    def save_custom(self):
        self._sync_editor_to_active()
        stem = safe_file_name(self.ed_name.get().strip())
        if not stem:
            self.set_status("Enter a name with usable characters.")
            return
        errors = validate_puzzle_data(self.active_data)
        if errors:
            self.set_status("Cannot save invalid puzzle: " + "; ".join(errors))
            return
        os.makedirs(CUSTOM_DIR, exist_ok=True)
        target = os.path.join(CUSTOM_DIR, stem + ".json")
        try:
            save_puzzle_to_json(self.active_data, target, name=stem)   # same JSON format
        except Exception as e:
            self.set_status("Save failed: %s" % e)
            return
        self.puzzle_path = target
        self.refresh_puzzle_list()
        self.set_status("Saved custom puzzle to %s" % target)

    def check_solvable(self):
        self._sync_editor_to_active()
        errors = validate_puzzle_data(self.active_data)
        if errors:
            self.set_status("Invalid: " + "; ".join(errors))
            return
        try:
            puzzle = self._active_puzzle()
            n = count_solutions(puzzle, limit=1, time_limit=10)
        except Exception as e:
            self.set_status("Cannot check: %s" % e)
            return
        self.set_status("This puzzle has a solution." if n >= 1 else "This puzzle has NO solution.")

    # ----- solving -----
    def _run_solver(self, puzzle, name):
        algo = self.algorithm.get()
        solver = ALGO_SOLVER[algo]
        label = ALGO_LABEL[algo]
        kwargs = {}
        if algo != "Backtracking":
            kwargs = dict(seed=0, pop_size=50, generations=100, mutation_rate=0.15, elitism=2,
                          time_limit=10.0)
        m = run_with_metrics(label, solver, puzzle, name, **kwargs)   # independent verification
        return m

    def solve(self):
        if not self.active_data:
            return
        errors = validate_puzzle_data(self.active_data)
        if errors:
            self.set_status("Cannot solve: every cell must be in exactly one valid cage. " + errors[0])
            return
        puzzle = self._active_puzzle()
        name = self.active_name
        self.solve_btn.state(["disabled"])
        self.set_status("Solving...")
        algo = self.algorithm.get()

        def work():
            try:
                m = self._run_solver(puzzle, name)
                err = None
            except Exception as e:   # honest reporting; never claim success on error
                m, err = None, e
            self.root.after(0, lambda: self._solve_done(m, err, puzzle, algo))

        threading.Thread(target=work, daemon=True).start()   # keep GUI responsive

    def _solve_done(self, m, err, puzzle, algo):
        self.solve_btn.state(["!disabled"])
        if err is not None or m is None:
            self.result_var.set("%s failed: %s" % (algo, err))
            self.set_status("No valid solution found.")
            return
        verified = puzzle.solved_with(m.solution) if m.solution else False   # independent check
        solved = m.solved and verified
        if solved:
            self.last_solution = m.solution
            self.draw_board(grid=m.solution)
        parts = [
            "Algorithm: %s" % m.algorithm,
            "Solved: %s" % ("yes" if solved else "no"),
            "Independently verified: %s" % ("yes" if verified else "no"),
            "Time (s): %.4f" % m.time_seconds,
            "Fitness: %.4f" % m.fitness,
            "Stopped by: %s" % m.stopped_by,
        ]
        if m.algorithm == "Backtracking":
            parts += ["Explored nodes: %s" % m.nodes, "Backtracks: %s" % m.backtracks,
                      "Constraint checks: %s" % m.constraint_checks]
        else:
            parts += ["Fitness evaluations: %s" % m.evaluations, "Generations: %s" % m.generations,
                      "Restarts: %s" % m.restarts, "Seed: %s" % m.seed]
        self.result_var.set("\n".join(parts))
        self.set_status(("%s found a valid solution (verified)." % algo) if solved
                        else "No valid solution found.")

    # ----- compare all -----
    def compare_all(self):
        if not self.active_data:
            return
        errors = validate_puzzle_data(self.active_data)
        if errors:
            self.set_status("Cannot compare: " + errors[0])
            return
        self.compare_btn.state(["disabled"])
        self.set_status("Comparing all algorithms...")
        ref = self._puzzle_ref_for_compare()

        def work():
            try:
                summary, rows = run_experiments([ref], trials=3, bt_runs=1, quick=True,
                                                log=lambda *_: None)
                err = None
            except Exception as e:
                summary, err = [], e
            self.root.after(0, lambda: self._compare_done(summary, err))

        threading.Thread(target=work, daemon=True).start()

    def _puzzle_ref_for_compare(self):
        if self.puzzle_path and os.path.exists(self.puzzle_path):
            return self.puzzle_path
        fd, tmp = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            save_puzzle_to_json(self.active_data, tmp, name=self.active_name or "custom")
            return tmp
        except Exception:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.active_data, f)
            return tmp

    def _compare_done(self, summary, err):
        self.compare_btn.state(["!disabled"])
        for i in self.tree.get_children():
            self.tree.delete(i)
        if err is not None:
            self.set_status("Compare All failed: %s" % err)
            return
        order = {"Backtracking": 0, "GA": 1, "Memetic": 2}
        for s in sorted(summary, key=lambda s: order.get(s["algorithm"], 99)):
            self.tree.insert("", tk.END, values=(
                s["algorithm"],
                "%s/%s" % (s["solved_runs"], s["trials"]),
                self._fmt(s["success_rate"]),
                self._fmt(s["avg_time"]),
                self._fmt(s["avg_best_fitness"]),
                self._fmt(s["avg_evaluations"]),
                self._fmt(s["avg_nodes"]),
                self._fmt(s["avg_generations"]),
                self._fmt(s["avg_restarts"]),
            ))
        self.set_status("Compare All complete.")

    @staticmethod
    def _fmt(value):
        return "N/A" if value is None else "%.4f" % value

    def set_status(self, text):
        self.status.config(text=text)


def main():
    root = tk.Tk()
    app = KenKenApp(root)
    root.mainloop()
    return app


if __name__ == "__main__":
    main()
