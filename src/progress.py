"""Progress events shared by the solvers and the Tkinter UI.

This module is deliberately tiny and dependency-free.  Solvers only call
``make_progress`` when a caller supplied an ``on_progress`` callback, so normal
runs (CLI, experiments, tests) behave exactly as before.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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
