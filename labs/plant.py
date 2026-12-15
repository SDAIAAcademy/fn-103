"""Helpers for the FN-103 labs: the log of a seawater desalination plant (the case organisation), checks and
safety nets.

    import plant as U

Everything here is plain NumPy and the standard library. Nothing calls a model.

Environment variables
    FN103_QUICK=1      smaller matrices and fewer simulated months, for a fast run
    FN103_STRICT=1     solution runs: a failed check stops the run
    FN103_WRITE_REF=1  the trainer's run that writes data/reference/ (the safety nets read it)
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

for _stream in (sys.stdout, sys.stderr):  # a Windows console or a redirected run may not default to UTF-8
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

LABS = Path(__file__).resolve().parent
DATA = LABS / "data"
REF = DATA / "reference"

QUICK = os.environ.get("FN103_QUICK", "0") == "1"
STRICT = os.environ.get("FN103_STRICT", "0") == "1"
WRITE_REF = os.environ.get("FN103_WRITE_REF", "0") == "1"
MODE = "quick" if QUICK else "full"
SEED = 103

CHANNELS = ["flow_m3h", "pressure_bar", "power_kw", "current_a",
            "vibration_mms", "bearing_temp_c", "speed_rpm", "run_hours_k"]


def pick(full, quick):
    """The full value, or the small one in quick mode."""
    return quick if QUICK else full


# ---------------------------------------------------------------- checks and safety nets

def check(ok, what: str) -> bool:
    """Print a tick or a cross. In a solution run (FN103_STRICT=1) a cross stops the run."""
    ok = bool(ok)
    print(("✅ " if ok else "❌ ") + what)
    if STRICT and not ok:
        raise AssertionError(what)
    return ok


def hand_check(hand, computed: dict, tol: float = 0.01) -> bool:
    """Compare the answers you worked out by hand with the values the code computed.

    hand is the dictionary your my_hand_answers() returns, or None when it is not written yet.
    A shape is compared exactly; a number may differ by tol.
    """
    if hand is None:
        print("✏️ Hand answers not entered yet. Do them on paper first, then fill in my_hand_answers().")
        if STRICT:
            raise AssertionError("hand answers missing in a solution run")
        return False
    all_ok = True
    for key, value in computed.items():
        mine = hand.get(key)
        if mine is None:
            ok, shown = False, "missing"
        elif isinstance(value, (tuple, list, str)):
            ok, shown = tuple(mine) == tuple(value) if not isinstance(value, str) else mine == value, mine
        else:
            ok, shown = abs(float(mine) - float(value)) <= tol, mine
        all_ok &= ok
        code = value if isinstance(value, (tuple, list, str)) else round(float(value), 4)
        print(f"{'✅' if ok else '❌'} {key:<22} by hand: {shown!s:<12} by code: {code}")
    if STRICT and not all_ok:
        raise AssertionError("a hand answer and the code disagree")
    return all_ok


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return {"__array__": v.tolist()}
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def _unjson(v):
    if isinstance(v, dict):
        if "__array__" in v:
            return np.array(v["__array__"])
        return {k: _unjson(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unjson(x) for x in v]
    return v


def keep(lab: str, name: str, value):
    """Return value. In the trainer's run, also store it as the reference of this exercise."""
    if WRITE_REF:
        REF.mkdir(parents=True, exist_ok=True)
        path = REF / f"{lab}.{MODE}.json"
        store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        store[name] = _jsonable(value)
        path.write_text(json.dumps(store, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return value


def reference(lab: str, name: str):
    """The reference result of an exercise, so the cells after it run when it is not done yet."""
    if STRICT:
        raise AssertionError(f"the solution run reached the safety net of {lab}/{name}")
    print(f"↪ exercise not done yet: using the reference result for {name}")
    store = json.loads((REF / f"{lab}.{MODE}.json").read_text(encoding="utf-8"))
    return _unjson(store[name])


# ---------------------------------------------------------------- loading the plant log

def _rows(name: str) -> tuple[list[str], list[list[str]]]:
    with open(DATA / name, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def pumps(file: str = "pumps.csv"):
    """names (list of 40), kinds (list of 40), X: array (40, 8), one row per pump, columns as CHANNELS."""
    _, rows = _rows(file)
    names = [r[0] for r in rows]
    kinds = [r[1] for r in rows]
    X = np.array([[float(v) for v in r[2:]] for r in rows])
    return names, kinds, X


def scaled(X: np.ndarray) -> np.ndarray:
    """Each column minus its mean, divided by its standard deviation (z-scores)."""
    return (X - X.mean(axis=0)) / X.std(axis=0)


def hourly():
    """tags (list of 10), H: array (720, 10), one row per hour of high-pressure train A."""
    header, rows = _rows("hourly.csv")
    return header, np.array([[float(v) for v in r] for r in rows])


def vibration_xy() -> np.ndarray:
    """Array (240, 2): the two axes of the vibration sensor on pump P17, in mm/s."""
    _, rows = _rows("vibration_xy.csv")
    return np.array([[float(v) for v in r] for r in rows])


def daily(file: str = "daily.csv") -> dict:
    """Arrays by name: day, flow (thousand cubic metres), ft_a, ft_b (the two meters), energy (MWh)."""
    _, rows = _rows(file)
    A = np.array([[float(v) for v in r] for r in rows])
    return {"day": A[:, 0], "flow": A[:, 1], "ft_a": A[:, 2], "ft_b": A[:, 3], "energy": A[:, 4]}


def js(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def alarm_log():
    """fault, alarm: two arrays of 0 and 1, one entry per pump per day for a year (14,600)."""
    _, rows = _rows("alarm_log.csv")
    A = np.array([[int(r[2]), int(r[3])] for r in rows])
    return A[:, 0], A[:, 1]


def failures_daily() -> np.ndarray:
    _, rows = _rows("failures_daily.csv")
    return np.array([int(r[1]) for r in rows])


def pressure_noise() -> np.ndarray:
    _, rows = _rows("pressure_noise.csv")
    return np.array([float(r[0]) for r in rows])


def notes():
    """notes, queries (lists of dictionaries), N: array (30, 384), Q: array (6, 384)."""
    d = js("notes.json")
    z = np.load(DATA / "notes_embeddings.npz")
    return d["notes"], d["queries"], z["notes"], z["queries"]


# ---------------------------------------------------------------- plotting

def plt():
    """matplotlib.pyplot with the course defaults; draws to nothing when run as a script."""
    import matplotlib
    if "ipykernel" not in sys.modules:
        import warnings
        matplotlib.use("Agg")
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
    import matplotlib.pyplot as p
    p.rcParams.update({"figure.figsize": (7, 4), "axes.spines.top": False, "axes.spines.right": False,
                       "axes.grid": True, "grid.alpha": 0.25, "font.size": 11})
    return p


def table(header: list[str], rows: list[list], fmt: str = "{:.4g}") -> None:
    """Print a small aligned table."""
    cells = [[fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in cells)) for i, h in enumerate(header)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for r in cells:
        print("  ".join(c.rjust(w) if c.replace(".", "").replace("-", "").replace("e", "").replace("+", "").isdigit() else c.ljust(w)
                        for c, w in zip(r, widths)))
