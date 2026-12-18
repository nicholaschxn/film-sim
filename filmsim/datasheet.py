"""Load digitized datasheet CSVs from data/.

The CSVs start with '#' provenance comments followed by a normal header row.
(np.genfromtxt(names=True) would take column names from the first comment line,
so use this loader instead.)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_csv(path: str | Path) -> dict[str, np.ndarray]:
    """Return {column name: array}. Numeric columns become float arrays."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = DATA_DIR / path
    with open(path, newline="") as f:
        rows = list(csv.reader(line for line in f if not line.lstrip().startswith("#")))
    header, body = rows[0], rows[1:]
    out = {}
    for i, name in enumerate(header):
        col = [r[i] for r in body]
        try:
            out[name] = np.array(col, dtype=float)
        except ValueError:
            out[name] = np.array(col, dtype=object)
    return out


def source_notes(path: str | Path) -> list[str]:
    """Return the '#' provenance lines at the top of a CSV (without the '# ')."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = DATA_DIR / path
    notes = []
    with open(path) as f:
        for line in f:
            if not line.startswith("#"):
                break
            notes.append(line[1:].strip())
    return notes
