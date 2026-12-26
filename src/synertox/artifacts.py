"""Hand-off between stage notebooks: each stage saves what the next one needs."""
from __future__ import annotations

import pickle
from pathlib import Path

STAGE1 = "stage1_data.pkl"


def save(obj, directory, name):
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / name, "wb") as f:
        pickle.dump(obj, f)
    return d / name


def load(directory, name, hint="run the previous stage notebook first"):
    p = Path(directory) / name
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; {hint}")
    with open(p, "rb") as f:
        return pickle.load(f)   # only load files this project wrote
