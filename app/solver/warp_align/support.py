"""Small file and vector operations shared by camera workers."""

import csv
import datetime
import hashlib
import json
from pathlib import Path as P

import numpy as np


def load(p):
    """Read the UTF-8 records shared between solver stages."""
    return json.loads(P(p).read_text(encoding="utf-8"))


def write(p, x):
    """Serialize NumPy results to strict JSON. Reject nonfinite numbers."""
    P(p).write_text(
        json.dumps(x, indent=1, default=lambda a: a.tolist(), allow_nan=False), encoding="utf-8"
    )


def sha(p):
    """Hash the complete input without loading the file into memory."""
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(p, rows):
    """Write a CSV with columns in first-observed order, including optional fields."""
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def stamp():
    """Return a timezone-aware timestamp for the start of a run."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def norm(x):
    """Return vector lengths along the last dimension."""
    return np.sqrt(np.sum(x * x, axis=-1))


def unit(x):
    """Normalize rows with a denominator floor for degenerate vectors."""
    return x / np.maximum(norm(x)[..., None], 1e-14)


def proper(A):
    """Project a batch of matrices onto SO(3). Flip the last axis to remove reflections."""
    u, s, vt = np.linalg.svd(A)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt
