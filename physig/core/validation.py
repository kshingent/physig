from __future__ import annotations

import numpy as np
import pandas as pd


def _as_float_index(index: pd.Index) -> np.ndarray:
    """Convert a pandas index to a finite float array."""
    try:
        values = np.asarray(index, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("Physig requires a numeric index for physical coordinates") from exc

    if values.ndim != 1:
        raise ValueError("Index must be one-dimensional")
    if values.size < 2:
        raise ValueError("At least two index points are required")
    if not np.all(np.isfinite(values)):
        raise ValueError("Index contains non-finite values")
    return values


def detect_index_step(index: pd.Index, *, rtol: float = 1e-6, atol: float = 1e-12) -> float:
    """Return the constant step size for a uniformly sampled index."""
    values = _as_float_index(index)
    diffs = np.diff(values)

    if not np.all(diffs > 0):
        raise ValueError("Index must be strictly increasing")

    step = float(np.median(diffs))
    if not np.allclose(diffs, step, rtol=rtol, atol=atol):
        raise ValueError("Index must be uniformly spaced for physig operations")
    return step


def validate_uniform_series(series: pd.Series) -> float:
    """Validate a series index and return its step size."""
    return detect_index_step(series.index)
