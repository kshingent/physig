from __future__ import annotations

import numpy as np
import pandas as pd

from physig.utils.decorators import ensure_uniform_index


class OverrideMixin:
    """MVP overrides that operate on physical index coordinates."""

    @ensure_uniform_index
    def shift(self, delta: float) -> pd.Series:
        if not np.isfinite(delta):
            raise ValueError("delta must be finite")

        index_values = np.asarray(self._obj.index, dtype=float) + float(delta)
        shifted = self._obj.copy()
        shifted.index = pd.Index(index_values, name=self._obj.index.name)
        return shifted

    @ensure_uniform_index
    def diff(self, delta: float, *, position: str = "backward") -> pd.Series:
        """Compute a finite difference approximation of the derivative.

        Parameters
        ----------
        delta:
            Physical interval over which to compute the difference.  Must be a
            positive multiple of the index step size.
        position:
            Where the derivative is evaluated relative to the differencing window.

            * ``'backward'`` (default) – backward difference: result at the
              *right* endpoint, ``(f(t) - f(t - delta)) / delta``.
            * ``'forward'`` – forward difference: result at the *left* endpoint,
              ``(f(t + delta) - f(t)) / delta``.
            * ``'center'`` – central difference: result at the midpoint,
              ``(f(t + delta) - f(t - delta)) / (2 * delta)``.
        """
        if not np.isfinite(delta):
            raise ValueError("delta must be finite")

        step = self._get_step()
        if delta <= 0:
            raise ValueError("delta must be positive")

        lag = int(round(float(delta) / step))
        if lag < 1:
            raise ValueError("delta is smaller than the index resolution")

        aligned_delta = lag * step
        if not np.isclose(float(delta), aligned_delta, rtol=1e-6, atol=1e-12):
            raise ValueError("delta must align with the index spacing")

        values = self._obj.to_numpy(dtype=float)
        n = values.size

        if position == "backward":
            if lag >= n:
                raise ValueError("delta is too large for the series length")
            diff_values = (values[lag:] - values[:-lag]) / aligned_delta
            out_index = self._obj.index[lag:]
        elif position == "forward":
            if lag >= n:
                raise ValueError("delta is too large for the series length")
            diff_values = (values[lag:] - values[:-lag]) / aligned_delta
            out_index = self._obj.index[:-lag]
        elif position == "center":
            if 2 * lag >= n:
                raise ValueError("delta is too large for the series length")
            diff_values = (values[2 * lag :] - values[: -2 * lag]) / (2.0 * aligned_delta)
            out_index = self._obj.index[lag : n - lag]
        else:
            raise ValueError("position must be 'backward', 'forward', or 'center'")

        return pd.Series(diff_values, index=out_index, name=self._obj.name)
