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
    def diff(self, delta: float) -> pd.Series:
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
        if lag >= values.size:
            raise ValueError("delta is too large for the series length")

        diff_values = (values[lag:] - values[:-lag]) / aligned_delta
        out_index = self._obj.index[lag:]
        return pd.Series(diff_values, index=out_index, name=self._obj.name)
