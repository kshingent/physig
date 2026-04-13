from __future__ import annotations

import numpy as np
import pandas as pd

from physig.utils.decorators import ensure_uniform_index


class TransformMixin:
    """Mathematical transformations: integration, resampling, and quantization."""

    @ensure_uniform_index
    def integrate(self) -> pd.Series:
        """Cumulative trapezoidal integration with respect to the physical index.

        Returns a Series with the same index as the input whose values are the
        running integral starting from 0 at the first index point.
        """
        step = self._get_step()
        values = self._obj.to_numpy(dtype=float)
        # Trapezoidal cumulative sum: result[0] = 0, result[i] = sum of trapezoids
        integrated = np.zeros_like(values)
        integrated[1:] = np.cumsum((values[:-1] + values[1:]) / 2.0 * step)
        return pd.Series(integrated, index=self._obj.index, name=self._obj.name)

    def interp_like(self, other: pd.Series) -> pd.Series:
        """Interpolate this Series onto the physical index of *other*.

        Parameters
        ----------
        other:
            Target Series whose index defines the new physical coordinates.
        """
        from physig.core.validation import _as_float_index

        src_x = np.asarray(self._obj.index, dtype=float)
        dst_x = _as_float_index(other.index)
        src_y = self._obj.to_numpy(dtype=float)
        interpolated = np.interp(dst_x, src_x, src_y)
        return pd.Series(interpolated, index=other.index, name=self._obj.name)

    def quantize(self, step: float) -> pd.Series:
        """Quantize signal values to the nearest multiple of *step*.

        Simulates analog-to-digital converter (ADC) quantization or any
        fixed-resolution discretization of the amplitude axis.

        Parameters
        ----------
        step:
            Quantization resolution (must be positive).  Each sample value is
            rounded to the nearest ``n * step`` for integer *n*.

        Returns
        -------
        pd.Series
            Series with the same index and quantized values.
        """
        if not np.isfinite(step):
            raise ValueError("step must be finite")
        if step <= 0:
            raise ValueError("step must be positive")
        values = self._obj.to_numpy(dtype=float)
        quantized = np.round(values / step) * step
        return pd.Series(quantized, index=self._obj.index, name=self._obj.name)
