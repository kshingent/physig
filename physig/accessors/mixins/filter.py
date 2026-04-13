from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from physig.utils.decorators import ensure_uniform_index


class FilterMixin:
    """Filtering and residue extraction with physically-specified cutoff."""

    @ensure_uniform_index
    def lowpass(self, cutoff: float) -> pd.Series:
        """Apply a Butterworth low-pass filter.

        Parameters
        ----------
        cutoff:
            Cutoff frequency in the same physical units as 1/index_step (e.g. Hz).
        """
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        step = self._get_step()
        fs = 1.0 / step
        nyq = fs / 2.0
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        sos = butter(4, cutoff / nyq, btype="low", output="sos")
        filtered = sosfiltfilt(sos, self._obj.to_numpy(dtype=float))
        result = pd.Series(filtered, index=self._obj.index, name=self._obj.name)
        result.attrs["_physig_residue_source"] = self._obj.copy()
        return result

    @ensure_uniform_index
    def highpass(self, cutoff: float) -> pd.Series:
        """Apply a Butterworth high-pass filter.

        Parameters
        ----------
        cutoff:
            Cutoff frequency in the same physical units as 1/index_step (e.g. Hz).
        """
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        step = self._get_step()
        fs = 1.0 / step
        nyq = fs / 2.0
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        sos = butter(4, cutoff / nyq, btype="high", output="sos")
        filtered = sosfiltfilt(sos, self._obj.to_numpy(dtype=float))
        result = pd.Series(filtered, index=self._obj.index, name=self._obj.name)
        result.attrs["_physig_residue_source"] = self._obj.copy()
        return result

    @ensure_uniform_index
    def residue(self) -> pd.Series:
        """Return the component removed by the previous filter operation.

        Computes ``original - filtered`` using the source stored in attrs.
        """
        source = self._obj.attrs.get("_physig_residue_source")
        if source is None:
            raise RuntimeError(
                "residue() requires the Series to be the output of lowpass() or highpass()"
            )
        residual = source.to_numpy(dtype=float) - self._obj.to_numpy(dtype=float)
        return pd.Series(residual, index=self._obj.index, name=self._obj.name)
