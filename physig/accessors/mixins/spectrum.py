from __future__ import annotations

import numpy as np
import pandas as pd

from physig.utils.decorators import ensure_uniform_index


class SpectrumMixin:
    """Frequency-domain analysis: FFT and power spectral density."""

    @ensure_uniform_index
    def fft(self) -> pd.Series:
        """Compute the real-input FFT and return a Series with a frequency-axis index.

        The index of the returned Series is in units of 1/[index_unit] (e.g. Hz
        when the original index is in seconds).  Only non-negative frequencies are
        returned (rfft convention).

        Returns
        -------
        pd.Series
            Complex amplitudes indexed by frequency.
        """
        step = self._get_step()
        values = self._obj.to_numpy(dtype=float)
        n = len(values)
        spectrum = np.fft.rfft(values)
        freqs = np.fft.rfftfreq(n, d=step)
        index_name = (
            f"freq [1/{self._obj.index.name}]"
            if self._obj.index.name
            else "frequency"
        )
        return pd.Series(
            spectrum,
            index=pd.Index(freqs, name=index_name),
            name=self._obj.name,
        )

    @ensure_uniform_index
    def psd(self) -> pd.Series:
        """Compute the one-sided Power Spectral Density using Welch's method.

        Returns a real-valued Series indexed by frequency (Hz equivalent).
        """
        from scipy.signal import welch

        step = self._get_step()
        fs = 1.0 / step
        values = self._obj.to_numpy(dtype=float)
        freqs, power = welch(values, fs=fs, scaling="density")
        index_name = (
            f"freq [1/{self._obj.index.name}]"
            if self._obj.index.name
            else "frequency"
        )
        return pd.Series(
            power,
            index=pd.Index(freqs, name=index_name),
            name=self._obj.name,
        )
