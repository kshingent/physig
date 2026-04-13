from __future__ import annotations

import numpy as np
import pandas as pd

from physig.utils.decorators import ensure_uniform_index


class SpectrumMixin:
    """Frequency-domain analysis: FFT, PSD, cepstrum, and Hilbert transform."""

    def _freq_index_name(self) -> str:
        """Derive a frequency-axis index name from the current index name."""
        return (
            f"freq [1/{self._obj.index.name}]"
            if self._obj.index.name
            else "frequency"
        )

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
        return pd.Series(
            spectrum,
            index=pd.Index(freqs, name=self._freq_index_name()),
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
        return pd.Series(
            power,
            index=pd.Index(freqs, name=self._freq_index_name()),
            name=self._obj.name,
        )

    @ensure_uniform_index
    def cepstrum(self) -> pd.Series:
        """Compute the real cepstrum of the signal.

        The real cepstrum is the IFFT of the log-magnitude spectrum:
        ``c(τ) = IFFT(log|FFT(x)|)``.  The result is indexed by *quefrency*
        which has the same physical units as the original time index.

        Returns
        -------
        pd.Series
            Real-valued cepstrum indexed by quefrency.
        """
        step = self._get_step()
        values = self._obj.to_numpy(dtype=float)
        n = len(values)
        spectrum = np.fft.fft(values)
        log_magnitude = np.log(np.abs(spectrum) + 1e-12)
        ceps = np.fft.ifft(log_magnitude).real
        quefrency = np.arange(n) * step
        index_name = (
            f"quefrency [{self._obj.index.name.split('[')[1]}"
            if self._obj.index.name and "[" in self._obj.index.name
            else "quefrency"
        )
        return pd.Series(
            ceps,
            index=pd.Index(quefrency, name=index_name),
            name=self._obj.name,
        )

    @ensure_uniform_index
    def hilbert(self) -> pd.Series:
        """Compute the analytic signal via the Hilbert transform.

        Uses ``scipy.signal.hilbert`` to construct the analytic signal whose
        real part is the original signal and whose imaginary part is the
        Hilbert transform.

        Returns
        -------
        pd.Series
            Complex-valued analytic signal with the same index as the input.
        """
        from scipy.signal import hilbert as scipy_hilbert

        values = self._obj.to_numpy(dtype=float)
        analytic = scipy_hilbert(values)
        return pd.Series(analytic, index=self._obj.index, name=self._obj.name)
