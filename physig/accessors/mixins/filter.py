from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from physig.utils.decorators import ensure_uniform_index


class FilterMixin:
    """Filtering and residue extraction with physically-specified cutoff."""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fs_nyq(self) -> tuple[float, float]:
        """Return (fs, nyq) derived from the uniform index step."""
        step = self._get_step()
        fs = 1.0 / step
        return fs, fs / 2.0

    def _butter_filter(self, Wn: float | list[float], btype: str) -> pd.Series:
        """Apply a 4th-order Butterworth filter and tag for residue()."""
        sos = butter(4, Wn, btype=btype, output="sos")
        filtered = sosfiltfilt(sos, self._obj.to_numpy(dtype=float))
        result = pd.Series(filtered, index=self._obj.index, name=self._obj.name)
        result.attrs["_physig_residue_source"] = self._obj.copy()
        return result

    def _ideal_filter(self, mask: np.ndarray) -> pd.Series:
        """Apply a brick-wall (ideal) filter defined by a boolean frequency mask."""
        values = self._obj.to_numpy(dtype=float)
        n = len(values)
        spectrum = np.fft.rfft(values)
        filtered_spectrum = spectrum * mask
        filtered = np.fft.irfft(filtered_spectrum, n=n)
        result = pd.Series(filtered, index=self._obj.index, name=self._obj.name)
        result.attrs["_physig_residue_source"] = self._obj.copy()
        return result

    # ------------------------------------------------------------------
    # Butterworth filters
    # ------------------------------------------------------------------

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
        fs, nyq = self._fs_nyq()
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        return self._butter_filter(cutoff / nyq, "low")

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
        fs, nyq = self._fs_nyq()
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        return self._butter_filter(cutoff / nyq, "high")

    @ensure_uniform_index
    def bandpass(self, low_cutoff: float, high_cutoff: float) -> pd.Series:
        """Apply a Butterworth band-pass filter.

        Parameters
        ----------
        low_cutoff:
            Lower cutoff frequency (must be positive and below *high_cutoff*).
        high_cutoff:
            Upper cutoff frequency (must be below the Nyquist frequency).
        """
        if low_cutoff <= 0:
            raise ValueError("low_cutoff must be positive")
        if high_cutoff <= low_cutoff:
            raise ValueError("high_cutoff must be greater than low_cutoff")
        fs, nyq = self._fs_nyq()
        if high_cutoff >= nyq:
            raise ValueError(f"high_cutoff must be less than Nyquist frequency ({nyq})")
        return self._butter_filter([low_cutoff / nyq, high_cutoff / nyq], "bandpass")

    @ensure_uniform_index
    def bandstop(self, low_cutoff: float, high_cutoff: float) -> pd.Series:
        """Apply a Butterworth band-stop (notch) filter.

        Parameters
        ----------
        low_cutoff:
            Lower cutoff frequency (must be positive and below *high_cutoff*).
        high_cutoff:
            Upper cutoff frequency (must be below the Nyquist frequency).
        """
        if low_cutoff <= 0:
            raise ValueError("low_cutoff must be positive")
        if high_cutoff <= low_cutoff:
            raise ValueError("high_cutoff must be greater than low_cutoff")
        fs, nyq = self._fs_nyq()
        if high_cutoff >= nyq:
            raise ValueError(f"high_cutoff must be less than Nyquist frequency ({nyq})")
        return self._butter_filter([low_cutoff / nyq, high_cutoff / nyq], "bandstop")

    # ------------------------------------------------------------------
    # Ideal (brick-wall) filters
    # ------------------------------------------------------------------

    @ensure_uniform_index
    def ideal_lowpass(self, cutoff: float) -> pd.Series:
        """Apply an ideal (brick-wall) low-pass filter via FFT.

        Parameters
        ----------
        cutoff:
            Cutoff frequency.  All components above this frequency are zeroed.
        """
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        fs, nyq = self._fs_nyq()
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        step = self._get_step()
        n = len(self._obj)
        freqs = np.fft.rfftfreq(n, d=step)
        mask = freqs <= cutoff
        return self._ideal_filter(mask)

    @ensure_uniform_index
    def ideal_highpass(self, cutoff: float) -> pd.Series:
        """Apply an ideal (brick-wall) high-pass filter via FFT.

        Parameters
        ----------
        cutoff:
            Cutoff frequency.  All components below this frequency are zeroed.
        """
        if cutoff <= 0:
            raise ValueError("cutoff must be positive")
        fs, nyq = self._fs_nyq()
        if cutoff >= nyq:
            raise ValueError(f"cutoff must be less than Nyquist frequency ({nyq})")
        step = self._get_step()
        n = len(self._obj)
        freqs = np.fft.rfftfreq(n, d=step)
        mask = freqs >= cutoff
        return self._ideal_filter(mask)

    @ensure_uniform_index
    def ideal_bandpass(self, low_cutoff: float, high_cutoff: float) -> pd.Series:
        """Apply an ideal (brick-wall) band-pass filter via FFT.

        Parameters
        ----------
        low_cutoff:
            Lower cutoff frequency.
        high_cutoff:
            Upper cutoff frequency.
        """
        if low_cutoff <= 0:
            raise ValueError("low_cutoff must be positive")
        if high_cutoff <= low_cutoff:
            raise ValueError("high_cutoff must be greater than low_cutoff")
        fs, nyq = self._fs_nyq()
        if high_cutoff >= nyq:
            raise ValueError(f"high_cutoff must be less than Nyquist frequency ({nyq})")
        step = self._get_step()
        n = len(self._obj)
        freqs = np.fft.rfftfreq(n, d=step)
        mask = (freqs >= low_cutoff) & (freqs <= high_cutoff)
        return self._ideal_filter(mask)

    @ensure_uniform_index
    def ideal_bandstop(self, low_cutoff: float, high_cutoff: float) -> pd.Series:
        """Apply an ideal (brick-wall) band-stop filter via FFT.

        Parameters
        ----------
        low_cutoff:
            Lower cutoff frequency.
        high_cutoff:
            Upper cutoff frequency.
        """
        if low_cutoff <= 0:
            raise ValueError("low_cutoff must be positive")
        if high_cutoff <= low_cutoff:
            raise ValueError("high_cutoff must be greater than low_cutoff")
        fs, nyq = self._fs_nyq()
        if high_cutoff >= nyq:
            raise ValueError(f"high_cutoff must be less than Nyquist frequency ({nyq})")
        step = self._get_step()
        n = len(self._obj)
        freqs = np.fft.rfftfreq(n, d=step)
        mask = (freqs <= low_cutoff) | (freqs >= high_cutoff)
        return self._ideal_filter(mask)

    # ------------------------------------------------------------------
    # Residue
    # ------------------------------------------------------------------

    @ensure_uniform_index
    def residue(self) -> pd.Series:
        """Return the component removed by the previous filter operation.

        Computes ``original - filtered`` using the source stored in attrs.
        """
        source = self._obj.attrs.get("_physig_residue_source")
        if source is None:
            raise RuntimeError(
                "residue() requires the Series to be the output of a filter method"
            )
        residual = source.to_numpy(dtype=float) - self._obj.to_numpy(dtype=float)
        return pd.Series(residual, index=self._obj.index, name=self._obj.name)
