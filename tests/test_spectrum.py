import numpy as np
import pandas as pd
import pytest

import physig  # noqa: F401


def test_fft_returns_correct_length(sine_series):
    result = sine_series.psg.fft()
    n = len(sine_series)
    assert len(result) == n // 2 + 1


def test_fft_index_is_frequency_axis(sine_series):
    result = sine_series.psg.fft()
    step = 0.001
    fs = 1.0 / step
    n = len(sine_series)
    expected_freqs = np.fft.rfftfreq(n, d=step)
    np.testing.assert_allclose(result.index.to_numpy(dtype=float), expected_freqs)


def test_fft_peak_at_signal_frequency(sine_series):
    result = sine_series.psg.fft()
    freqs = result.index.to_numpy(dtype=float)
    magnitudes = np.abs(result.to_numpy())
    peak_freq = freqs[np.argmax(magnitudes)]
    assert abs(peak_freq - 5.0) < 0.5


def test_fft_index_has_name(sine_series):
    result = sine_series.psg.fft()
    assert result.index.name is not None


def test_psd_returns_real_values(sine_series):
    result = sine_series.psg.psd()
    assert np.all(np.isreal(result.to_numpy()))


def test_psd_peak_at_signal_frequency(sine_series):
    result = sine_series.psg.psd()
    freqs = result.index.to_numpy(dtype=float)
    power = result.to_numpy(dtype=float)
    peak_freq = freqs[np.argmax(power)]
    # Welch default nperseg yields ~3.9 Hz resolution at fs=1kHz; allow 2 bins
    assert abs(peak_freq - 5.0) < 2.0


def test_psd_index_has_name(sine_series):
    result = sine_series.psg.psd()
    assert result.index.name is not None


def test_fft_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.fft()


def test_psd_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.psd()
