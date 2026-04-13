import numpy as np
import pytest

import physig  # noqa: F401


def test_lowpass_attenuates_high_frequency(sine_series):
    # sine_series is 5 Hz; lowpass at 2 Hz should heavily attenuate it
    result = sine_series.psg.lowpass(2.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) < 0.1


def test_highpass_passes_high_frequency(sine_series):
    # sine_series is 5 Hz; highpass at 2 Hz should pass most of it
    result = sine_series.psg.highpass(2.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) > 0.8


def test_lowpass_cutoff_zero_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.lowpass(0.0)


def test_lowpass_cutoff_above_nyquist_raises(sine_series):
    # fs = 1000 Hz, Nyquist = 500 Hz
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.lowpass(500.0)


def test_highpass_cutoff_zero_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.highpass(0.0)


def test_residue_is_complement_of_lowpass(sine_series):
    filtered = sine_series.psg.lowpass(2.0)
    res = filtered.psg.residue()
    reconstructed = filtered.to_numpy() + res.to_numpy()
    np.testing.assert_allclose(reconstructed, sine_series.to_numpy(), atol=1e-10)


def test_residue_without_filter_raises(sine_series):
    with pytest.raises(RuntimeError, match="residue"):
        sine_series.psg.residue()


def test_lowpass_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.lowpass(2.0)
