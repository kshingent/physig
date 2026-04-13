"""Tests for bandpass, bandstop, ideal_lowpass, ideal_highpass,
ideal_bandpass, and ideal_bandstop filter methods."""
import numpy as np
import pytest

import physig  # noqa: F401


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


# sine_series (5 Hz) and non_uniform_series are inherited from conftest.py.


# ---------------------------------------------------------------------------
# bandpass
# ---------------------------------------------------------------------------


def test_bandpass_passes_frequency_in_band(sine_series):
    # 5 Hz signal: bandpass 3–8 Hz should pass most of it
    result = sine_series.psg.bandpass(3.0, 8.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) > 0.8


def test_bandpass_attenuates_frequency_outside_band(sine_series):
    # 5 Hz signal: bandpass 20–100 Hz should heavily attenuate it
    result = sine_series.psg.bandpass(20.0, 100.0)
    assert np.max(np.abs(result.to_numpy())) < 0.1


def test_bandpass_invalid_low_cutoff_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.bandpass(0.0, 10.0)


def test_bandpass_high_not_greater_than_low_raises(sine_series):
    with pytest.raises(ValueError, match="greater than"):
        sine_series.psg.bandpass(10.0, 5.0)


def test_bandpass_high_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.bandpass(10.0, 500.0)


def test_bandpass_residue_complements_original(sine_series):
    filtered = sine_series.psg.bandpass(3.0, 8.0)
    res = filtered.psg.residue()
    np.testing.assert_allclose(
        filtered.to_numpy() + res.to_numpy(), sine_series.to_numpy(), atol=1e-10
    )


# ---------------------------------------------------------------------------
# bandstop
# ---------------------------------------------------------------------------


def test_bandstop_attenuates_frequency_in_band(sine_series):
    # 5 Hz signal: bandstop 3–8 Hz should attenuate it.
    # A 4th-order Butterworth has finite roll-off; allow up to 0.15.
    result = sine_series.psg.bandstop(3.0, 8.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) < 0.15


def test_bandstop_passes_frequency_outside_band(sine_series):
    # 5 Hz signal: bandstop 20–100 Hz should leave 5 Hz untouched
    result = sine_series.psg.bandstop(20.0, 100.0)
    assert np.max(np.abs(result.to_numpy())) > 0.8


def test_bandstop_invalid_low_cutoff_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.bandstop(0.0, 10.0)


def test_bandstop_high_not_greater_than_low_raises(sine_series):
    with pytest.raises(ValueError, match="greater than"):
        sine_series.psg.bandstop(10.0, 5.0)


def test_bandstop_high_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.bandstop(10.0, 500.0)


def test_bandstop_residue_complements_original(sine_series):
    filtered = sine_series.psg.bandstop(3.0, 8.0)
    res = filtered.psg.residue()
    np.testing.assert_allclose(
        filtered.to_numpy() + res.to_numpy(), sine_series.to_numpy(), atol=1e-10
    )


# ---------------------------------------------------------------------------
# ideal_lowpass
# ---------------------------------------------------------------------------


def test_ideal_lowpass_attenuates_high_frequency(sine_series):
    result = sine_series.psg.ideal_lowpass(2.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) < 0.01


def test_ideal_lowpass_passes_low_frequency(sine_series):
    result = sine_series.psg.ideal_lowpass(10.0)
    assert np.max(np.abs(result.to_numpy())) > 0.9


def test_ideal_lowpass_invalid_cutoff_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.ideal_lowpass(0.0)


def test_ideal_lowpass_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.ideal_lowpass(500.0)


def test_ideal_lowpass_residue_complements_original(sine_series):
    filtered = sine_series.psg.ideal_lowpass(2.0)
    res = filtered.psg.residue()
    np.testing.assert_allclose(
        filtered.to_numpy() + res.to_numpy(), sine_series.to_numpy(), atol=1e-10
    )


# ---------------------------------------------------------------------------
# ideal_highpass
# ---------------------------------------------------------------------------


def test_ideal_highpass_passes_high_frequency(sine_series):
    result = sine_series.psg.ideal_highpass(2.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) > 0.9


def test_ideal_highpass_attenuates_low_frequency(sine_series):
    result = sine_series.psg.ideal_highpass(10.0)
    assert np.max(np.abs(result.to_numpy())) < 0.01


def test_ideal_highpass_invalid_cutoff_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.ideal_highpass(0.0)


def test_ideal_highpass_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.ideal_highpass(500.0)


# ---------------------------------------------------------------------------
# ideal_bandpass
# ---------------------------------------------------------------------------


def test_ideal_bandpass_passes_signal_in_band(sine_series):
    result = sine_series.psg.ideal_bandpass(3.0, 8.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) > 0.9


def test_ideal_bandpass_attenuates_signal_outside_band(sine_series):
    result = sine_series.psg.ideal_bandpass(20.0, 100.0)
    assert np.max(np.abs(result.to_numpy())) < 0.01


def test_ideal_bandpass_invalid_low_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.ideal_bandpass(0.0, 10.0)


def test_ideal_bandpass_high_not_greater_than_low_raises(sine_series):
    with pytest.raises(ValueError, match="greater than"):
        sine_series.psg.ideal_bandpass(10.0, 5.0)


def test_ideal_bandpass_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.ideal_bandpass(10.0, 500.0)


# ---------------------------------------------------------------------------
# ideal_bandstop
# ---------------------------------------------------------------------------


def test_ideal_bandstop_attenuates_signal_in_band(sine_series):
    result = sine_series.psg.ideal_bandstop(3.0, 8.0)
    assert result.index.equals(sine_series.index)
    assert np.max(np.abs(result.to_numpy())) < 0.01


def test_ideal_bandstop_passes_signal_outside_band(sine_series):
    result = sine_series.psg.ideal_bandstop(20.0, 100.0)
    assert np.max(np.abs(result.to_numpy())) > 0.9


def test_ideal_bandstop_invalid_low_raises(sine_series):
    with pytest.raises(ValueError, match="positive"):
        sine_series.psg.ideal_bandstop(0.0, 10.0)


def test_ideal_bandstop_high_not_greater_than_low_raises(sine_series):
    with pytest.raises(ValueError, match="greater than"):
        sine_series.psg.ideal_bandstop(10.0, 5.0)


def test_ideal_bandstop_above_nyquist_raises(sine_series):
    with pytest.raises(ValueError, match="Nyquist"):
        sine_series.psg.ideal_bandstop(10.0, 500.0)
