"""Tests for psg.cepstrum() and psg.hilbert()."""
import numpy as np
import pytest

import physig  # noqa: F401


# ---------------------------------------------------------------------------
# cepstrum
# ---------------------------------------------------------------------------


def test_cepstrum_returns_correct_length(sine_series):
    result = sine_series.psg.cepstrum()
    assert len(result) == len(sine_series)


def test_cepstrum_is_real_valued(sine_series):
    result = sine_series.psg.cepstrum()
    assert np.all(np.isreal(result.to_numpy()))


def test_cepstrum_index_starts_at_zero(sine_series):
    result = sine_series.psg.cepstrum()
    assert result.index[0] == pytest.approx(0.0)


def test_cepstrum_index_step_matches_original(sine_series):
    step = 0.001
    result = sine_series.psg.cepstrum()
    quefrency = result.index.to_numpy(dtype=float)
    diffs = np.diff(quefrency)
    np.testing.assert_allclose(diffs, step, rtol=1e-6)


def test_cepstrum_index_has_name(sine_series):
    result = sine_series.psg.cepstrum()
    assert result.index.name is not None


def test_cepstrum_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.cepstrum()


# ---------------------------------------------------------------------------
# hilbert
# ---------------------------------------------------------------------------


def test_hilbert_returns_correct_length(sine_series):
    result = sine_series.psg.hilbert()
    assert len(result) == len(sine_series)


def test_hilbert_preserves_index(sine_series):
    result = sine_series.psg.hilbert()
    assert result.index.equals(sine_series.index)


def test_hilbert_is_complex(sine_series):
    result = sine_series.psg.hilbert()
    assert np.iscomplexobj(result.to_numpy())


def test_hilbert_real_part_matches_original(sine_series):
    result = sine_series.psg.hilbert()
    np.testing.assert_allclose(
        result.to_numpy().real, sine_series.to_numpy(), atol=1e-10
    )


def test_hilbert_envelope_approximates_unity_for_sine(sine_series):
    # For a pure sine, |analytic signal| ≈ amplitude (1.0)
    result = sine_series.psg.hilbert()
    envelope = np.abs(result.to_numpy())
    # Ignore edge effects (first/last 5 %)
    n = len(envelope)
    trim = n // 20
    np.testing.assert_allclose(envelope[trim:-trim], 1.0, atol=0.05)


def test_hilbert_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.hilbert()
