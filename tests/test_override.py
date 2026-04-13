import numpy as np
import pytest

import physig  # noqa: F401


def test_accessor_is_registered(uniform_linear_series):
    assert hasattr(uniform_linear_series, "psg")


def test_shift_moves_index_by_physical_delta(uniform_linear_series):
    shifted = uniform_linear_series.psg.shift(0.5)

    np.testing.assert_allclose(
        shifted.index.to_numpy(dtype=float),
        uniform_linear_series.index.to_numpy(dtype=float) + 0.5,
    )
    np.testing.assert_allclose(shifted.to_numpy(), uniform_linear_series.to_numpy())


def test_diff_returns_expected_slope_for_linear_signal(uniform_linear_series):
    out = uniform_linear_series.psg.diff(0.2)
    assert np.allclose(out.to_numpy(), 2.0)
    assert len(out) == len(uniform_linear_series) - 2


def test_diff_rejects_non_aligned_delta(uniform_linear_series):
    with pytest.raises(ValueError, match="align"):
        uniform_linear_series.psg.diff(0.15)


def test_shift_rejects_non_uniform_index(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.shift(0.1)


def test_diff_rejects_non_positive_delta(uniform_linear_series):
    with pytest.raises(ValueError, match="positive"):
        uniform_linear_series.psg.diff(0.0)


def test_diff_rejects_too_large_delta(uniform_linear_series):
    too_large = float(uniform_linear_series.index[-1] - uniform_linear_series.index[0]) + 0.1
    with pytest.raises(ValueError, match="too large"):
        uniform_linear_series.psg.diff(too_large)


def test_diff_sine_approximates_derivative(sine_series):
    step = 0.001
    out = sine_series.psg.diff(step)

    x = out.index.to_numpy(dtype=float)
    expected = 2.0 * np.pi * 5.0 * np.cos(2.0 * np.pi * 5.0 * x)
    assert np.max(np.abs(out.to_numpy() - expected)) < 0.6
