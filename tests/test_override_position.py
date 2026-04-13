"""Tests for the position parameter added to psg.diff()."""
import numpy as np
import pytest

import physig  # noqa: F401


def test_diff_backward_matches_default(sine_series):
    # position='backward' must produce identical results to the unkeyed call
    step = 0.001
    result_default = sine_series.psg.diff(step)
    result_backward = sine_series.psg.diff(step, position="backward")
    np.testing.assert_array_equal(result_backward.to_numpy(), result_default.to_numpy())
    assert result_backward.index.equals(result_default.index)


def test_diff_forward_correct_index(uniform_linear_series):
    # forward diff: result annotated at left endpoint
    out = uniform_linear_series.psg.diff(0.2, position="forward")
    assert len(out) == len(uniform_linear_series) - 2
    # index should start at the first element, not the third
    np.testing.assert_allclose(
        out.index[0],
        uniform_linear_series.index[0],
        atol=1e-12,
    )


def test_diff_forward_correct_values(uniform_linear_series):
    # For a linear signal y = 2x + 1, the derivative is 2.0 regardless of position
    out = uniform_linear_series.psg.diff(0.1, position="forward")
    np.testing.assert_allclose(out.to_numpy(), 2.0, atol=1e-10)


def test_diff_center_correct_length(uniform_linear_series):
    # Central diff with lag=2 removes lag points from each end
    out = uniform_linear_series.psg.diff(0.2, position="center")
    lag = 2
    assert len(out) == len(uniform_linear_series) - 2 * lag


def test_diff_center_correct_index(uniform_linear_series):
    # Index starts at uniform_linear_series.index[lag]
    out = uniform_linear_series.psg.diff(0.2, position="center")
    lag = 2
    np.testing.assert_allclose(
        out.index[0],
        uniform_linear_series.index[lag],
        atol=1e-12,
    )


def test_diff_center_correct_values(uniform_linear_series):
    # Central diff of y = 2x + 1 yields 2.0
    out = uniform_linear_series.psg.diff(0.1, position="center")
    np.testing.assert_allclose(out.to_numpy(), 2.0, atol=1e-10)


def test_diff_center_approximates_sine_derivative(sine_series):
    step = 0.001
    out = sine_series.psg.diff(step, position="center")
    x = out.index.to_numpy(dtype=float)
    expected = 2.0 * np.pi * 5.0 * np.cos(2.0 * np.pi * 5.0 * x)
    # Central diff is second-order accurate; error should be smaller than backward diff
    assert np.max(np.abs(out.to_numpy() - expected)) < 0.05


def test_diff_invalid_position_raises(uniform_linear_series):
    with pytest.raises(ValueError, match="position"):
        uniform_linear_series.psg.diff(0.1, position="invalid")


def test_diff_forward_too_large_raises(uniform_linear_series):
    too_large = float(uniform_linear_series.index[-1] - uniform_linear_series.index[0]) + 0.1
    with pytest.raises(ValueError, match="too large"):
        uniform_linear_series.psg.diff(too_large, position="forward")


def test_diff_center_too_large_raises(uniform_linear_series):
    # delta=0.4 -> lag=4, 2*lag=8 >= len=10 is False, so use delta that triggers it
    # len=10, lag >= 5 triggers: delta = 5 * 0.1 = 0.5
    with pytest.raises(ValueError, match="too large"):
        uniform_linear_series.psg.diff(0.5, position="center")
