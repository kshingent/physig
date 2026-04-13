import numpy as np
import pandas as pd
import pytest

import physig  # noqa: F401


def test_integrate_of_constant_is_linear(uniform_linear_series):
    # Create a constant series (derivative of linear is constant 2.0)
    step = 0.1
    index = pd.Index(np.arange(0.0, 1.0, step), name="time [s]")
    const = pd.Series(np.ones(len(index)) * 2.0, index=index, name="const")
    result = const.psg.integrate()

    assert result.index.equals(const.index)
    # result[i] = 2.0 * t[i] (trapezoid starting from 0)
    expected = 2.0 * index.to_numpy()
    np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-10)


def test_integrate_starts_at_zero(uniform_linear_series):
    result = uniform_linear_series.psg.integrate()
    assert result.iloc[0] == pytest.approx(0.0)


def test_interp_like_matches_target_index(sine_series):
    # Coarser target index
    target_index = pd.Index(np.arange(0.0, 1.0, 0.01), name="time [s]")
    target = pd.Series(np.zeros(len(target_index)), index=target_index)
    result = sine_series.psg.interp_like(target)

    assert result.index.equals(target.index)
    # Values should approximate sin(2*pi*5*t)
    x = target_index.to_numpy()
    expected = np.sin(2.0 * np.pi * 5.0 * x)
    assert np.max(np.abs(result.to_numpy() - expected)) < 0.05


def test_interp_like_preserves_name(sine_series):
    target_index = pd.Index(np.arange(0.0, 0.5, 0.01), name="time [s]")
    target = pd.Series(np.zeros(len(target_index)), index=target_index)
    result = sine_series.psg.interp_like(target)
    assert result.name == sine_series.name


def test_integrate_non_uniform_raises(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        non_uniform_series.psg.integrate()
