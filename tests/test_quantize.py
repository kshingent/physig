"""Tests for psg.quantize()."""
import numpy as np
import pytest

import physig  # noqa: F401


def test_quantize_rounds_to_step(uniform_linear_series):
    result = uniform_linear_series.psg.quantize(0.5)
    values = result.to_numpy()
    remainders = np.mod(np.abs(values), 0.5)
    np.testing.assert_allclose(
        np.minimum(remainders, 0.5 - remainders), 0.0, atol=1e-10
    )


def test_quantize_preserves_index(uniform_linear_series):
    result = uniform_linear_series.psg.quantize(0.5)
    assert result.index.equals(uniform_linear_series.index)


def test_quantize_preserves_name(uniform_linear_series):
    result = uniform_linear_series.psg.quantize(0.5)
    assert result.name == uniform_linear_series.name


def test_quantize_step_one_rounds_to_integers(sine_series):
    result = sine_series.psg.quantize(1.0)
    values = result.to_numpy()
    np.testing.assert_allclose(values, np.round(values), atol=1e-10)


def test_quantize_exact_multiples_unchanged(uniform_linear_series):
    # Values of uniform_linear_series are already multiples of 0.1 (step 0.2, etc.)
    result = uniform_linear_series.psg.quantize(0.1)
    np.testing.assert_allclose(
        result.to_numpy(), uniform_linear_series.to_numpy(), atol=1e-10
    )


def test_quantize_zero_step_raises(uniform_linear_series):
    with pytest.raises(ValueError, match="positive"):
        uniform_linear_series.psg.quantize(0.0)


def test_quantize_negative_step_raises(uniform_linear_series):
    with pytest.raises(ValueError, match="positive"):
        uniform_linear_series.psg.quantize(-0.5)


def test_quantize_inf_step_raises(uniform_linear_series):
    with pytest.raises(ValueError, match="finite"):
        uniform_linear_series.psg.quantize(float("inf"))
