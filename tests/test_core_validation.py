import pandas as pd
import pytest

from physig.core.validation import detect_index_step


def test_detect_index_step_returns_expected_value(uniform_linear_series):
    step = detect_index_step(uniform_linear_series.index)
    assert step == pytest.approx(0.1)


def test_detect_index_step_rejects_non_uniform_index(non_uniform_series):
    with pytest.raises(ValueError, match="uniformly spaced"):
        detect_index_step(non_uniform_series.index)


def test_detect_index_step_rejects_non_numeric_index():
    index = pd.Index(["a", "b", "c"])
    with pytest.raises(TypeError, match="numeric index"):
        detect_index_step(index)


def test_detect_index_step_rejects_short_index():
    index = pd.Index([0.0])
    with pytest.raises(ValueError, match="At least two"):
        detect_index_step(index)
