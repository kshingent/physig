import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def uniform_linear_series() -> pd.Series:
    index = pd.Index(np.arange(0.0, 1.0, 0.1), name="time [s]")
    values = 2.0 * index.to_numpy() + 1.0
    return pd.Series(values, index=index, name="linear")


@pytest.fixture
def non_uniform_series() -> pd.Series:
    index = pd.Index([0.0, 0.1, 0.21, 0.3], name="time [s]")
    values = np.array([0.0, 1.0, 2.0, 3.0])
    return pd.Series(values, index=index, name="non_uniform")


@pytest.fixture
def sine_series() -> pd.Series:
    step = 0.001
    index = pd.Index(np.arange(0.0, 1.0, step), name="time [s]")
    values = np.sin(2.0 * np.pi * 5.0 * index.to_numpy())
    return pd.Series(values, index=index, name="sine")
