from __future__ import annotations

import pandas as pd

from physig.accessors.mixins import FilterMixin, OverrideMixin, SpectrumMixin, TransformMixin
from physig.core.validation import detect_index_step


@pd.api.extensions.register_series_accessor("psg")
class SignalAccessor(OverrideMixin, FilterMixin, TransformMixin, SpectrumMixin):
    """Series accessor entrypoint for physically-aware operations."""

    def __init__(self, pandas_obj: pd.Series):
        self._obj = pandas_obj
        self._step: float | None = None

    def _get_step(self) -> float:
        if self._step is None:
            self._step = detect_index_step(self._obj.index)
        return self._step
