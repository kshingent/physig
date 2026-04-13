from __future__ import annotations

from functools import wraps
from typing import Any, Callable


def ensure_uniform_index(method: Callable[..., Any]) -> Callable[..., Any]:
    """Ensure the accessor target has a validated uniform index before running."""

    @wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        self._get_step()
        return method(self, *args, **kwargs)

    return wrapper
