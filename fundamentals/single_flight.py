"""One fetch per key: concurrent callers wait for the first one, then read what it cached."""
from __future__ import annotations

import functools
import inspect
import threading
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])
IGNORED = ("retries", "backoff", "use_cache")   # they change how data is fetched, not which data


def single_flight(func: F) -> F:
    """Hold a lock per distinct argument set while `func` runs. `func` must check its cache itself.

    A failed fetch caches nothing, so the waiting callers then try one at a time.
    """
    signature = inspect.signature(func)
    locks: dict[tuple, threading.Lock] = {}
    guard = threading.Lock()                    # protects `locks` only, never held during a fetch

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if not bound.arguments.get("use_cache", True):
            return func(*args, **kwargs)
        key = tuple((name, value.strip().upper() if name == "ticker" else value)
                    for name, value in bound.arguments.items() if name not in IGNORED)
        with guard:
            lock = locks.setdefault(key, threading.Lock())
        with lock:
            return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
