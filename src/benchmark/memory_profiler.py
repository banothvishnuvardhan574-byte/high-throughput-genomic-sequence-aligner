"""Python allocation measurements for alignment functions."""

import tracemalloc
from collections.abc import Callable


def measure_memory(
    function: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> dict[str, float]:
    """Return current and peak traced memory in MiB for one function call."""
    if tracemalloc.is_tracing():
        raise RuntimeError("tracemalloc is already tracing")

    tracemalloc.start()
    try:
        function(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
        mebibyte = 1024 * 1024
        return {
            "current_memory_mb": current / mebibyte,
            "peak_memory_mb": peak / mebibyte,
        }
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
