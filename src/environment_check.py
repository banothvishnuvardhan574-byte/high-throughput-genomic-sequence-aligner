"""Runtime environment validation."""

import sys


MINIMUM_PYTHON_VERSION = (3, 11)


def get_python_version() -> str:
    """Return the running Python version in major.minor.patch format."""
    return ".".join(str(part) for part in sys.version_info[:3])


def check_python_version() -> None:
    """Raise an actionable error when Python is older than the supported version."""
    if sys.version_info < MINIMUM_PYTHON_VERSION:
        required = ".".join(str(part) for part in MINIMUM_PYTHON_VERSION)
        raise RuntimeError(
            f"Python {required} or newer is required; found {get_python_version()}."
        )
