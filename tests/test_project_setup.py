"""Tests for the Day 1 project setup."""

from src.config import (
    INPUT_DIR,
    LOGS_DIR,
    OUTPUT_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.environment_check import MINIMUM_PYTHON_VERSION, get_python_version
from src.logger import get_logger


def test_project_directories_exist() -> None:
    """The expected project directories are present."""
    assert PROJECT_ROOT.is_dir()
    assert INPUT_DIR.is_dir()
    assert OUTPUT_DIR.is_dir()
    assert LOGS_DIR.is_dir()
    assert REPORTS_DIR.is_dir()


def test_python_version_is_supported() -> None:
    """The active interpreter meets the project's minimum Python version."""
    major, minor, *_ = (int(part) for part in get_python_version().split("."))
    assert (major, minor) >= MINIMUM_PYTHON_VERSION


def test_get_logger_is_reused_by_name() -> None:
    """Repeated requests for a logger return the same configured instance."""
    logger = get_logger("setup-test")
    assert get_logger("setup-test") is logger
    assert logger.level > 0
