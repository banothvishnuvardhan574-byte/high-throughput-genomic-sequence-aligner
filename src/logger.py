"""Logging setup for the sequence aligner."""

import logging

from src.config import LOGS_DIR, LOG_FILE


def get_logger(name: str = "aligner") -> logging.Logger:
    """Return a project logger that writes to both the console and log file."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.setLevel(logging.INFO)
    return logger
