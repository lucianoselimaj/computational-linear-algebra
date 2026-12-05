"""Project-independent logging setup."""
import logging


def setup_logging(level="INFO"):
    if isinstance(level, str):
        level_name = level.upper()
        if level_name not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"Invalid logging level: {level}")
        level = getattr(logging, level_name)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s", force=True)


def get_logger(name):
    return logging.getLogger(name)
