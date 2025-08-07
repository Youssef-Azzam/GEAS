"""Logging setup for Digital Twin Phase 1."""

import logging
import json
from datetime import datetime
from src.config import get_config


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


def setup_logging(config=None) -> logging.Logger:
    """Set up structured logging with both console and file handlers."""
    if config is None:
        config = get_config()

    # Create logs directory
    config.ensure_log_directory()

    # Main logger for the application
    logger = logging.getLogger("digitaltwin")
    logger.setLevel(getattr(logging, config.log_level))

    # Clear any existing handlers
    logger.handlers.clear()

    # Console handler with JSON formatting
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.log_level))
    console_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler for acquisition logs
    acq_file_path = config.logs_path / "phase1_acquisition.log"
    acq_handler = logging.FileHandler(acq_file_path)
    acq_handler.setLevel(logging.DEBUG)
    acq_handler.setFormatter(JSONFormatter())
    logger.addHandler(acq_handler)

    # File handler for validation logs
    val_file_path = config.logs_path / "phase1_validation.log"
    val_handler = logging.FileHandler(val_file_path)
    val_handler.setLevel(logging.DEBUG)
    val_handler.setFormatter(JSONFormatter())
    logger.addHandler(val_handler)

    logger.info(f"Logging initialized - logs at {config.logs_path}")

    return logger


def get_logger(name: str = "digitaltwin") -> logging.Logger:
    """Get named logger instance."""
    return logging.getLogger(name)
