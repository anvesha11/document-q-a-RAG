# core/logger.py

import logging
import json
import sys
from datetime import datetime


class JsonFormatter(logging.Formatter):
    """
    Formats logs as JSON so they are machine-readable.
    """

    def format(self, record):
        log_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "module": record.module,
            "function": record.funcName,
            "message": record.getMessage(),
        }

        # If request_id is passed
        if hasattr(record, "request_id"):
            log_record["request_id"] = record.request_id

        # If extra structured data is passed
        if hasattr(record, "extra_data"):
            log_record.update(record.extra_data)

        return json.dumps(log_record)


def setup_logger(log_level=logging.INFO):
    """
    Call this once at application startup.
    """
    logger = logging.getLogger()
    logger.setLevel(log_level)

    # Prevent duplicate handlers if reloaded
    if logger.handlers:
        logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    logger.addHandler(handler)