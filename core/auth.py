"""
API key authentication dependency.

Usage in endpoints:
    @app.post("/ask")
    def ask_question(..., _: None = Depends(verify_api_key)):
        ...

The key is read from the APP_API_KEY environment variable.
Clients must send it as:  X-API-Key: <key>
"""

import logging
from fastapi import Header, HTTPException, status
from core.config import config

logger = logging.getLogger(__name__)


def verify_api_key(x_api_key: str = Header(..., description="API key for authentication")) -> None:
    """FastAPI dependency — raises 401 if the key is missing or wrong."""
    expected = config.APP_API_KEY

    # If no key is configured, auth is disabled (dev mode only)
    if not expected:
        logger.warning("auth_disabled", extra={"extra_data": {"reason": "APP_API_KEY not set"}})
        return

    if x_api_key != expected:
        logger.warning("auth_failed", extra={"extra_data": {"reason": "invalid_api_key"}})
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "invalid_api_key"},
        )
