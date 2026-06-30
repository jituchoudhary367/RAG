"""
Security utilities — API key validation and JWT token management.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Security
from fastapi.security import APIKeyHeader

from config.settings import get_settings
from core.exceptions import AuthenticationError

settings = get_settings()

_api_key_header = APIKeyHeader(name=settings.api_key_header, auto_error=False)

# In production, these should be stored in PostgreSQL with hashed keys.
# This module uses an in-memory set for simplicity — replace with DB lookup.
_VALID_API_KEYS: set[str] = set()


def register_api_key(raw_key: str) -> str:
    """Hash and register an API key. Returns the hashed key."""
    hashed = _hash_key(raw_key)
    _VALID_API_KEYS.add(hashed)
    return hashed


def generate_api_key() -> str:
    """Generate a cryptographically secure random API key."""
    return secrets.token_urlsafe(32)


def _hash_key(raw_key: str) -> str:
    """HMAC-SHA256 hash of the raw key using the app secret."""
    return hmac.new(
        settings.app_secret_key.encode(),
        raw_key.encode(),
        hashlib.sha256,
    ).hexdigest()


def validate_api_key(raw_key: str | None) -> str:
    """
    Validate an API key provided in the request header.
    Raises AuthenticationError if invalid.
    """
    if not raw_key:
        raise AuthenticationError()
    hashed = _hash_key(raw_key)
    if _VALID_API_KEYS and hashed not in _VALID_API_KEYS:
        raise AuthenticationError()
    return raw_key


def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    """Create a signed JWT access token."""
    expire = datetime.now(tz=timezone.utc) + (expires_delta or timedelta(hours=24))
    payload = {
        "sub": subject,
        "exp": expire,
        "iat": datetime.now(tz=timezone.utc),
    }
    return jwt.encode(payload, settings.app_secret_key, algorithm="HS256")


def decode_access_token(token: str) -> dict:
    """Decode and validate a JWT token. Raises AuthenticationError if invalid."""
    try:
        return jwt.decode(token, settings.app_secret_key, algorithms=["HS256"])
    except jwt.ExpiredSignatureError as e:
        raise AuthenticationError() from e
    except jwt.InvalidTokenError as e:
        raise AuthenticationError() from e


async def get_api_key(api_key: str | None = Security(_api_key_header)) -> str:
    """FastAPI dependency — validates the X-API-Key header."""
    return validate_api_key(api_key)
