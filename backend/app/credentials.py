"""Read and validate DashScope API key from environment variables without logging secrets."""

from __future__ import annotations

import os
from pathlib import Path


class CredentialError(RuntimeError):
    """Raised when the DashScope API key is missing or invalid."""


def validate_api_key(key: str) -> str:
    """Validate printable ASCII API key string without echoing its contents."""
    if not isinstance(key, str) or not key or not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise CredentialError("DashScope API key format is invalid")
    return key


def read_api_key() -> str:
    """Read DashScope API key from DASHSCOPE_API_KEY_FILE or DASHSCOPE_API_KEY."""
    key_file = os.environ.get("DASHSCOPE_API_KEY_FILE")
    if key_file:
        p = Path(key_file)
        if not p.is_file():
            raise CredentialError("DASHSCOPE_API_KEY_FILE does not exist")
        try:
            raw = p.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise CredentialError(f"Unable to read DASHSCOPE_API_KEY_FILE ({type(exc).__name__})") from None
        return validate_api_key(raw)

    env_key = os.environ.get("DASHSCOPE_API_KEY")
    if env_key is not None and env_key.strip():
        return validate_api_key(env_key.strip())

    raise CredentialError("Set DASHSCOPE_API_KEY environment variable (or DASHSCOPE_API_KEY_FILE)")
