"""Authentication utilities: PBKDF2 password hashing and revocable HMAC-SHA256 bearer tokens."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from ragflow.config import Settings

_PBKDF2_ITERATIONS = 200_000


class InvalidTokenError(ValueError):
    """Raised when a bearer token is malformed, forged, or expired."""


@dataclass(frozen=True)
class TokenPayload:
    sub: str
    email: str
    role: str
    ver: int
    exp: int


def hash_password(password: str) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 and a random 16-byte salt."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification against a stored PBKDF2 password hash."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        return False

    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(computed, expected)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


def resolve_auth_secret(cfg: Settings) -> str:
    """Resolve signing secret, enforcing strong keys in production and persisting a dev secret."""
    secret = cfg.AUTH_SECRET_KEY.strip()
    is_prod = cfg.ENVIRONMENT.lower() == "production"
    if secret:
        if is_prod and len(secret) < 32:
            raise RuntimeError(
                "AUTH_SECRET_KEY must be at least 32 characters when ENVIRONMENT=production."
            )
        return secret
    if is_prod:
        raise RuntimeError(
            "AUTH_SECRET_KEY must be set to a strong non-empty secret (at least 32 characters) "
            "when ENVIRONMENT=production."
        )
    secret_path: Path = cfg.app_db_path.parent / ".dev_auth_secret"
    try:
        if secret_path.exists():
            stored = secret_path.read_text(encoding="utf-8").strip()
            if len(stored) >= 24:
                return stored
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_urlsafe(32)
        secret_path.write_text(generated, encoding="utf-8")
        try:
            os.chmod(secret_path, 0o600)
        except OSError:
            pass
        logger.warning(
            f"AUTH_SECRET_KEY is not set; persisted development signing secret to '{secret_path}'."
        )
        return generated
    except OSError:
        logger.warning(
            "AUTH_SECRET_KEY is not set; generated an ephemeral in-memory secret for development."
        )
        return secrets.token_urlsafe(32)


class TokenManager:
    """Issues and verifies compact HMAC-SHA256 bearer tokens with server-side version checks."""

    def __init__(self, secret_key: str, default_ttl_minutes: int = 480) -> None:
        if not secret_key:
            raise ValueError("secret_key must not be empty.")
        self._secret = secret_key.encode("utf-8")
        self.default_ttl_minutes = default_ttl_minutes

    def create_access_token(
        self,
        *,
        user_id: str,
        email: str,
        role: str,
        token_version: int,
        ttl_minutes: int | None = None,
    ) -> str:
        ttl = ttl_minutes if ttl_minutes is not None else self.default_ttl_minutes
        exp = int(time.time()) + (ttl * 60)
        payload = {
            "sub": user_id,
            "email": email,
            "role": role,
            "ver": token_version,
            "exp": exp,
        }
        payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        encoded_payload = _b64url_encode(payload_bytes)
        sig = hmac.new(self._secret, encoded_payload.encode("ascii"), hashlib.sha256).digest()
        return f"{encoded_payload}.{_b64url_encode(sig)}"

    def verify_access_token(self, token: str) -> TokenPayload:
        try:
            encoded_payload, encoded_sig = token.strip().split(".", 1)
        except ValueError as exc:
            raise InvalidTokenError("Malformed bearer token.") from exc

        expected_sig = hmac.new(self._secret, encoded_payload.encode("ascii"), hashlib.sha256).digest()
        try:
            actual_sig = _b64url_decode(encoded_sig)
        except Exception as exc:
            raise InvalidTokenError("Invalid token signature encoding.") from exc

        if not hmac.compare_digest(actual_sig, expected_sig):
            raise InvalidTokenError("Invalid token signature.")

        try:
            data = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
            payload = TokenPayload(
                sub=str(data["sub"]),
                email=str(data["email"]),
                role=str(data["role"]),
                ver=int(data["ver"]),
                exp=int(data["exp"]),
            )
        except Exception as exc:
            raise InvalidTokenError("Invalid token claims.") from exc

        if payload.exp <= int(time.time()):
            raise InvalidTokenError("Token has expired.")

        return payload
