"""Password hashing, validation, and user authentication."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from cv_builder.storage.db import Database

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_MAX_EMAIL_LEN = 254
_MIN_PASSWORD_LEN = 8
_MAX_PASSWORD_LEN = 1024
_MAX_NAME_LEN = 120


@dataclass
class AuthResult:
    """Result of a signup or login attempt."""

    ok: bool
    user: dict[str, Any] | None = None
    error: str = ""


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32
    )
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plain password against a stored scrypt salt:digest hash."""
    try:
        salt_hex, digest_hex = stored_hash.split(":", 1)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32
    )
    return hmac.compare_digest(actual, expected)


def _validate_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if len(cleaned) > _MAX_EMAIL_LEN or not _EMAIL_RE.match(cleaned):
        raise ValueError("Enter a valid email address.")
    return cleaned


def _validate_password(password: str) -> str:
    if not password or len(password) < _MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters long.")
    if len(password) > _MAX_PASSWORD_LEN:
        raise ValueError(f"Password must be {_MAX_PASSWORD_LEN} characters or fewer.")
    return password


def signup_user(db: Database, email: str, name: str, password: str) -> AuthResult:
    """Validate inputs, hash password, and create a new user account."""
    try:
        clean_email = _validate_email(email)
        clean_password = _validate_password(password)
    except ValueError as error:
        return AuthResult(ok=False, error=str(error))

    clean_name = (name or "").strip()
    if len(clean_name) < 2:
        return AuthResult(ok=False, error="Enter your full name (at least 2 characters).")
    if len(clean_name) > _MAX_NAME_LEN:
        return AuthResult(ok=False, error=f"Name must be {_MAX_NAME_LEN} characters or fewer.")

    try:
        user = db.create_user(clean_email, clean_name, hash_password(clean_password))
    except sqlite3.IntegrityError:
        return AuthResult(ok=False, error="An account with this email already exists.")
    return AuthResult(ok=True, user=user)


def login_user(db: Database, email: str, password: str) -> AuthResult:
    """Authenticate an existing user by email and password."""
    try:
        clean_email = _validate_email(email)
    except ValueError as error:
        return AuthResult(ok=False, error=str(error))

    if not password:
        return AuthResult(ok=False, error="Enter your password.")
    if len(password) > _MAX_PASSWORD_LEN:
        return AuthResult(
            ok=False,
            error=f"Password must be {_MAX_PASSWORD_LEN} characters or fewer.",
        )

    record = db.get_user_by_email(clean_email)
    if not record or not verify_password(password, record["password_hash"]):
        return AuthResult(ok=False, error="Invalid email or password.")

    return AuthResult(
        ok=True,
        user={"id": record["id"], "email": record["email"], "name": record["name"]},
    )
