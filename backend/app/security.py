"""Security helpers: Argon2id passwords, TOTP 2FA, session tokens, field encryption."""

from __future__ import annotations

import hashlib
import json
import secrets
from typing import Any

import pyotp
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from shared.crypto import decrypt_field, encrypt_field

_password_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,
    parallelism=4,
    hash_len=32,
    salt_len=16,
)


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def generate_totp_secret() -> str:
    return pyotp.random_base32()


def build_otpauth_uri(secret: str, login: str, issuer: str = "ReportersWatch") -> str:
    return pyotp.TOTP(secret).provisioning_uri(name=login, issuer_name=issuer)


def verify_totp_code(secret: str, code: str | None) -> bool:
    if not code or len(code) != 6 or not code.isdigit():
        return False
    try:
        return bool(pyotp.TOTP(secret).verify(code, valid_window=1))
    except Exception:
        return False


def encrypt_totp_secret(secret: str, master_key: bytes) -> bytes:
    return encrypt_field(secret.encode("utf-8"), master_key)


def decrypt_totp_secret(blob: bytes, master_key: bytes) -> str:
    return decrypt_field(blob, master_key).decode("utf-8")


def encrypt_json_field(data: Any, master_key: bytes) -> bytes:
    payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
    return encrypt_field(payload, master_key)


def decrypt_json_field(blob: bytes, master_key: bytes) -> Any:
    return json.loads(decrypt_field(blob, master_key).decode("utf-8"))


def encrypt_text_field(text: str, master_key: bytes) -> bytes:
    return encrypt_field(text.encode("utf-8"), master_key)


def decrypt_text_field(blob: bytes, master_key: bytes) -> str:
    return decrypt_field(blob, master_key).decode("utf-8")


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
