"""Cryptographic primitives: AES-256-GCM chunked file encryption, Argon2id KDF, field encryption, crypto-shredding."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import BinaryIO, Iterator

from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CHUNK_SIZE = 1024 * 1024  # 1 MiB plaintext chunks
MAGIC_HEADER = b"RWENC001"  # 8 bytes header identifying chunked AES-256-GCM format
ARGON2_TIME_COST = 3
ARGON2_MEMORY_COST = 65536  # 64 MiB
ARGON2_PARALLELISM = 4
ARGON2_HASH_LEN = 32


def generate_dek() -> bytes:
    """Generate a random 256-bit Data Encryption Key."""
    return os.urandom(32)


def generate_nonce() -> bytes:
    """Generate a random 96-bit base nonce."""
    return os.urandom(12)


def generate_salt() -> bytes:
    """Generate a random 128-bit KDF salt."""
    return os.urandom(16)


def derive_kek_argon2id(password: str, salt: bytes) -> bytes:
    """Derive a 256-bit Key Encryption Key from a password using Argon2id."""
    if len(salt) != 16:
        raise ValueError("KDF salt must be exactly 16 bytes")
    return hash_secret_raw(
        secret=password.encode("utf-8"),
        salt=salt,
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_COST,
        parallelism=ARGON2_PARALLELISM,
        hash_len=ARGON2_HASH_LEN,
        type=Type.ID,
    )


def wrap_dek(dek: bytes, kek: bytes) -> bytes:
    """Encrypt a 32-byte DEK using AES-256-GCM with the KEK. Returns nonce(12) + ciphertext_with_tag."""
    nonce = os.urandom(12)
    ct = AESGCM(kek).encrypt(nonce, dek, b"reporterswatch-dek-wrap")
    return nonce + ct


def unwrap_dek(wrapped: bytes, kek: bytes) -> bytes:
    """Decrypt a wrapped DEK. Raises cryptography.exceptions.InvalidTag if KEK is wrong."""
    if len(wrapped) < 28:
        raise ValueError("Invalid wrapped DEK length")
    nonce, ct = wrapped[:12], wrapped[12:]
    return AESGCM(kek).decrypt(nonce, ct, b"reporterswatch-dek-wrap")


def encrypt_field(plaintext: bytes, master_key: bytes, aad: bytes = b"rw-field") -> bytes:
    """Encrypt a database field with AES-256-GCM. Returns nonce(12) + ciphertext_with_tag."""
    nonce = os.urandom(12)
    ct = AESGCM(master_key).encrypt(nonce, plaintext, aad)
    return nonce + ct


def decrypt_field(blob: bytes, master_key: bytes, aad: bytes = b"rw-field") -> bytes:
    """Decrypt a database field encrypted with encrypt_field."""
    if len(blob) < 28:
        raise ValueError("Invalid encrypted field blob")
    nonce, ct = blob[:12], blob[12:]
    return AESGCM(master_key).decrypt(nonce, ct, aad)


def _chunk_nonce(base_nonce: bytes, chunk_index: int) -> bytes:
    """Derive a unique 96-bit nonce per chunk by XORing base_nonce with 64-bit chunk_index."""
    idx_bytes = b"\x00\x00\x00\x00" + struct.pack(">Q", chunk_index)
    return bytes(a ^ b for a, b in zip(base_nonce, idx_bytes))


def _chunk_aad(task_id: str, chunk_index: int) -> bytes:
    return f"{task_id}:{chunk_index}".encode("utf-8")


def encrypt_stream_to_file(
    source: BinaryIO,
    dest_path: Path,
    dek: bytes,
    base_nonce: bytes,
    task_id: str,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[str, int]:
    """
    Stream-encrypt `source` into `dest_path` using AES-256-GCM without ever writing plaintext to disk.
    File layout: MAGIC_HEADER (8B) || [uint32_be ct_len || ciphertext_with_tag]...
    Returns (plaintext_sha256_hex, plaintext_byte_count).
    """
    if len(base_nonce) != 12 or len(dek) != 32:
        raise ValueError("Invalid DEK or nonce length")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    aes = AESGCM(dek)
    hasher = hashlib.sha256()
    total_bytes = 0
    chunk_index = 0

    with open(dest_path, "wb") as out:
        out.write(MAGIC_HEADER)
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
            nonce = _chunk_nonce(base_nonce, chunk_index)
            aad = _chunk_aad(task_id, chunk_index)
            ct = aes.encrypt(nonce, chunk, aad)
            out.write(struct.pack(">I", len(ct)))
            out.write(ct)
            chunk_index += 1
        out.flush()
        os.fsync(out.fileno())

    return hasher.hexdigest(), total_bytes


def iter_decrypted_chunks(
    enc_path: Path,
    dek: bytes,
    base_nonce: bytes,
    task_id: str,
) -> Iterator[bytes]:
    """Yield decrypted plaintext chunks from an encrypted file."""
    aes = AESGCM(dek)
    with open(enc_path, "rb") as f:
        header = f.read(len(MAGIC_HEADER))
        if header != MAGIC_HEADER:
            raise ValueError("Invalid encrypted file header")
        chunk_index = 0
        while True:
            len_buf = f.read(4)
            if not len_buf:
                break
            if len(len_buf) != 4:
                raise ValueError("Corrupted encrypted chunk length")
            (ct_len,) = struct.unpack(">I", len_buf)
            ct = f.read(ct_len)
            if len(ct) != ct_len:
                raise ValueError("Truncated encrypted chunk")
            nonce = _chunk_nonce(base_nonce, chunk_index)
            aad = _chunk_aad(task_id, chunk_index)
            yield aes.decrypt(nonce, ct, aad)
            chunk_index += 1


def decrypt_file_to_path(
    enc_path: Path,
    dest_path: Path,
    dek: bytes,
    base_nonce: bytes,
    task_id: str,
) -> None:
    """Decrypt an encrypted original into an ephemeral work path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_path, "wb") as out:
        for chunk in iter_decrypted_chunks(enc_path, dek, base_nonce, task_id):
            out.write(chunk)
        out.flush()


def secure_delete_file(path: Path) -> bool:
    """Overwrite file contents with random bytes and zeros, fsync, and unlink (crypto-shredding)."""
    if not path.exists():
        return False
    try:
        size = path.stat().st_size
        if size > 0:
            with open(path, "r+b") as f:
                remaining = size
                while remaining > 0:
                    block = min(remaining, CHUNK_SIZE)
                    f.write(os.urandom(block))
                    remaining -= block
                f.flush()
                os.fsync(f.fileno())
                f.seek(0)
                remaining = size
                while remaining > 0:
                    block = min(remaining, CHUNK_SIZE)
                    f.write(b"\x00" * block)
                    remaining -= block
                f.flush()
                os.fsync(f.fileno())
    finally:
        path.unlink(missing_ok=True)
    return True
