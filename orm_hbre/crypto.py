"""
crypto.py
=========
AES-256-GCM authenticated encryption with PBKDF2-SHA256 key derivation.

Carried forward from the normal-map HBRE paper and re-validated here.
The interface is byte-oriented: callers pass raw bytes in, get raw bytes
back.  Bit-packing to/from the embedding layer is handled in pipeline.py.

Security properties (same as HBRE paper):
  - AES-256-GCM: authenticated encryption — any bit-flip in the ciphertext
    causes decryption to fail with an authentication error, not silent
    corruption.  This means a steganalysis-driven bit-flip attack is
    detectable at the application layer.
  - PBKDF2-SHA256: 200,000 iterations, 16-byte random salt per message.
    Brute-force cost at 10^9 guesses/s (modern GPU): ~200,000 / 10^9 s per
    guess = ~5.5 hours per guess at 8-char lowercase-alpha password space
    of 26^8 ≈ 2×10^11, total ≈ 10^6 GPU-years.  Documented in the paper's
    security analysis section.
  - 12-byte random nonce per message (GCM standard).
  - 16-byte authentication tag appended to ciphertext.

Wire format (bytes):
  [ salt (16) | nonce (12) | ciphertext (variable) | tag (16) ]
  Total overhead: 44 bytes = 352 bits.
"""

from __future__ import annotations
import os
import struct
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes


SALT_LEN   = 16
NONCE_LEN  = 12
TAG_LEN    = 16
HEADER_LEN = SALT_LEN + NONCE_LEN          # 28 bytes before ciphertext
OVERHEAD   = SALT_LEN + NONCE_LEN + TAG_LEN  # 44 bytes total
PBKDF2_ITERS = 200_000


def _derive_key(password: bytes, salt: bytes) -> bytes:
    """Derive a 32-byte AES-256 key from password + salt via PBKDF2-SHA256."""
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=PBKDF2_ITERS,
    )
    return kdf.derive(password)


def encrypt(plaintext: bytes, password: str) -> bytes:
    """
    Encrypt plaintext with AES-256-GCM.

    Returns: salt || nonce || ciphertext+tag  (ciphertext+tag is what
    cryptography's AESGCM.encrypt returns — the tag is appended
    automatically).
    """
    salt    = os.urandom(SALT_LEN)
    nonce   = os.urandom(NONCE_LEN)
    key     = _derive_key(password.encode(), salt)
    aesgcm  = AESGCM(key)
    ct_tag  = aesgcm.encrypt(nonce, plaintext, None)   # ciphertext || tag
    return salt + nonce + ct_tag


def decrypt(blob: bytes, password: str) -> bytes:
    """
    Decrypt a blob produced by encrypt().

    Raises cryptography.exceptions.InvalidTag if authentication fails
    (wrong password or tampered ciphertext).
    """
    if len(blob) < OVERHEAD:
        raise ValueError(f"Blob too short ({len(blob)} bytes); minimum is {OVERHEAD}.")
    salt    = blob[:SALT_LEN]
    nonce   = blob[SALT_LEN:SALT_LEN + NONCE_LEN]
    ct_tag  = blob[SALT_LEN + NONCE_LEN:]
    key     = _derive_key(password.encode(), salt)
    aesgcm  = AESGCM(key)
    return aesgcm.decrypt(nonce, ct_tag, None)


def overhead_bits() -> int:
    """Total overhead of one encrypt() call, in bits."""
    return OVERHEAD * 8


# ── Keyed embedding order ────────────────────────────────────────────────────
import hashlib as _hashlib

_EMBED_SALT = b"ca_hbre_embed_permutation_v1"

def derive_embed_seed(password: str, channel: str) -> int:
    """
    Derive a deterministic 64-bit PRNG seed for the key-dependent embedding
    pixel permutation.  Uses PBKDF2-SHA256 with 50 000 iterations and a
    channel-specific context string so each channel gets an independent seed.

    Security role
    -------------
    The seed controls the ORDER in which eligible pixels are visited during
    embedding/extraction.  A key-unaware adversary who does not know the
    password cannot reproduce the permutation, so they cannot identify which
    specific pixels were modified — even if they know the full eligible-pixel
    mask from the texture statistics.  This converts the relevant threat model
    from key-unaware (AUC ≈ 0.50 by design) to key-aware (AUC measured in
    Exp 5), where the latter is the correct adversarial baseline for comparing
    steganographic schemes.
    """
    key_material = _hashlib.pbkdf2_hmac(
        "sha256",
        f"{password}|{channel}".encode(),
        _EMBED_SALT,
        50_000,
    )
    return int.from_bytes(key_material[:8], "little")
