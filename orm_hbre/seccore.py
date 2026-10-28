"""
seccore.py — GLC v3 security core.

  KDF        scrypt (N=2^16, r=8, p=1; ~64 MiB, memory-hard) over the NFKC-normalised key.  ONE KDF call per
             operation (v2 ran PBKDF2 twice).  The output is the master secret `master0`.
  PRF        HMAC-SHA256(master0, "glc3|" || label) -> 32-byte subkey; every purpose (encryption, whitening,
             interleave, dither, carriers, metallic seed) has its own label, and every label carries the
             public per-image ATTEMPT ID, so streams are independent across images and across purposes.
  PRG        AES-256-CTR keystream under a PRF subkey.
  AEAD       AES-256-GCM, key = PRF("enc/<id>"), random 96-bit nonce, AAD binds (format, size, basis, tier, id).
             Overhead 28 B (v2: 44 B, the 16-byte PBKDF2 salt is gone).
  Attempt ID 16-bit public value chosen uniformly at random by the sender.  The receiver finds it by a vectorised
             carrier search (see glc._find_ids); it makes same-key images use independent carriers (unlinkability).
"""
from __future__ import annotations
import hashlib, hmac, os, unicodedata
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

SCRYPT_N, SCRYPT_R, SCRYPT_P = 1 << 16, 8, 1
KDF_SALT = b"CA-HBRE/GLC/v3/kdf"
ID_BITS = 16
ID_SPACE = 1 << ID_BITS
AEAD_OVERHEAD = 28


def kdf(password: str) -> bytes:
    pw = unicodedata.normalize("NFKC", password).encode("utf-8")
    return hashlib.scrypt(pw, salt=KDF_SALT, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, maxmem=256 * 1024 * 1024, dklen=32)


def prf(master: bytes, label: str) -> bytes:
    return hmac.digest(master, b"glc3|" + label.encode(), "sha256")


def stream(master: bytes, label: str, nbytes: int) -> bytes:
    return Cipher(algorithms.AES(prf(master, label)), modes.CTR(b"\x00" * 16)).encryptor().update(b"\x00" * nbytes)


def _to_uniform(raw: bytes) -> np.ndarray:
    return (np.frombuffer(raw, dtype=np.uint64) >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def uniform(master: bytes, label: str, n: int) -> np.ndarray:
    return _to_uniform(stream(master, label, 8 * n))


def perm(master: bytes, n: int, label: str) -> np.ndarray:
    return np.argsort(uniform(master, label, n), kind="stable")


def bulk_uniform(master: bytes, label: str, start: int, count: int, n_words: int) -> np.ndarray:
    """Row i (global id = start+i) of a conceptual (ID_SPACE x n_words) uniform matrix, from ONE AES-CTR stream
    (random access by counter offset).  n_words must be even (a CTR block = 2 words)."""
    assert n_words % 2 == 0
    iv = (start * n_words // 2).to_bytes(16, "big")
    raw = Cipher(algorithms.AES(prf(master, label + "/bulk")), modes.CTR(iv)).encryptor().update(b"\x00" * (8 * n_words * count))
    return _to_uniform(raw).reshape(count, n_words)


def seal(master: bytes, ident: int, aad: bytes, plaintext: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(prf(master, f"enc/{ident}")).encrypt(nonce, plaintext, aad)


def open_(master: bytes, ident: int, aad: bytes, blob: bytes) -> bytes:
    if len(blob) < AEAD_OVERHEAD:
        raise ValueError("blob too short")
    return AESGCM(prf(master, f"enc/{ident}")).decrypt(blob[:12], blob[12:], aad)
