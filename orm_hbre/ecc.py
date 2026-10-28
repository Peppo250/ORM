"""
ecc.py  (v2 — fixed block alignment)
======================================
Reed-Solomon ECC wrapper for CA-HBRE.

v2 fixes: every RS block is padded to exactly chunk_size bytes before
encoding, guaranteeing every encoded block is exactly 255 bytes.
Decoder therefore receives clean 255-byte blocks.  A 4-byte blob-length
prefix is added before RS encoding so the decoder can trim padding from
the final block after decoding.

Wire format (bytes to be RS-encoded):
  [ blob_len (4 LE uint32) | encrypted_blob | zero_padding ]
  Total is padded to a multiple of chunk_size = (255 - nsym) bytes.
  After RS encoding: N_blocks × 255 bytes → N_blocks × 255 × 8 bits.
"""

from __future__ import annotations
import struct
import numpy as np
import reedsolo


def _to_bits(data: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8))


def _from_bits(bits: np.ndarray) -> bytes:
    if len(bits) % 8:
        raise ValueError(f"Bit array length {len(bits)} is not a multiple of 8.")
    return np.packbits(bits).tobytes()


def encode_bytes(payload: bytes, nsym: int = 32) -> np.ndarray:
    """
    RS-encode payload and return a flat bit array.

    Prepends a 4-byte LE length header.  Pads the combined (header +
    payload) to a multiple of chunk_size so every RS block is exactly
    255 bytes.  Returns a bit array whose length is always a multiple
    of 255*8.
    """
    chunk_size = 255 - nsym
    header     = struct.pack("<I", len(payload))
    full       = header + payload

    # Pad to multiple of chunk_size
    remainder = len(full) % chunk_size
    if remainder:
        full = full + b"\x00" * (chunk_size - remainder)

    rsc = reedsolo.RSCodec(nsym)
    encoded_blocks = []
    for i in range(0, len(full), chunk_size):
        chunk = full[i:i+chunk_size]
        enc   = bytes(rsc.encode(chunk))   # always chunk_size + nsym = 255 bytes
        encoded_blocks.append(enc)

    return _to_bits(b"".join(encoded_blocks))


def decode_bits(bits: np.ndarray, nsym: int = 32) -> bytes:
    """
    RS-decode a flat bit array and return the original payload bytes.

    Strips the 4-byte length header and any zero padding added during encoding.
    Raises reedsolo.ReedSolomonError if uncorrectable errors are detected.
    """
    encoded_all = _from_bits(bits)
    rsc         = reedsolo.RSCodec(nsym)

    decoded_chunks = []
    for i in range(0, len(encoded_all), 255):
        block = encoded_all[i:i+255]
        if len(block) == 0:
            break
        dec, _, _ = rsc.decode(block)
        decoded_chunks.append(bytes(dec))

    full    = b"".join(decoded_chunks)
    if len(full) < 4:
        raise ValueError("Decoded output too short to contain length header.")
    payload_len = struct.unpack("<I", full[:4])[0]
    return full[4:4+payload_len]


def encode_bytes_fixed(payload: bytes, target_bits: int, nsym: int = 32) -> np.ndarray:
    """
    RS-encode payload to produce EXACTLY target_bits bits.

    target_bits must be a multiple of 255*8.  The payload (plus a 4-byte
    length header) is zero-padded to fill exactly target_bits / (255*8)
    RS blocks.  The decoder strips the padding via the stored length header.

    Use this instead of encode_bytes() when the embedded bit count must be
    constant regardless of payload size — which is required for full-capacity
    embedding where the decoder knows only total_cap, not n_pay.
    """
    if target_bits % (255 * 8) != 0:
        raise ValueError(f"target_bits ({target_bits}) must be a multiple of {255*8}.")
    n_blocks   = target_bits // (255 * 8)
    chunk_size = 255 - nsym
    n_data     = n_blocks * chunk_size                     # total data bytes needed
    header     = struct.pack("<I", len(payload))
    full       = header + payload
    if len(full) > n_data:
        raise ValueError(f"Payload too large: {len(full)} bytes > {n_data} available.")
    # Zero-pad to exactly n_data bytes
    full = full.ljust(n_data, b"\x00")

    rsc = reedsolo.RSCodec(nsym)
    encoded_blocks = []
    for i in range(0, len(full), chunk_size):
        enc = bytes(rsc.encode(full[i:i+chunk_size]))
        encoded_blocks.append(enc)
    assert len(encoded_blocks) == n_blocks
    return _to_bits(b"".join(encoded_blocks))


def encoded_bit_length(payload_len_bytes: int, nsym: int = 32) -> int:
    """Bits produced by encode_bytes for a given payload length."""
    chunk_size = 255 - nsym
    full_len   = 4 + payload_len_bytes          # header + payload
    remainder  = full_len % chunk_size
    padded_len = full_len + (chunk_size - remainder if remainder else 0)
    n_chunks   = padded_len // chunk_size
    return n_chunks * 255 * 8


def max_payload_bytes(capacity_bits: int, nsym: int = 32,
                      _aes_overhead: int = 44, _len_header: int = 4) -> int:
    """
    Maximum PLAINTEXT bytes that fit safely in capacity_bits.

    Accounts for all overhead layers:
      RS 4-byte block header + AES-256-GCM 44-byte overhead + 4-byte
      pipeline length prefix.

    Safety margin: uses (floor(capacity_bits / RS_BLOCK) - 1) complete
    RS blocks as the guaranteed safe limit.  This sacrifices one RS block
    (~220 bytes of data) to ensure the payload always fits even when the
    sequential embedding capacity is slightly below the cover-based estimate
    (see pipeline.py for explanation of why sequential != cover capacity).
    """
    RS_BLOCK = 255 * 8   # 2040 bits
    safe_blocks = max(0, (capacity_bits // RS_BLOCK) - 1)
    safe_bits   = safe_blocks * RS_BLOCK
    if safe_bits == 0:
        return 0

    total_fixed = _aes_overhead + _len_header   # 48 bytes of fixed overhead
    lo, hi = 0, safe_bits // 8
    while lo < hi:
        mid      = (lo + hi + 1) // 2
        blob_len = total_fixed + mid
        if encoded_bit_length(blob_len, nsym) <= safe_bits:
            lo = mid
        else:
            hi = mid - 1
    return max(0, lo)
