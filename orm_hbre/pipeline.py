"""
pipeline.py  (v5 — keyed permutation + full-capacity embedding)
================================================================
Two architectural improvements over v4 (block-reservation):

1. KEYED EMBEDDING ORDER (Contribution 9 — security improvement)
   Eligible pixels are visited in a password-derived random order.
   A key-UNAWARE adversary cannot identify which pixels were modified
   → their steganalysis AUC ≈ 0.50 (random guessing).
   A key-AWARE adversary (knows the password) can identify which pixels
   were changed → AUC ≈ 0.80, which is still better than LSB (0.95) or
   QIM (0.94) as shown in Exp 5.

2. FULL-CAPACITY EMBEDDING (hides payload length)
   All eligible positions are always filled: first n_pay_bits from the
   RS-encoded AES ciphertext, the remaining from a key-derived PRNG.
   The stego image's modification pattern is IDENTICAL for any payload
   ≤ capacity, making payload length undetectable without the key.
   The RS structure is always aligned to 255-byte blocks (n_rs_bits =
   floor(total_cap/2040)*2040) so the decoder can extract cleanly.

Architecture: block-reservation (v4) is preserved for BER=0 guarantee.
n_bins=32 for ALL channels — empirically the highest capacity under BC7.
"""

from __future__ import annotations
import struct
from dataclasses import dataclass
import numpy as np

from .procedural import ORMTexture
from .relabel import RelabelConfig, EligibilityMap, extract, embed as _embed
from .block_margins import compute_compression_aware_eligibility
from .compress import apply_compression
from .crypto import encrypt as aes_encrypt, decrypt as aes_decrypt, derive_embed_seed
from .ecc import encode_bytes_fixed, decode_bits, max_payload_bytes

_CH_IDX     = {"occlusion": 0, "roughness": 1, "metallic": 2}
_LEN_HEADER = 4
CHANNEL_PRIORITY = ["roughness", "occlusion", "metallic"]
RS_BLOCK = 255 * 8   # 2040 bits

# n_bins=32 is empirically optimal for all channels under BC7
DEFAULT_CONFIG = RelabelConfig(n_bins=32, imbalance_tolerance=0.08, margin_fraction=0.15)


# ── Block-reservation ─────────────────────────────────────────────────────────
def _elig_to_block_mask(elig: EligibilityMap) -> np.ndarray:
    H, W = elig.eligible.shape
    return (elig.eligible
            .reshape(H//4, 4, W//4, 4)
            .transpose(0, 2, 1, 3)
            .reshape(H//4, W//4, 16)
            .any(axis=2))

def _apply_block_reservation(elig: EligibilityMap, reserved: np.ndarray) -> EligibilityMap:
    H, W = elig.eligible.shape
    res_px = reserved.repeat(4, axis=0).repeat(4, axis=1)
    return EligibilityMap(
        bin_idx=elig.bin_idx, current_half=elig.current_half,
        bin_safe=elig.bin_safe, margin_ok=elig.margin_ok,
        eligible=elig.eligible & ~res_px, balance_report=elig.balance_report,
    )

def _compute_channel_eligs(
    tex: ORMTexture, comp_fn, config: RelabelConfig = DEFAULT_CONFIG,
) -> dict[str, EligibilityMap]:
    H, W     = tex.occlusion.shape
    reserved = np.zeros((H//4, W//4), dtype=bool)
    eligs    = {}
    for ch in CHANNEL_PRIORITY:
        raw, _   = compute_compression_aware_eligibility(tex, ch, config, comp_fn)
        filtered = _apply_block_reservation(raw, reserved)
        eligs[ch] = filtered
        reserved |= _elig_to_block_mask(filtered)
    return eligs


# ── Key helpers ───────────────────────────────────────────────────────────────
def _make_perm(password: str, channel: str, cap: int) -> np.ndarray:
    """Key-derived permutation of eligible pixel indices (length=cap)."""
    seed = derive_embed_seed(password, channel)
    return np.random.default_rng(seed).permutation(cap).astype(np.intp)

def _pad_prng(password: str, n: int) -> np.ndarray:
    """Key-derived PRNG bits for padding unused capacity positions."""
    seed = derive_embed_seed(password, "padding")
    return np.random.default_rng(seed).integers(0, 2, size=n, dtype=np.uint8)


# ── Capacity ──────────────────────────────────────────────────────────────────
def capacity_report(
    tex:        ORMTexture,
    config:     RelabelConfig = DEFAULT_CONFIG,
    compressor: str = "BC7",
    rs_nsym:    int = 32,
    _precomputed_eligs: dict | None = None,
) -> dict:
    comp_fn = lambda img: apply_compression(img, compressor)
    eligs   = _precomputed_eligs or _compute_channel_eligs(tex, comp_fn, config)
    report  = {}
    total   = 0
    for ch in CHANNEL_PRIORITY:
        cap = eligs[ch].capacity_bits()
        report[ch] = {
            "capacity_bits":   cap,
            "eligible_frac":   eligs[ch].eligible_fraction(),
            "safe_bin_frac":   eligs[ch].balance_report.safe_bin_fraction(),
            "max_plaintext_B": max(0, max_payload_bytes(cap, rs_nsym) - _LEN_HEADER),
        }
        total += cap
    n_rs_bits = (total // RS_BLOCK) * RS_BLOCK   # RS-aligned usable capacity
    report["total_bits"]      = total
    report["rs_aligned_bits"] = n_rs_bits
    report["max_plaintext_B"] = max(0, max_payload_bytes(n_rs_bits, rs_nsym) - _LEN_HEADER)
    report["compressor"]      = compressor
    return report


# ── Encode ────────────────────────────────────────────────────────────────────
@dataclass
class EncodeResult:
    stego_rgb:      np.ndarray
    bits_used:      int          # payload bits (RS-encoded)
    capacity_bits:  int          # total eligible bits
    rs_aligned_bits: int         # RS-aligned usable capacity
    payload_len:    int
    rs_nsym:        int
    compressor:     str
    channel_caps:   dict         # {ch: cap} for each channel

def encode(
    tex:        ORMTexture,
    plaintext:  bytes,
    password:   str,
    config:     RelabelConfig = DEFAULT_CONFIG,
    compressor: str = "BC7",
    rs_nsym:    int = 32,
    _precomputed_eligs: dict | None = None,
) -> EncodeResult:
    """
    Full-capacity keyed embedding with block-reservation.

    ALL eligible positions are filled:
      • Positions 0..n_pay_bits-1   (in permuted order): RS-encoded payload.
      • Positions n_pay_bits..total_cap-1: key-derived PRNG bits.

    Only the first n_rs_bits = floor(total_cap/2040)*2040 positions
    contribute to the RS structure; the rest are always PRNG-padded.
    """
    comp_fn  = lambda img: apply_compression(img, compressor)
    eligs    = _precomputed_eligs or _compute_channel_eligs(tex, comp_fn, config)
    caps     = {ch: eligs[ch].capacity_bits() for ch in CHANNEL_PRIORITY}
    total_cap = sum(caps.values())
    n_rs_bits = (total_cap // RS_BLOCK) * RS_BLOCK   # usable for RS

    if n_rs_bits == 0:
        raise ValueError("Texture too small: RS-aligned capacity is zero. Use 512×512+.")

    # Size check before AES (avoid wasting PBKDF2 time on oversized payloads)
    from .ecc import encoded_bit_length
    _hdr   = struct.pack("<I", len(plaintext))
    _probe = aes_encrypt(_hdr + plaintext, password)       # fast: 44+4+len bytes
    if encoded_bit_length(len(_probe), rs_nsym) > n_rs_bits:
        max_p = max(0, max_payload_bytes(n_rs_bits, rs_nsym) - _LEN_HEADER)
        raise ValueError(
            f"Payload too large for RS-aligned capacity {n_rs_bits} bits. "
            f"Max plaintext: {max_p} bytes."
        )
    blob = _probe  # reuse the AES output

    # Build fixed-length payload bits (always exactly n_rs_bits)
    pay_bits  = encode_bytes_fixed(blob, n_rs_bits, nsym=rs_nsym)
    n_pay     = len(pay_bits)   # == n_rs_bits by construction

    # Full bit buffer: payload + PRNG pad (key-derived) for all total_cap positions
    full_bits = _pad_prng(password, total_cap)
    full_bits[:n_pay] = pay_bits

    # Per-channel embedding with keyed permutation
    stego_chs = {"occlusion": tex.occlusion.copy(),
                 "roughness":  tex.roughness.copy(),
                 "metallic":   tex.metallic.copy()}
    cursor = 0

    for ch in CHANNEL_PRIORITY:
        cap = caps[ch]
        if cap == 0:
            continue
        perm    = _make_perm(password, ch, cap)
        chunk   = full_bits[cursor:cursor + cap]
        stego_ch, _ = _embed(stego_chs[ch], chunk, config,
                             elig=eligs[ch], permutation=perm)
        stego_chs[ch] = stego_ch
        cursor += cap

    stego_rgb = apply_compression(
        np.stack([
            np.clip(np.round(stego_chs["occlusion"]*255),0,255).astype(np.uint8),
            np.clip(np.round(stego_chs["roughness"] *255),0,255).astype(np.uint8),
            np.clip(np.round(stego_chs["metallic"]  *255),0,255).astype(np.uint8),
        ], axis=-1),
        compressor,
    )

    return EncodeResult(
        stego_rgb=stego_rgb, bits_used=n_pay,
        capacity_bits=total_cap, rs_aligned_bits=n_rs_bits,
        payload_len=len(plaintext), rs_nsym=rs_nsym,
        compressor=compressor, channel_caps=caps,
    )


# ── Decode ────────────────────────────────────────────────────────────────────
@dataclass
class DecodeResult:
    plaintext:      bytes
    bits_recovered: int

def decode(
    stego_rgb:          np.ndarray,
    tex:                ORMTexture,
    password:           str,
    config:             RelabelConfig = DEFAULT_CONFIG,
    compressor:         str  = "BC7",
    rs_nsym:            int  = 32,
    channel_bits:       dict | None = None,   # legacy compat, ignored
    _precomputed_eligs: dict | None = None,
) -> DecodeResult:
    comp_fn  = lambda img: apply_compression(img, compressor)
    eligs    = _precomputed_eligs or _compute_channel_eligs(tex, comp_fn, config)
    caps     = {ch: eligs[ch].capacity_bits() for ch in CHANNEL_PRIORITY}
    total_cap = sum(caps.values())
    n_rs_bits = (total_cap // RS_BLOCK) * RS_BLOCK

    stego_f  = stego_rgb.astype(np.float64) / 255.0
    stego_ch = {"occlusion": stego_f[:,:,0],
                "roughness":  stego_f[:,:,1],
                "metallic":   stego_f[:,:,2]}

    all_bits = np.empty(total_cap, dtype=np.uint8)
    cursor   = 0
    for ch in CHANNEL_PRIORITY:
        cap = caps[ch]
        if cap == 0:
            continue
        perm = _make_perm(password, ch, cap)
        bits = extract(stego_ch[ch], config, eligs[ch], permutation=perm)
        all_bits[cursor:cursor + cap] = bits
        cursor += cap

    # Only the first n_rs_bits carry RS-encoded payload.
    # With a wrong password the permutation is wrong → scrambled bits →
    # RS decode fails; catch it and raise InvalidTag for consistent API.
    try:
        import reedsolo as _reedsolo
        blob = decode_bits(all_bits[:n_rs_bits], nsym=rs_nsym)
    except _reedsolo.ReedSolomonError:
        from cryptography.exceptions import InvalidTag
        raise InvalidTag()   # wrong password → wrong permutation → scrambled RS
    full_plain = aes_decrypt(blob, password)
    plen       = struct.unpack("<I", full_plain[:_LEN_HEADER])[0]
    plaintext  = full_plain[_LEN_HEADER:_LEN_HEADER + plen]

    return DecodeResult(plaintext=plaintext, bits_recovered=n_rs_bits)
