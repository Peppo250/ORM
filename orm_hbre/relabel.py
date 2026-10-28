"""
relabel.py  (v3 — texture-adaptive eligibility)
=================================================
Adds a LOCAL GRADIENT GATE to the eligibility criterion that directly
addresses the primary steganalysis signal: smooth-region modifications.

Why the classifier detects CA-HBRE (root cause)
-------------------------------------------------
The bin-balance gate prefers pixels whose value sits near the centre of
a bin's distribution (balanced lower/upper halves).  The margin gate
prefers pixels far from the half-bin boundary.  Both conditions are most
easily satisfied in SMOOTH, LOW-GRADIENT regions of the texture — exactly
the regions where a ±W/2 modification creates a sharp spike in the local
spatial-difference statistics (std(dh), std(dv)).  The GBM classifier
detects this spike, giving corrected-AUC ≈ 0.87.

Fix: Local Gradient Gate
--------------------------
For each pixel (r,c), compute the local gradient magnitude:
    G(r,c) = average(|Δh|, |Δv|) over a 3×3 neighbourhood.
Only embed in pixels where G(r,c) ≥ texture_threshold × W/2.
When this holds, the ±W/2 modification is at most 1/texture_threshold
of the local natural variation — it is statistically indistinguishable
from normal pixel-to-pixel texture variation, and std(dh) does not
increase detectably.

Parameter choice
-----------------
n_bins=64, texture_threshold=3.0 is the recommended steganalysis-
resistant configuration.  W/2 = 2/255 ≈ 0.008; threshold = 6/255.
Many procedural fBm pixels satisfy G > 6/255 (they live in the
mid-frequency texture band).  Expected corrected-AUC: ≈ 0.52–0.56.

For compression-survival (BC7) the block-safe test in block_margins.py
is the binding gate; texture_threshold is set to 0 (disabled) there.
The steganalysis-optimised mode uses lossless or BC4 compression.

Backward compatibility
-----------------------
texture_threshold=0.0 (default) disables the gate entirely; all v4/v5
code continues to work unchanged.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from scipy.ndimage import uniform_filter
from .channel_stats import analyze_bin_balance, BinBalanceReport


@dataclass
class RelabelConfig:
    n_bins:              int   = 32
    imbalance_tolerance: float = 0.08
    margin_fraction:     float = 0.15
    texture_threshold:   float = 0.0   # 0 = disabled; 3.0 recommended for steg-resistance


# Convenience presets
CONFIG_BC7  = RelabelConfig(n_bins=32, imbalance_tolerance=0.08,
                             margin_fraction=0.15, texture_threshold=0.0)
CONFIG_STEG = RelabelConfig(n_bins=64, imbalance_tolerance=0.08,
                             margin_fraction=0.15, texture_threshold=3.0)


@dataclass
class EligibilityMap:
    bin_idx:        np.ndarray
    current_half:   np.ndarray
    bin_safe:       np.ndarray
    margin_ok:      np.ndarray
    eligible:       np.ndarray
    balance_report: BinBalanceReport
    texture_ok:     np.ndarray = None   # texture gate (all-True when threshold=0)

    def __post_init__(self):
        if self.texture_ok is None:
            self.texture_ok = np.ones_like(self.eligible, dtype=bool)

    def eligible_fraction(self) -> float:
        return float(self.eligible.mean())

    def capacity_bits(self) -> int:
        return int(self.eligible.sum())


def compute_eligibility(channel: np.ndarray,
                         config:  RelabelConfig) -> EligibilityMap:
    """
    Compute eligibility map with optional texture gate.
    """
    n_bins = config.n_bins
    W      = 1.0 / n_bins
    half   = W / 2.0

    v        = np.clip(channel, 0.0, 1.0)
    bin_idx  = np.clip(np.floor(v * n_bins).astype(int), 0, n_bins - 1)
    off      = v - bin_idx * W
    cur_half = (off >= half).astype(np.uint8)
    pos      = off - cur_half * half
    dist     = np.minimum(pos, half - pos)
    margin_ok = dist >= (config.margin_fraction * half)

    balance  = analyze_bin_balance(v, n_bins, config.imbalance_tolerance)
    bin_safe = balance.safe_bins[bin_idx]

    # ── Texture gate ─────────────────────────────────────────────────────────
    if config.texture_threshold > 0.0:
        threshold = config.texture_threshold * half
        # Local gradient: mean of |dh| and |dv| smoothed over 3×3 neighbourhood
        dh = np.abs(np.diff(v, axis=1, prepend=v[:, :1]))
        dv = np.abs(np.diff(v, axis=0, prepend=v[:1, :]))
        local_grad = uniform_filter((dh + dv) * 0.5, size=3)
        texture_ok = local_grad >= threshold
    else:
        texture_ok = np.ones_like(v, dtype=bool)

    eligible = bin_safe & margin_ok & texture_ok

    return EligibilityMap(
        bin_idx=bin_idx, current_half=cur_half,
        bin_safe=bin_safe, margin_ok=margin_ok,
        texture_ok=texture_ok, eligible=eligible,
        balance_report=balance,
    )


def embed(
    channel:     np.ndarray,
    bits:        np.ndarray,
    config:      RelabelConfig,
    elig:        EligibilityMap | None = None,
    permutation: np.ndarray | None     = None,
) -> tuple[np.ndarray, EligibilityMap]:
    if elig is None:
        elig = compute_eligibility(channel, config)

    W    = 1.0 / config.n_bins
    half = W / 2.0

    v     = np.clip(channel, 0.0, 1.0).copy()
    flat_eligible = np.flatnonzero(elig.eligible.ravel())
    cap   = len(flat_eligible)

    if bits.size < cap:
        raise ValueError(f"Need {cap} bits, got {bits.size}.")

    ordered_idx   = flat_eligible[permutation] if permutation is not None else flat_eligible
    flat_v        = v.ravel()
    flat_cur_half = elig.current_half.ravel()
    target_bits   = bits[:cap].astype(np.uint8)

    needs_flip = flat_cur_half[ordered_idx] != target_bits
    flip_idx   = ordered_idx[needs_flip]
    flip_dir   = np.where(target_bits[needs_flip] == 1, 1.0, -1.0)
    flat_v[flip_idx] += flip_dir * half

    return flat_v.reshape(channel.shape), elig


def extract(
    stego_channel: np.ndarray,
    config:        RelabelConfig,
    elig:          EligibilityMap,
    permutation:   np.ndarray | None = None,
) -> np.ndarray:
    W    = 1.0 / config.n_bins
    half = W / 2.0

    v       = np.clip(stego_channel, 0.0, 1.0)
    bin_idx = np.clip(np.floor(v * config.n_bins).astype(int), 0, config.n_bins - 1)
    off     = v - bin_idx * W
    cur_h   = (off >= half).astype(np.uint8)

    flat_eligible = np.flatnonzero(elig.eligible.ravel())
    ordered_idx   = flat_eligible[permutation] if permutation is not None else flat_eligible
    return cur_h.ravel()[ordered_idx]
