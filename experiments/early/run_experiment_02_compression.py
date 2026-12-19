"""
Experiment 2: Compression Coupling Analysis
============================================
Three questions, in order of architectural importance:

Q1. BER (bit error rate) after embed → compress → decompress → extract.
    Does the current margin model (derived from per-pixel, per-channel
    analysis) actually give bit-perfect recovery through BC1/BC7?
    Measured per channel (AO / Roughness / Metallic) and per compressor
    (lossless / BC1 / BC7).

Q2. Cross-channel leakage: when we embed bits into ONLY one channel,
    does block quantization shift the OTHER channels' values? And by how
    much? This is the cross-channel coupling effect that BC5 (used in
    the normal-map paper) didn't have because it compresses two channels
    INDEPENDENTLY, while BC1/BC7 treat all three jointly.

Q3. Block-aware safety margin: if we tighten margin_fraction to account
    for the BLOCK-LEVEL worst-case quantization error, does BER drop to
    zero? What is the capacity cost of the tighter margin?

All results are deterministic (no ML classifier). The BER numbers are
the primary quantitative evidence for Contribution 3.
"""

from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root

import numpy as np
from dataclasses import dataclass, field

from orm_hbre.procedural import generate_orm
from orm_hbre.relabel import RelabelConfig, compute_eligibility, embed, extract
from orm_hbre.compress import apply_compression


# ---------------------------------------------------------------------------
# Helper: pack single channel into RGB ORM for compression, unpack after
# ---------------------------------------------------------------------------

def _make_stego_rgb(tex, stego_channel: np.ndarray, target: str) -> np.ndarray:
    """Build an RGB ORM image where `target` channel has stego values,
    the other two carry cover values."""
    ao  = tex.occlusion if target != "occlusion"  else stego_channel
    ro  = tex.roughness if target != "roughness"  else stego_channel
    me  = tex.metallic  if target != "metallic"   else stego_channel
    stacked = np.stack([ao, ro, me], axis=-1)
    return np.clip(np.round(stacked * 255.0), 0, 255).astype(np.uint8)


def _channel_from_rgb(rgb_uint8: np.ndarray, target: str) -> np.ndarray:
    idx = {"occlusion": 0, "roughness": 1, "metallic": 2}[target]
    return rgb_uint8[:, :, idx].astype(np.float64) / 255.0


# ---------------------------------------------------------------------------
# Q2: Cross-channel leakage measurement
# ---------------------------------------------------------------------------

def measure_cross_channel_leakage(tex, stego_channel: np.ndarray, target: str,
                                   compressor: str) -> dict:
    """Measure how much the OTHER two channels shift after compressing an ORM
    image where only `target` was modified."""
    cover_rgb = np.clip(
        np.round(np.stack([tex.occlusion, tex.roughness, tex.metallic], axis=-1) * 255.0),
        0, 255
    ).astype(np.uint8)
    stego_rgb = _make_stego_rgb(tex, stego_channel, target)

    cover_compressed = apply_compression(cover_rgb, compressor)
    stego_compressed = apply_compression(stego_rgb, compressor)

    ch_names = ["occlusion", "roughness", "metallic"]
    leakage = {}
    for i, name in enumerate(ch_names):
        if name == target:
            continue
        cover_ch = cover_compressed[:, :, i].astype(int)
        stego_ch = stego_compressed[:, :, i].astype(int)
        diff = np.abs(cover_ch - stego_ch)
        leakage[name] = dict(
            max_shift=int(diff.max()),
            mean_shift=float(diff.mean()),
            frac_shifted=float((diff > 0).mean()),
        )
    return leakage


# ---------------------------------------------------------------------------
# Q1 + Q3: BER measurement and block-aware margin search
# ---------------------------------------------------------------------------

@dataclass
class CompressionResult:
    channel: str
    compressor: str
    seed: int
    margin_fraction: float
    eligible_fraction: float
    capacity_bits: int
    n_bits_embedded: int
    n_bits_error: int
    ber: float
    leakage: dict = field(default_factory=dict)


def measure_ber(tex, target: str, compressor: str, seed: int,
                config: RelabelConfig, n_bits: int | None = None) -> CompressionResult:
    """Embed a random payload into `target`, compress full ORM, decompress,
    extract from target channel, and measure BER."""
    ch_map = {"occlusion": tex.occlusion, "roughness": tex.roughness, "metallic": tex.metallic}
    channel = ch_map[target]
    elig = compute_eligibility(channel, config)
    capacity = elig.capacity_bits()

    if capacity == 0:
        return CompressionResult(target, compressor, seed, config.margin_fraction,
                                 0.0, 0, 0, 0, 0.0)

    n = min(capacity, n_bits) if n_bits else capacity
    rng = np.random.default_rng(seed * 10000 + hash(target) % 1000)
    payload = rng.integers(0, 2, size=capacity, dtype=np.uint8)

    stego_channel, elig_used = embed(channel, payload, config, elig=elig)

    # Pack into full RGB ORM and compress
    stego_rgb = _make_stego_rgb(tex, stego_channel, target)
    decompressed_rgb = apply_compression(stego_rgb, compressor)
    decompressed_channel = _channel_from_rgb(decompressed_rgb, target)

    # Measure leakage on the way
    leakage = measure_cross_channel_leakage(tex, stego_channel, target, compressor)

    # Extract from decompressed channel using SAME eligibility map as encoder
    recovered = extract(decompressed_channel, config, elig_used)
    n_errors = int(np.sum(payload[:n] != recovered[:n]))

    return CompressionResult(
        channel=target,
        compressor=compressor,
        seed=seed,
        margin_fraction=config.margin_fraction,
        eligible_fraction=elig.eligible_fraction(),
        capacity_bits=capacity,
        n_bits_embedded=n,
        n_bits_error=n_errors,
        ber=n_errors / n if n > 0 else 0.0,
        leakage=leakage,
    )


def find_zero_ber_margin(tex, target: str, compressor: str, seed: int,
                          n_bins: int = 32, imbalance_tol: float = 0.08,
                          margin_search: list | None = None) -> tuple[float, int]:
    """Binary/grid search for the smallest margin_fraction that achieves BER=0.
    Returns (margin_fraction, capacity_at_that_margin)."""
    if margin_search is None:
        margin_search = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                         0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    for m in margin_search:
        config = RelabelConfig(n_bins=n_bins, imbalance_tolerance=imbalance_tol, margin_fraction=m)
        res = measure_ber(tex, target, compressor, seed, config)
        if res.ber == 0.0:
            return m, res.capacity_bits
    return float("nan"), 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    N_SEEDS = 3
    CHANNELS = ["occlusion", "roughness", "metallic"]
    COMPRESSORS = ["lossless", "BC1", "BC7"]
    SHAPE = (512, 512)

    base_config = RelabelConfig(n_bins=32, imbalance_tolerance=0.08, margin_fraction=0.15)

    print("=" * 90)
    print("Q1 + Q2: BER and cross-channel leakage at BASELINE margin (margin_fraction=0.15)")
    print("=" * 90)
    header = f"{'channel':>10}  {'compressor':>8}  {'seed':>4}  {'elig%':>6}  {'capacity':>9}  {'BER':>8}  {'leakage_max(other_chs)':>22}"
    print(header)

    all_results = []
    for seed in range(N_SEEDS):
        tex = generate_orm(shape=SHAPE, seed=seed)
        for target in CHANNELS:
            for comp in COMPRESSORS:
                res = measure_ber(tex, target, comp, seed, base_config)
                all_results.append(res)
                # Summarize leakage as max shift across non-target channels
                max_leak = max((v["max_shift"] for v in res.leakage.values()), default=0)
                mean_leak = np.mean([v["mean_shift"] for v in res.leakage.values()]) if res.leakage else 0.0
                print(f"{target:>10}  {comp:>8}  {seed:>4}  "
                      f"{res.eligible_fraction*100:>6.2f}  "
                      f"{res.capacity_bits:>9}  "
                      f"{res.ber:>8.6f}  "
                      f"max={max_leak:3d} mean={mean_leak:.3f}")

    print()
    print("=" * 90)
    print("Q3: Minimum margin_fraction for BER=0, per channel per compressor (seed=0)")
    print("=" * 90)
    print(f"{'channel':>10}  {'compressor':>8}  {'baseline_ber':>12}  {'zero_ber_margin':>16}  {'capacity_at_zero_ber':>20}")

    tex0 = generate_orm(shape=SHAPE, seed=0)
    for target in CHANNELS:
        for comp in COMPRESSORS:
            baseline = next(r for r in all_results if r.channel == target
                            and r.compressor == comp and r.seed == 0)
            zero_margin, zero_cap = find_zero_ber_margin(tex0, target, comp, seed=0)
            print(f"{target:>10}  {comp:>8}  {baseline.ber:>12.6f}  "
                  f"{zero_margin:>16.2f}  {zero_cap:>20}")

    print()
    print("=" * 90)
    print("Aggregate BER summary (mean over seeds)")
    print("=" * 90)
    for comp in COMPRESSORS:
        print(f"  {comp}:")
        for ch in CHANNELS:
            rows = [r for r in all_results if r.channel == ch and r.compressor == comp]
            avg_ber = np.mean([r.ber for r in rows])
            avg_elig = np.mean([r.eligible_fraction for r in rows])
            print(f"    {ch:>10}: BER={avg_ber:.6f}  elig%={avg_elig*100:.2f}")


if __name__ == "__main__":
    main()
