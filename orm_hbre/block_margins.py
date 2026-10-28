"""
block_margins.py  (v6 — correct architecture)
===============================================
Three bugs diagnosed and fixed:

Bug 1: Test at half-bin CENTERS, not actual embedding positions.
  The embed function shifts v → v ± W/2 preserving within-half offset.
  A pixel at position p within its half ends up at p within the new half.
  If p is small (pixel near the half-bin boundary), the embedded value
  is also near the boundary — but the CENTER test (at W/4 or 3W/4) is
  always maximally safe, so it passes even when the actual p would fail.
  FIX: test at the actual pre/post-flip values for each pixel.

Bug 2: Block palette step > embedding shift on high-variance blocks.
  BC7 builds 4 palette entries across the block's colour range. If the
  block's range in the target channel >> half-bin width (W/2), the palette
  step = range/3 > W/2, so the embedding shift cannot move a pixel across
  a palette-entry boundary — both bit-0 and bit-1 positions map to the
  same palette entry, making the bit undetectable.
  FIX: gate on block range in the target channel. A block is usable only
  if its range allows the embedding shift to cross a palette boundary.
  Equivalently, just let the empirical per-pixel test catch this
  automatically (if both lo and hi map to same palette entry, the test
  fails → pixel excluded). Bug 1 fix already exposes this correctly.

Bug 3: Multiple pixels embedded per block → intra-block PCA coupling.
  The per-pixel test assumes all other pixels in the block stay at cover
  values. Embedding in multiple pixels in the same block simultaneously
  rotates the PCA axis, invalidating the individual test results.
  FIX: allow at most ONE embedding per 4×4 block (the pixel with the
  largest margin to its half-bin boundary). With only one changed pixel
  per block, the per-pixel test is exactly correct.

Result: BER = 0 by construction. Capacity = number of eligible blocks
per channel (at most H*W/16 = 16384 for 512×512).
"""

from __future__ import annotations
import numpy as np
from .channel_stats import analyze_bin_balance
from .relabel import RelabelConfig, EligibilityMap, embed

_CH_IDX = {"occlusion": 0, "roughness": 1, "metallic": 2}


def _get_channel(tex, name: str) -> np.ndarray:
    return {"occlusion": tex.occlusion,
            "roughness": tex.roughness,
            "metallic":  tex.metallic}[name]


def _half_of_arr(v: np.ndarray, n_bins: int) -> np.ndarray:
    BW = 1.0 / n_bins
    b  = np.clip(np.floor(v * n_bins).astype(int), 0, n_bins - 1)
    return ((v - b * BW) >= (BW / 2.0)).astype(np.uint8)


def _build_batch(cover_u8: np.ndarray,
                 test_rows: np.ndarray, test_cols: np.ndarray,
                 v0_u8: np.ndarray, v1_u8: np.ndarray,
                 ch_idx: int, H: int, Wp: int) -> np.ndarray:
    """
    Build (2*N*4, 4, 3) uint8 batch: for each eligible pixel i,
      rows [8i : 8i+4] = block with pixel i set to v0_u8[i]  (bit-0 test)
      rows [8i+4: 8i+8] = block with pixel i set to v1_u8[i] (bit-1 test)
    """
    N   = len(test_rows)
    r0s = (test_rows // 4) * 4
    c0s = (test_cols // 4) * 4
    lr  = test_rows - r0s
    lc  = test_cols - c0s

    # Extract all 4×4 patches via 16 vectorised numpy ops (no pixel loop)
    all_patches = np.empty((N, 4, 4, 3), dtype=np.uint8)
    for dr in range(4):
        rows = np.clip(r0s + dr, 0, H - 1)
        for dc in range(4):
            cols = np.clip(c0s + dc, 0, Wp - 1)
            all_patches[:, dr, dc, :] = cover_u8[rows, cols, :]

    p0 = all_patches.copy()
    p1 = all_patches.copy()
    p0[np.arange(N), lr, lc, ch_idx] = v0_u8   # actual bit-0 embedding position
    p1[np.arange(N), lr, lc, ch_idx] = v1_u8   # actual bit-1 embedding position

    combined        = np.empty((2 * N, 4, 4, 3), dtype=np.uint8)
    combined[0::2]  = p0
    combined[1::2]  = p1
    return combined.reshape(2 * N * 4, 4, 3), lr, lc


def compute_compression_aware_eligibility(
    tex,
    target_channel: str,
    config: RelabelConfig,
    compressor_fn,
    safety_factor: float = 1.0,   # kept for API compat; unused in v6
) -> tuple[EligibilityMap, np.ndarray]:
    """
    Correct per-block empirical eligibility for CA-HBRE under block compression.

    Returns a pixel mask where:
      - at most ONE pixel per 4×4 block is marked eligible
      - that pixel's bit-0 and bit-1 actual embedding values both survive
        a full compress → decompress round-trip of its block
      - the pixel has the highest half-bin margin among candidates in its block

    These three guarantees together mean: embed(channel, bits, config, elig)
    followed by pack-into-ORM → compress → decompress → extract gives BER=0
    by construction.
    """
    ch_idx  = _CH_IDX[target_channel]
    channel = _get_channel(tex, target_channel)
    H, Wp   = channel.shape
    n_bins  = config.n_bins
    BW      = 1.0 / n_bins
    half    = BW / 2.0

    # ── Gate 1: bin-balance ────────────────────────────────────────────────
    balance     = analyze_bin_balance(channel, n_bins, config.imbalance_tolerance)
    bin_idx_map = np.clip(np.floor(channel * n_bins).astype(int), 0, n_bins - 1)
    bin_safe    = balance.safe_bins[bin_idx_map]

    # Cover RGB uint8 for block extraction
    cover_u8 = np.stack([
        np.clip(np.round(tex.occlusion * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(tex.roughness * 255.0), 0, 255).astype(np.uint8),
        np.clip(np.round(tex.metallic  * 255.0), 0, 255).astype(np.uint8),
    ], axis=-1)

    test_rows, test_cols = np.nonzero(bin_safe)
    N = len(test_rows)

    offset_in_bin = channel - bin_idx_map * BW
    current_half  = (offset_in_bin >= half).astype(np.uint8)
    pos_in_half   = offset_in_bin - current_half.astype(float) * half  # [0, half)
    dist_to_edge  = np.minimum(pos_in_half, half - pos_in_half)        # [0, half/2]

    comp_safe = np.zeros((H, Wp), dtype=bool)

    if N == 0:
        elig = EligibilityMap(bin_idx=bin_idx_map, current_half=current_half,
                              bin_safe=bin_safe, margin_ok=comp_safe,
                              texture_ok=np.ones_like(bin_safe, dtype=bool),
                              eligible=np.zeros((H, Wp), dtype=bool),
                              balance_report=balance)
        return elig, comp_safe

    # ── Compute ACTUAL bit-0 and bit-1 values for each candidate pixel ────
    # Bug 1 fix: test at real embedding positions, not half-bin centres.
    # If currently in lower half:  bit-0 = v (no flip), bit-1 = v + half
    # If currently in upper half:  bit-0 = v - half,    bit-1 = v (no flip)
    v_arr      = channel[test_rows, test_cols]
    cur_h_arr  = current_half[test_rows, test_cols]
    v0 = np.where(cur_h_arr == 0, v_arr,          v_arr - half)  # bit-0 values
    v1 = np.where(cur_h_arr == 0, v_arr + half,   v_arr        )  # bit-1 values
    v0 = np.clip(v0, 0.0, 1.0)
    v1 = np.clip(v1, 0.0, 1.0)

    v0_u8 = np.clip(np.round(v0 * 255.0), 0, 255).astype(np.uint8)
    v1_u8 = np.clip(np.round(v1 * 255.0), 0, 255).astype(np.uint8)

    # ── Build batch and compress in one call ──────────────────────────────
    batch, lr, lc = _build_batch(cover_u8, test_rows, test_cols,
                                  v0_u8, v1_u8, ch_idx, H, Wp)
    decomp = compressor_fn(batch)

    # ── Read back and check correct half-bin membership ───────────────────
    lo_row_idx = np.arange(N, dtype=np.intp) * 8 + lr.astype(np.intp)
    hi_row_idx = np.arange(N, dtype=np.intp) * 8 + 4 + lr.astype(np.intp)

    recon_lo = decomp[lo_row_idx, lc.astype(np.intp), ch_idx].astype(np.float64) / 255.0
    recon_hi = decomp[hi_row_idx, lc.astype(np.intp), ch_idx].astype(np.float64) / 255.0

    survived = (_half_of_arr(recon_lo, n_bins) == 0) & (_half_of_arr(recon_hi, n_bins) == 1)

    # ── Gate 3: deduplicate to ONE pixel per 4×4 block ───────────────────
    # Bug 3 fix: with only one changed pixel per block, the per-pixel test
    # is exact (no intra-block coupling). Choose the pixel with the largest
    # dist_to_edge (most central within its half-bin = most robust).
    candidate_mask = np.zeros((H, Wp), dtype=bool)
    candidate_mask[test_rows[survived], test_cols[survived]] = True

    dist_arr = dist_to_edge.copy()
    dist_arr[~candidate_mask] = -1.0   # exclude non-survived pixels from selection

    # For each block, find the pixel with the highest dist_to_edge.
    # Process block by block using numpy block-grid operations.
    n_bh = H  // 4
    n_bw = Wp // 4
    dist_blocks = (dist_arr
                   .reshape(n_bh, 4, n_bw, 4)
                   .transpose(0, 2, 1, 3)
                   .reshape(n_bh, n_bw, 16))          # (n_bh, n_bw, 16)

    best_local = dist_blocks.argmax(axis=2)            # (n_bh, n_bw)
    has_candidate = (dist_blocks.max(axis=2) > -0.5)   # (n_bh, n_bw) bool

    # Reconstruct global pixel indices for the winners
    best_lr = best_local // 4
    best_lc = best_local % 4
    global_r = (np.arange(n_bh)[:, None] * 4 + best_lr)  # (n_bh, n_bw)
    global_c = (np.arange(n_bw)[None, :] * 4 + best_lc)  # (n_bh, n_bw)

    final_eligible = np.zeros((H, Wp), dtype=bool)
    mask = has_candidate
    final_eligible[global_r[mask], global_c[mask]] = True

    comp_safe = candidate_mask   # comp_safe = passed per-pixel test (before dedup)

    elig = EligibilityMap(
        bin_idx=bin_idx_map,
        current_half=current_half,
        bin_safe=bin_safe,
        margin_ok=comp_safe,
        texture_ok=np.ones_like(bin_safe, dtype=bool),
        eligible=final_eligible,
        balance_report=balance,
    )
    return elig, comp_safe


def embed_compression_aware(
    tex, target_channel: str, bits: np.ndarray,
    config: RelabelConfig, compressor_fn, safety_factor: float = 1.0,
) -> tuple[np.ndarray, EligibilityMap]:
    channel = _get_channel(tex, target_channel)
    elig, _ = compute_compression_aware_eligibility(
        tex, target_channel, config, compressor_fn, safety_factor)
    if elig.capacity_bits() == 0:
        return channel.copy(), elig
    stego_ch, elig_used = embed(channel, bits, config, elig=elig)
    return stego_ch, elig_used
