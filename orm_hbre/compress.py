"""
compress.py  (v2 — vectorised batch compressor)
================================================
BC1 and BC7-approximate texture compression, with a vectorised
internal path that processes ALL 4×4 blocks in one numpy call.

_bc1/bc7_compress_blocks_batched(blocks_f):
  blocks_f: (N, 4, 4, 3) float64 in [0, 255]
  returns:  (N, 4, 4, 3) float64 reconstructed

  Replaces the Python for-loop with:
    batched PCA  (np.linalg.eigh on all covariance matrices at once)
    batched palette construction
    batched nearest-colour assignment via broadcast

The public compress/decompress functions reshape to/from (H, W, 3) images.
H and W must be multiples of 4.

Cross-channel coupling note (key for Contribution 3)
------------------------------------------------------
BC1 and BC7 quantize R, G, B JOINTLY per 4×4 block: the PCA axis
and palette entries are computed from the full RGB point cloud.
This means an embedding shift in one channel rotates the PCA axis,
changing the palette and reconstruction for ALL channels in that block.
This is fundamentally different from BC5 (used in the normal-map paper),
which compresses R and G INDEPENDENTLY as two separate BC4 channels.
"""

from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# Shared: PCA endpoint finding, quantisation, palette, assignment
# ---------------------------------------------------------------------------

def _pca_endpoints_batch(pixels_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Batch PCA endpoint finding.
    pixels_f: (N, 16, 3) float64 in [0, 255]
    Returns ep0, ep1: each (N, 3)
    """
    centers  = pixels_f.mean(axis=1, keepdims=True)         # (N, 1, 3)
    shifted  = pixels_f - centers                            # (N, 16, 3)
    cov      = np.einsum('nij,nik->njk', shifted, shifted)   # (N, 3, 3)

    try:
        _, eigvecs = np.linalg.eigh(cov)                     # (N, 3), (N, 3, 3)
        axis = eigvecs[:, :, -1]                             # (N, 3)
    except np.linalg.LinAlgError:
        axis = np.ones((pixels_f.shape[0], 3)) / np.sqrt(3)

    proj     = np.einsum('nij,nj->ni', shifted, axis)        # (N, 16)
    proj_min = proj.min(axis=1)                              # (N,)
    proj_max = proj.max(axis=1)                              # (N,)

    ep0 = centers[:, 0, :] + proj_min[:, None] * axis       # (N, 3)
    ep1 = centers[:, 0, :] + proj_max[:, None] * axis       # (N, 3)
    return ep0, ep1


def _quantize_565_batch(colors: np.ndarray) -> np.ndarray:
    """Quantise (N, 3) float RGB to R5G6B5 and back."""
    r = np.clip(np.round(colors[:, 0] / 255.0 * 31), 0, 31)
    g = np.clip(np.round(colors[:, 1] / 255.0 * 63), 0, 63)
    b = np.clip(np.round(colors[:, 2] / 255.0 * 31), 0, 31)
    return np.stack([r/31*255, g/63*255, b/31*255], axis=1)


def _quantize_nbits_batch(colors: np.ndarray, bits: int) -> np.ndarray:
    """Quantise (N, 3) float RGB to `bits` bits per channel and back."""
    levels = float((1 << bits) - 1)
    q = np.clip(np.round(colors / 255.0 * levels), 0, levels)
    return q / levels * 255.0


def _build_palette_batch(ep0: np.ndarray, ep1: np.ndarray) -> np.ndarray:
    """
    Build 4-entry palette per block.
    ep0, ep1: (N, 3)
    Returns palette: (N, 4, 3)
    """
    return np.stack([ep0, ep1,
                     (2*ep0 + ep1) / 3.0,
                     (ep0 + 2*ep1) / 3.0], axis=1)           # (N, 4, 3)


def _assign_batch(pixels_f: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """
    Assign each pixel to nearest palette entry and reconstruct.
    pixels_f: (N, 16, 3)
    palette:  (N, 4, 3)
    Returns reconstructed: (N, 16, 3)
    """
    diff  = pixels_f[:, :, None, :] - palette[:, None, :, :]  # (N, 16, 4, 3)
    dists = (diff ** 2).sum(axis=-1)                           # (N, 16, 4)
    idx   = dists.argmin(axis=-1)                              # (N, 16)
    return palette[np.arange(palette.shape[0])[:, None], idx]  # (N, 16, 3)


# ---------------------------------------------------------------------------
# Batched block compressors: input / output (N, 4, 4, 3)
# ---------------------------------------------------------------------------

def _bc1_compress_blocks_batched(blocks_f: np.ndarray) -> np.ndarray:
    N       = blocks_f.shape[0]
    pixels  = blocks_f.reshape(N, 16, 3)
    ep0, ep1 = _pca_endpoints_batch(pixels)
    ep0_q   = _quantize_565_batch(ep0)
    ep1_q   = _quantize_565_batch(ep1)
    palette = _build_palette_batch(ep0_q, ep1_q)
    recon   = _assign_batch(pixels, palette)
    return np.clip(np.round(recon), 0, 255).reshape(N, 4, 4, 3)


def _bc7_compress_blocks_batched(blocks_f: np.ndarray, endpoint_bits: int = 7) -> np.ndarray:
    N       = blocks_f.shape[0]
    pixels  = blocks_f.reshape(N, 16, 3)
    ep0, ep1 = _pca_endpoints_batch(pixels)
    ep0_q   = _quantize_nbits_batch(ep0, endpoint_bits)
    ep1_q   = _quantize_nbits_batch(ep1, endpoint_bits)
    palette = _build_palette_batch(ep0_q, ep1_q)
    recon   = _assign_batch(pixels, palette)
    return np.clip(np.round(recon), 0, 255).reshape(N, 4, 4, 3)


# ---------------------------------------------------------------------------
# Public image-level API: (H, W, 3) uint8 → (H, W, 3) uint8
# ---------------------------------------------------------------------------

def _image_to_blocks(rgb_uint8: np.ndarray) -> np.ndarray:
    """Reshape (H, W, 3) uint8 into (N_blocks, 4, 4, 3) float64."""
    H, W, _ = rgb_uint8.shape
    assert H % 4 == 0 and W % 4 == 0
    img_f = rgb_uint8.astype(np.float64)
    # (H/4, 4, W/4, 4, 3) → (N, 4, 4, 3)
    return img_f.reshape(H//4, 4, W//4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 4, 4, 3)


def _blocks_to_image(blocks: np.ndarray, H: int, W: int) -> np.ndarray:
    """Reshape (N_blocks, 4, 4, 3) uint8 into (H, W, 3) uint8."""
    return (blocks.reshape(H//4, W//4, 4, 4, 3)
                  .transpose(0, 2, 1, 3, 4)
                  .reshape(H, W, 3)
                  .astype(np.uint8))


def bc1_compress_decompress(rgb_uint8: np.ndarray) -> np.ndarray:
    H, W, _ = rgb_uint8.shape
    assert H % 4 == 0 and W % 4 == 0
    blocks    = _image_to_blocks(rgb_uint8)
    recon     = _bc1_compress_blocks_batched(blocks.astype(np.float64))
    return _blocks_to_image(recon, H, W)


def bc7_approx_compress_decompress(rgb_uint8: np.ndarray, endpoint_bits: int = 7) -> np.ndarray:
    H, W, _ = rgb_uint8.shape
    assert H % 4 == 0 and W % 4 == 0
    blocks    = _image_to_blocks(rgb_uint8)
    recon     = _bc7_compress_blocks_batched(blocks.astype(np.float64), endpoint_bits)
    return _blocks_to_image(recon, H, W)


def lossless_roundtrip(rgb_uint8: np.ndarray) -> np.ndarray:
    return rgb_uint8.copy()


COMPRESSORS = {
    "lossless": lossless_roundtrip,
    "BC1":      bc1_compress_decompress,
    "BC7":      bc7_approx_compress_decompress,
}


def apply_compression(rgb_uint8: np.ndarray, mode: str) -> np.ndarray:
    if mode not in COMPRESSORS:
        raise ValueError(f"Unknown mode '{mode}'. Options: {list(COMPRESSORS)}")
    return COMPRESSORS[mode](rgb_uint8)


# ---------------------------------------------------------------------------
# BC4 single-channel compression (simulates ORM stored as three BC4 textures)
# The key advantage over BC7: each channel is compressed INDEPENDENTLY,
# eliminating all cross-channel PCA coupling.  This is the recommended
# storage format for steganography-aware ORM pipelines.
# ---------------------------------------------------------------------------

def _bc4_compress_blocks_batched(ch_blocks_f: np.ndarray) -> np.ndarray:
    """
    Batch BC4 (single-channel) compress+decompress.
    ch_blocks_f: (N, 4, 4) float64 in [0, 255]
    Returns:     (N, 4, 4) float64 reconstructed

    BC4 stores two 8-bit endpoint values per block and 4-bit interpolation
    indices for each of 16 pixels.  We simulate: find min/max per block,
    quantise endpoints to 8 bits, interpolate 8 palette levels, assign each
    pixel to nearest.  This is more faithful to real BC4 than BC7's
    RGB-PCA approach.
    """
    N = ch_blocks_f.shape[0]
    pixels = ch_blocks_f.reshape(N, 16)          # (N, 16)

    ep0 = pixels.min(axis=1, keepdims=True)      # (N, 1)
    ep1 = pixels.max(axis=1, keepdims=True)      # (N, 1)

    # Quantise endpoints to 8 bits and back
    ep0_q = np.round(ep0 / 255.0 * 255.0).clip(0, 255)
    ep1_q = np.round(ep1 / 255.0 * 255.0).clip(0, 255)

    # BC4 with ep0 > ep1: 8 interpolated values (indices 0-7)
    palette = np.zeros((N, 8), dtype=np.float64)
    palette[:, 0] = ep0_q[:, 0]
    palette[:, 1] = ep1_q[:, 0]
    for k in range(2, 8):
        alpha = (7 - k) / 7.0
        palette[:, k] = (alpha * ep0_q[:, 0] + (1 - alpha) * ep1_q[:, 0])

    # Assign each pixel to nearest palette entry
    diff  = pixels[:, :, None] - palette[:, None, :]      # (N, 16, 8)
    dists = diff ** 2                                       # (N, 16, 8)
    idx   = dists.argmin(axis=2)                           # (N, 16)
    recon = palette[np.arange(N)[:, None], idx]            # (N, 16)

    return np.clip(np.round(recon), 0, 255).reshape(N, 4, 4)


def bc4_compress_decompress_channel(channel_uint8: np.ndarray) -> np.ndarray:
    """
    Apply BC4 compress+decompress to a single (H, W) uint8 channel.
    H and W must be multiples of 4.
    Returns (H, W) uint8 reconstructed.
    """
    H, W = channel_uint8.shape
    assert H % 4 == 0 and W % 4 == 0
    ch_f  = channel_uint8.astype(np.float64)
    # Reshape to blocks: (N, 4, 4)
    blocks = (ch_f.reshape(H//4, 4, W//4, 4)
                   .transpose(0, 2, 1, 3)
                   .reshape(-1, 4, 4))
    recon  = _bc4_compress_blocks_batched(blocks)
    # Reshape back
    out    = (recon.reshape(H//4, W//4, 4, 4)
                   .transpose(0, 2, 1, 3)
                   .reshape(H, W))
    return out.astype(np.uint8)


def bc4_orm_compress_decompress(rgb_uint8: np.ndarray) -> np.ndarray:
    """
    Compress each ORM channel independently using BC4.
    rgb_uint8: (H, W, 3) uint8
    Returns:   (H, W, 3) uint8

    This eliminates ALL cross-channel PCA coupling and allows each channel
    to use its own independent block-safe eligibility — no block reservation
    needed.  Total capacity is the sum of three independent BC4-safe sets,
    which is significantly higher than the BC7 block-reservation capacity.
    """
    H, W, _ = rgb_uint8.shape
    out = np.empty_like(rgb_uint8)
    for c in range(3):
        out[:, :, c] = bc4_compress_decompress_channel(rgb_uint8[:, :, c])
    return out


COMPRESSORS["BC4_orm"] = bc4_orm_compress_decompress
