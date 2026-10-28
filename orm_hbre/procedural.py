"""
procedural.py
=============
Synthetic ORM (Occlusion / Roughness / Metallic) texture generation via
multi-octave value noise (fBm), with per-channel distribution shaping so
that the three channels reflect the statistics real packed PBR textures
actually have:

  - Occlusion : broad, low-frequency, right-skewed (mostly "unoccluded",
                occasional dark cavities).
  - Roughness : mid-frequency, roughly unimodal / continuous over [0,1].
  - Metallic  : sparse, strongly BIMODAL near 0 and 1 (materials are
                "mostly metal" or "mostly not", with soft blend edges).

This distribution shaping matters: the whole point of this module's
downstream use (relabel.py) is to test whether HBRE-style relabeling
still preserves per-channel statistics when the domain is a bounded
linear scalar instead of a circular angular phase. If we generated all
three channels with the same bland unimodal noise, we'd never surface
the metallic bimodality problem the theory needs to confront.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


def _value_noise_2d(shape: tuple[int, int], res: int, rng: np.random.Generator) -> np.ndarray:
    """Bilinear-upsampled random grid — the workhorse of value-noise fBm.

    `res` is the resolution of the underlying coarse random lattice; the
    output is smoothly interpolated up to `shape`. This is a standard,
    dependency-free stand-in for classic Perlin gradient noise: cheaper,
    and statistically adequate for our purposes (we care about the
    *distribution* of the final channel, not exact Perlin gradient
    continuity properties).
    """
    h, w = shape
    grid = rng.standard_normal((res + 1, res + 1))

    # Coordinates in grid space for every output pixel.
    ys = np.linspace(0, res, h)
    xs = np.linspace(0, res, w)
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    y1 = np.clip(y0 + 1, 0, res)
    x1 = np.clip(x0 + 1, 0, res)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]

    # Smoothstep interpolation (classic Perlin ease curve) for smoother fBm.
    def smooth(t):
        return t * t * (3 - 2 * t)

    fy_s = smooth(fy)
    fx_s = smooth(fx)

    top = grid[np.ix_(y0, x0)] * (1 - fx_s) + grid[np.ix_(y0, x1)] * fx_s
    bot = grid[np.ix_(y1, x0)] * (1 - fx_s) + grid[np.ix_(y1, x1)] * fx_s
    return top * (1 - fy_s) + bot * fy_s


def fbm(
    shape: tuple[int, int],
    octaves: int = 6,
    base_res: int = 4,
    lacunarity: float = 2.0,
    persistence: float = 0.55,
    seed: int | None = None,
) -> np.ndarray:
    """Fractional Brownian motion via stacked octaves of value noise.

    Returns an array with roughly zero mean and unit-ish variance
    (not normalized to [0,1] — that's the caller's job, since how you
    squash the raw fBm field into [0,1] is exactly what gives each
    channel its distinct target distribution).
    """
    rng = np.random.default_rng(seed)
    out = np.zeros(shape, dtype=np.float64)
    amplitude = 1.0
    res = base_res
    norm = 0.0
    for _ in range(octaves):
        out += amplitude * _value_noise_2d(shape, res, rng)
        norm += amplitude
        amplitude *= persistence
        res = max(2, int(res * lacunarity))
    return out / norm


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.full_like(x, 0.5)
    return (x - lo) / (hi - lo)


def _sigmoid(x: np.ndarray, k: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-k * x))


@dataclass
class ORMTexture:
    """A synthetic ORM texture: three float64 channels in [0, 1]."""
    occlusion: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    seed: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.occlusion.shape

    def as_rgb_uint8(self) -> np.ndarray:
        """Pack into an (H, W, 3) uint8 array, R=AO, G=Roughness, B=Metallic —
        the standard glTF/Unreal/Godot ORM channel convention."""
        stacked = np.stack([self.occlusion, self.roughness, self.metallic], axis=-1)
        return np.clip(np.round(stacked * 255.0), 0, 255).astype(np.uint8)


def generate_orm(
    shape: tuple[int, int] = (512, 512),
    seed: int = 0,
    metallic_material_fraction: float = 0.35,
) -> ORMTexture:
    """Generate one synthetic procedural ORM texture.

    metallic_material_fraction: fraction of the surface treated as
    "metal-typed" region (drives how much of the map sits near 1.0 vs 0.0
    in the metallic channel — real assets are rarely uniformly metal or
    uniformly dielectric).
    """
    rng_seed = np.random.default_rng(seed)

    # --- Occlusion: low-frequency, right-skewed (mostly bright/unoccluded,
    #     occasional dark cavities). Fewer octaves -> broader features.
    ao_raw = fbm(shape, octaves=4, base_res=3, persistence=0.6, seed=seed)
    ao = _minmax_norm(ao_raw)
    ao = ao ** 0.6  # push mass toward the bright end (less occlusion, typical)

    # --- Roughness: mid-frequency, continuous, roughly unimodal around a
    #     material-typical value with local variation.
    rough_raw = fbm(shape, octaves=6, base_res=5, persistence=0.55, seed=seed + 1)
    roughness = _minmax_norm(rough_raw)
    # Gentle contrast shaping to avoid perfectly flat (uniform) distribution,
    # without collapsing to bimodal.
    roughness = _sigmoid((roughness - 0.5) * 2.0, k=1.5)
    roughness = _minmax_norm(roughness)

    # --- Metallic: sparse regions of "is metal" vs "is not metal", each
    #     roughly constant with soft, noisy blend boundaries -> strongly
    #     BIMODAL histogram near 0 and 1, which is the hard case for
    #     linear-domain half-bin relabeling.
    #
    # A raw fBm field is bell-shaped after min-max normalization (thin
    # tails near 0/1, most mass in the middle), so thresholding it with a
    # fixed-steepness sigmoid only saturates the pixels already near the
    # extreme tails and leaves most of the "metal" region stuck in the
    # transition band. Instead we work in PERCENTILE space: rank every
    # pixel, then apply a narrow sigmoid transition centered at the
    # material-fraction boundary. This guarantees two flat plateaus near
    # 0 and 1 (most of the metal region and most of the non-metal region
    # both sit far from the boundary in percentile terms) with a thin,
    # soft, anti-aliased-looking edge band -- matching how real metallic
    # masks actually look.
    region_field = fbm(shape, octaves=3, base_res=3, persistence=0.6, seed=seed + 2)
    ranks = np.argsort(np.argsort(region_field.ravel())).reshape(region_field.shape)
    percentile = ranks / (ranks.size - 1)  # in [0, 1], uniform by construction
    boundary = 1.0 - metallic_material_fraction
    edge_softness = 0.03  # fraction of percentile range over which the edge blends
    metallic = _sigmoid((percentile - boundary) / edge_softness, k=1.0)
    # Add a small amount of fine, low-amplitude texture-level noise on top,
    # so within a "metal" plateau values aren't bit-for-bit identical
    # (realistic: metallic maps still have micro-variation, e.g. dirt/wear).
    fine_noise = fbm(shape, octaves=5, base_res=8, persistence=0.5, seed=seed + 3)
    metallic = np.clip(metallic + 0.015 * fine_noise, 0.0, 1.0)

    return ORMTexture(occlusion=ao, roughness=roughness, metallic=metallic, seed=seed)


if __name__ == "__main__":
    tex = generate_orm(shape=(256, 256), seed=42)
    for name, ch in [("occlusion", tex.occlusion), ("roughness", tex.roughness), ("metallic", tex.metallic)]:
        print(f"{name:10s}  mean={ch.mean():.4f}  std={ch.std():.4f}  "
              f"min={ch.min():.4f}  max={ch.max():.4f}")
