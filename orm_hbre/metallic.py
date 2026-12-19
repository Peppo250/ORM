"""metallic.py — controllable metallic (B) channel for GLC textures.

The metallic channel carries NO payload: the GLC decoder reads only occlusion (R) and roughness (G).  It can therefore be
restyled after encoding without affecting decoding.  With the default parameters, metallic_layer() reproduces the metallic
channel of procedural.generate_orm() exactly (tests/test_metallic.py).

Security note: by default GLC derives the metallic seed from the key and draws the parameters of the public generator.
A custom style (different coverage, octaves, …) is a different generator for this channel, so a warden who inspects the
metallic statistics can tell it is not the default; a fixed custom seed reused across textures makes them linkable.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict

import numpy as np
from PIL import Image

from .procedural import fbm, _sigmoid


@dataclass
class MetallicStyle:
    coverage: float = 0.35          # fraction of the surface that is metal
    edge_softness: float = 0.03     # width of the metal / non-metal transition (in percentile units)
    octaves: int = 3                # octaves of the region field
    scale: int = 3                  # base lattice resolution of the region field (larger = smaller patches)
    persistence: float = 0.6        # amplitude falloff per octave of the region field
    micro_noise: float = 0.015      # amplitude of fine surface variation inside the regions
    strength: float = 1.0           # value of fully metallic pixels (1.0 = white)
    seed: int | None = None         # None: a fresh random seed per texture

    def validate(self) -> "MetallicStyle":
        checks = [(0.0 <= self.coverage <= 1.0, "coverage must be 0-1"),
                  (0.001 <= self.edge_softness <= 0.5, "edge softness must be 0.001-0.5"),
                  (1 <= int(self.octaves) <= 8, "octaves must be 1-8"),
                  (2 <= int(self.scale) <= 32, "scale must be 2-32"),
                  (0.1 <= self.persistence <= 0.95, "persistence must be 0.1-0.95"),
                  (0.0 <= self.micro_noise <= 0.2, "micro noise must be 0-0.2"),
                  (0.0 <= self.strength <= 1.0, "strength must be 0-1"),
                  (self.seed is None or 0 <= int(self.seed) < 2 ** 32, "seed must be 0 - 4294967295")]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)
        return self

    def as_dict(self) -> dict:
        return asdict(self)


def metallic_layer(size: int, style: MetallicStyle, seed: int) -> np.ndarray:
    """Float metallic field in [0, 1], same construction as procedural.generate_orm (seed = generate_orm's seed)."""
    shape = (size, size)
    region = fbm(shape, octaves=int(style.octaves), base_res=int(style.scale), persistence=style.persistence, seed=seed + 2)
    ranks = np.argsort(np.argsort(region.ravel())).reshape(shape)
    percentile = ranks / (ranks.size - 1)
    m = _sigmoid((percentile - (1.0 - style.coverage)) / style.edge_softness, k=1.0)
    m = np.clip(m + style.micro_noise * fbm(shape, octaves=5, base_res=8, persistence=0.5, seed=seed + 3), 0.0, 1.0)
    return m * style.strength


def to_u8(m: np.ndarray) -> np.ndarray:
    return np.clip(np.round(m * 255.0), 0, 255).astype(np.uint8)


def restyle_png(png: bytes, style: MetallicStyle, seed: int | None = None) -> bytes:
    """Replace the metallic channel of a GLC texture (R and G, which carry the message, are untouched)."""
    style.validate()
    rgb = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    s = style.seed if style.seed is not None else seed
    if s is None:
        s = int(np.random.default_rng().integers(0, 2 ** 31))
    rgb[:, :, 2] = to_u8(metallic_layer(rgb.shape[0], style, int(s)))
    b = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(b, "PNG")
    return b.getvalue()
