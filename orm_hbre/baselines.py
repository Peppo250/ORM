"""baselines.py — reference steganographic embedders and a SPAM-style feature extractor for the comparison experiments.

lsb_replace / lsb_match : classic pixel-domain LSB replacement and +-1 LSB matching at random keyed positions.
suniward_embed          : S-UNIWARD (Holub, Fridrich, Denemark 2014) distortion + the standard *embedding simulator* (optimal-coding bound at
                          the given payload, ternary +-1).  No syndrome-trellis coder: this is how detectability of S-UNIWARD is evaluated in the literature.
spam_features           : SPAM-style second-order Markov features (T=3) of horizontal/vertical and diagonal residual triples (686 dims).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve


def lsb_replace(chs: list[np.ndarray], nbits: int, rng) -> tuple[list[np.ndarray], tuple]:
    flat = np.concatenate([c.ravel() for c in chs]).astype(np.int16); idx = rng.permutation(flat.size)[:nbits]; bits = rng.integers(0, 2, nbits)
    flat[idx] = (flat[idx] & ~1) | bits
    return _split(flat, chs), (idx, bits)


def lsb_match(chs, nbits, rng):
    flat = np.concatenate([c.ravel() for c in chs]).astype(np.int16); idx = rng.permutation(flat.size)[:nbits]; bits = rng.integers(0, 2, nbits)
    wrong = (flat[idx] & 1) != bits; step = rng.choice([-1, 1], nbits); v = flat[idx] + np.where(wrong, step, 0)
    v = np.where(v < 0, 1, np.where(v > 255, 254, v)); flat[idx] = v
    return _split(flat, chs), (idx, bits)


def _split(flat, chs):
    out, p = [], 0
    for c in chs:
        out.append(flat[p:p + c.size].reshape(c.shape).astype(np.uint8)); p += c.size
    return out


def _db8():
    import pywt
    w = pywt.Wavelet("db8"); return np.array(w.dec_lo), np.array(w.dec_hi)


def suniward_cost(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    lo, hi = _db8(); F = [np.outer(lo, hi), np.outer(hi, lo), np.outer(hi, hi)]; pad = 16
    xp = np.pad(x.astype(np.float64), pad, mode="symmetric"); rho = np.zeros_like(xp)
    for f in F:
        R = fftconvolve(xp, f, mode="same"); rho += fftconvolve(1.0 / (np.abs(R) + sigma), np.rot90(np.abs(f), 2), mode="same")
    return np.maximum(rho[pad:-pad, pad:-pad], 1e-10)


def _entropy_bits(lam, rp, rm):
    e1, e2 = np.exp(-lam * rp), np.exp(-lam * rm); z = 1 + e1 + e2; p1, p2, p0 = e1 / z, e2 / z, 1 / z
    h = lambda p: -p * np.log2(np.maximum(p, 1e-300)); return float((h(p1) + h(p2) + h(p0)).sum()), p1, p2


def suniward_embed(chs: list[np.ndarray], nbits: int, rng) -> list[np.ndarray]:
    """Simulated optimal ternary embedding of `nbits` bits over the union of all channels' pixels."""
    rhos = [suniward_cost(c) for c in chs]; rho = np.concatenate([r.ravel() for r in rhos]); x = np.concatenate([c.ravel() for c in chs]).astype(np.int16)
    rp = np.where(x == 255, 1e10, rho); rm = np.where(x == 0, 1e10, rho)
    lo, hi = 1e-4, 1e4
    for _ in range(60):
        lam = np.sqrt(lo * hi); h, _, _ = _entropy_bits(lam, rp, rm)
        if h > nbits: lo = lam
        else: hi = lam
    _, p1, p2 = _entropy_bits(np.sqrt(lo * hi), rp, rm); r = rng.random(x.size)
    y = x + np.where(r < p1, 1, 0) - np.where((r >= p1) & (r < p1 + p2), 1, 0)
    return _split(np.clip(y, 0, 255), chs)


def spam_features(img: np.ndarray, T: int = 3) -> np.ndarray:
    x = img.astype(np.int16); n = 2 * T + 1

    def trip(D):
        D = np.clip(D, -T, T) + T; a, b, c = D[:, :-2], D[:, 1:-1], D[:, 2:]
        return np.bincount((a * n * n + b * n + c).ravel(), minlength=n ** 3).astype(np.float64)
    def trip_diag(D):
        D = np.clip(D, -T, T) + T; a, b, c = D[:-2, :-2], D[1:-1, 1:-1], D[2:, 2:]
        return np.bincount((a * n * n + b * n + c).ravel(), minlength=n ** 3).astype(np.float64)
    h = trip(x[:, 1:] - x[:, :-1]); v = trip((x[1:, :] - x[:-1, :]).T)
    d1 = trip_diag(x[1:, 1:] - x[:-1, :-1]); xf = x[:, ::-1]; d2 = trip_diag(xf[1:, 1:] - xf[:-1, :-1])
    f1 = (h / h.sum() + v / v.sum()) / 2; f2 = (d1 / d1.sum() + d2 / d2.sum()) / 2
    return np.concatenate([f1, f2])
