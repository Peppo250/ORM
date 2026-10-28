"""
latent.py  —  Generative Latent Coding (GLC) for procedural ORM textures
=========================================================================
Prototype of the "payload IS the generator's randomness" idea.

A value-noise fBm channel is a LINEAR function of its lattice values v:
        y = sum_o a_o * B_o @ v_o                (B_o: sparse interpolation basis)
followed by a fixed, monotone, pointwise shaping (power / sigmoid).  The
lattice values of a normal texture are i.i.d. N(0,1).  GLC replaces them by

        v_j = Phi^-1( (m_j + u_j) / 2^k_j )

where m_j is a k_j-bit symbol of a *whitened* (keyed-stream-cipher) bitstream and
u_j ~ U[0,1) is a keyed dither.  Marginally v_j ~ N(0,1) exactly, so the texture
is a genuine sample of the generator distribution (no pixel is "modified").
The receiver inverts the shaping and solves a (heavily over-determined) sparse
ridge-regularised least-squares problem for v, then reads m_j back.

Generator contract: normalisation is FIXED (data independent) instead of min-max.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg
from scipy.special import ndtr, ndtri

# ---------------------------------------------------------------- basis ----
def _smooth(t):  # same ease curve as procedural._value_noise_2d
    return t * t * (3 - 2 * t)


def build_basis(shape, res: int) -> sp.csr_matrix:
    """Sparse (H*W, (res+1)^2) bilinear/smoothstep interpolation matrix."""
    h, w = shape
    ys, xs = np.linspace(0, res, h), np.linspace(0, res, w)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.clip(y0 + 1, 0, res), np.clip(x0 + 1, 0, res)
    fy, fx = _smooth(ys - y0), _smooth(xs - x0)
    n = res + 1
    rows = np.arange(h * w).reshape(h, w)
    R, V = [], []
    C = []
    for yy, wy in ((y0, 1 - fy), (y1, fy)):
        for xx, wx in ((x0, 1 - fx), (x1, fx)):
            C.append((yy[:, None] * n + xx[None, :]).ravel())
            V.append((wy[:, None] * wx[None, :]).ravel())
            R.append(rows.ravel())
    M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                      shape=(h * w, n * n))
    M.sum_duplicates()
    return M


def _fade(t):  # Perlin quintic fade
    return t * t * t * (t * (t * 6 - 15) + 10)


def build_basis_gradient(shape, res: int) -> sp.csr_matrix:
    """Perlin-style gradient noise basis: columns = [gx nodes | gy nodes] (2*(res+1)^2).
    Field = sum over 4 cell corners of  fade-weight * (g . offset).  Linear in g."""
    h, w = shape
    ys, xs = np.linspace(0, res, h), np.linspace(0, res, w)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y0, x0 = np.minimum(y0, res - 1), np.minimum(x0, res - 1)   # last pixel belongs to last cell (fx=1)
    fy, fx = ys - y0, xs - x0
    n = res + 1; nn = n * n
    rows = np.arange(h * w)
    R, C, V = [], [], []
    for b in (0, 1):
        for a in (0, 1):
            wy = _fade(fy) if b else 1 - _fade(fy)
            wx = _fade(fx) if a else 1 - _fade(fx)
            wgt = (wy[:, None] * wx[None, :]).ravel()
            dx = np.broadcast_to((fx - a)[None, :], (h, w)).ravel()
            dy = np.broadcast_to((fy - b)[:, None], (h, w)).ravel()
            node = ((y0 + b)[:, None] * n + (x0 + a)[None, :]).ravel()
            R += [rows, rows]; C += [node, node + nn]; V += [wgt * dx, wgt * dy]
    M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(h * w, 2 * nn))
    M.sum_duplicates()
    return M


def octave_specs(octaves, base_res, persistence, lacunarity=2.0):
    out, a, r = [], 1.0, base_res
    for _ in range(octaves):
        out.append((r, a)); a *= persistence; r = max(2, int(r * lacunarity))
    return out


# --------------------------------------------------------------- channels ----
class LatentChannel:
    """One fBm channel: lattice -> field -> shaped [0,1] -> 8-bit."""

    def __init__(self, name, shape, octs, shaping, basis="value", warp=None, minmax=False):
        self.name, self.shape, self.octs, self.shaping, self.basis = name, shape, octs, shaping, basis
        self.minmax = minmax      # data-dependent min-max normalisation (third-party generator contract)
        self.norm = sum(a for _, a in octs)
        Bs = [self._make_basis(shape, r, basis, warp) for r, _ in octs]
        self.sizes = [B.shape[1] for B in Bs]
        self.off = np.concatenate([[0], np.cumsum(self.sizes)])
        self.A = sp.hstack([a * B for B, (_, a) in zip(Bs, octs)]).tocsr()  # y = A v
        self.n = int(self.off[-1])
        # sigma of y for N(0,1) lattice (analytic: sum a^2 * mean(rowsumsq))
        sq = np.asarray(self.A.multiply(self.A).sum(axis=1)).ravel()
        self.sigma_y = float(np.sqrt(sq.mean()))
        self.span = 3.0 * self.sigma_y            # y in +-3 sigma -> x in [0,1]

    @staticmethod
    def _make_basis(shape, res, basis, warp):
        if basis == "value":    return build_basis(shape, res)
        if basis == "gradient": return build_basis_gradient(shape, res)
        from . import noise_bases as nb
        if basis == "gabor":       return nb.build_gabor(shape, res)
        if basis == "worley_cell": return nb.build_worley_cell(shape, res)
        if basis in ("warped_value", "warped_gradient"):
            return nb.build_warped(shape, res, basis.split("_")[1], warp)
        raise ValueError(basis)

    # --- shaping (fixed, data-independent) ---
    def _x_of_y(self, y):
        return np.clip(0.5 + y / (2 * self.span), 0.0, 1.0)

    def shape_fwd(self, x):
        if self.shaping == "power":               # occlusion
            return x ** 0.6
        s = 1 / (1 + np.exp(-3.0 * (x - 0.5)))    # roughness
        lo, hi = 1 / (1 + np.exp(1.5)), 1 / (1 + np.exp(-1.5))
        return np.clip((s - lo) / (hi - lo), 0, 1)

    def shape_inv(self, r):
        if self.shaping == "power":
            return np.clip(r, 1e-6, 1) ** (1 / 0.6)
        lo, hi = 1 / (1 + np.exp(1.5)), 1 / (1 + np.exp(-1.5))
        s = np.clip(r * (hi - lo) + lo, 1e-6, 1 - 1e-6)
        return 0.5 + np.log(s / (1 - s)) / 3.0

    def render(self, v) -> np.ndarray:
        y = self.A @ v
        if self.minmax:
            x = (y - y.min()) / (y.max() - y.min())
            return self.shape_fwd(x).reshape(self.shape)
        r = self.shape_fwd(self._x_of_y(y)).reshape(self.shape)
        return r

    def to_u8(self, r):
        return np.clip(np.round(r * 255), 0, 255).astype(np.uint8)

    # --- receiver: u8 image -> lattice estimate ---
    def estimate(self, img_u8, known_oct=0, v_known=None, noise_sigma_u8=0.29,
                 iters=400, A=None, known_mask=None):
        """Weighted ridge LS (= Gaussian MAP) for lattice nodes of octaves >= known_oct.
        Octaves < known_oct are KEY-DERIVED carrier nodes known to the receiver (v_known).
        Returns the estimate for the unknown nodes only (length n - off[known_oct])."""
        from scipy.sparse.linalg import splu, LinearOperator
        A = self.A if A is None else A
        if self.minmax:        # recover the affine map x = a*y + b from the key-derived carriers, re-express in the fixed contract
            km = known_mask if known_mask is not None else np.arange(self.n) < int(self.off[known_oct])
            q0 = img_u8.astype(float).ravel() / 255.0; x0 = self.shape_inv(q0); ok0 = (q0 > .01) & (q0 < .99)
            P = A[:, np.where(km)[0]] @ v_known[km]; a_, b_ = np.polyfit(P[ok0], x0[ok0], 1)
            xf = np.clip(0.5 + ((x0 - b_) / a_) / (2 * self.span), 0, 1)
            img_u8 = self.to_u8(self.shape_fwd(xf).reshape(self.shape))
        if known_mask is None:
            known_mask = np.zeros(self.n, bool); known_mask[:int(self.off[known_oct])] = True
        c0 = int(known_mask.sum())
        q = img_u8.astype(np.float64).ravel()
        x = self.shape_inv(q / 255.0)
        y = (x - 0.5) * 2 * self.span
        if known_mask.any():
            y = y - A[:, np.where(known_mask)[0]] @ v_known[known_mask]
        yfull = (self.shape_inv(q / 255.0) - 0.5) * 2 * self.span
        eps = 1e-3 * self.span
        yc = np.clip(yfull, -self.span + 2 * eps, self.span - 2 * eps)
        slope = (self.shape_fwd(self._x_of_y(yc + eps)) -
                 self.shape_fwd(self._x_of_y(yc - eps))) / (2 * eps)
        sig_y = (noise_sigma_u8 / 255.0) / np.maximum(np.abs(slope), 1e-4)
        valid = (q > 0) & (q < 255) & (np.abs(yfull) < self.span * 0.98)
        w = np.where(valid, 1.0 / sig_y ** 2, 0.0)
        unk = np.where(~known_mask)[0]
        Au = A[:, unk].tocsc()
        nu = Au.shape[1]
        M = (Au.T @ sp.diags(w) @ Au + sp.identity(nu)).tocsc()
        rhs = Au.T @ (w * y)
        lus = []
        octid = np.searchsorted(self.off, unk, side="right") - 1
        for o in np.unique(octid):
            sl = np.where(octid == o)[0]
            lus.append((sl, splu(M[sl][:, sl].tocsc())))
        def prec(z):
            out = np.empty_like(z)
            for sl, lu in lus:
                out[sl] = lu.solve(z[sl])
            return out
        P = LinearOperator((nu, nu), matvec=prec)
        v, _ = cg(M, rhs, M=P, maxiter=iters, rtol=1e-9)
        full = np.array(v_known, dtype=float, copy=True) if v_known is not None else np.zeros(self.n)
        full[unk] = v
        return full   # full-length vector: known nodes echoed, unknown estimated


# --------------------------------------------------------- symbol coding ----
def gray(m):  return m ^ (m >> 1)
def ungray(g):
    m = g.copy(); s = 1
    while (g >> s).any():
        m ^= (g >> s); s += 1
    return m


def encode_lattice(bits: np.ndarray, ks: np.ndarray, u: np.ndarray) -> np.ndarray:
    """bits: whitened bit array consumed k_j at a time. ks: bits per node (0 allowed).
    nodes with k=0 get a plain N(0,1) draw derived from u (public-dither-only)."""
    n = len(ks)
    v = np.empty(n)
    pos = 0
    for k in np.unique(ks):
        idx = np.where(ks == k)[0]
        if k == 0:
            v[idx] = ndtri(np.clip(u[idx], 1e-9, 1 - 1e-9)); continue
        chunk = bits[pos:pos + len(idx) * k].reshape(len(idx), k); pos += len(idx) * k
        m = chunk @ (1 << np.arange(k - 1, -1, -1))
        m = ungray(m.astype(np.int64))      # Gray labelling: neighbour cell error = 1 bit
        p = (m + u[idx]) / (1 << k)
        v[idx] = ndtri(np.clip(p, 1e-9, 1 - 1e-9))
    return v


def decode_lattice(v_hat: np.ndarray, ks: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = []
    for k in np.unique(ks):
        if k == 0: continue
        idx = np.where(ks == k)[0]
        t = ndtr(v_hat[idx]) * (1 << k) - u[idx]
        m = np.clip(np.round(t), 0, (1 << k) - 1).astype(np.int64)
        g = gray(m)
        bits = ((g[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.uint8)
        out.append((idx, bits.ravel()))
    return out
