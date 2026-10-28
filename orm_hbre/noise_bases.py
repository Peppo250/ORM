"""
noise_bases.py — additional linear noise bases for Generative Latent Coding.
Each builder returns a sparse (H*W, n_nodes*cols) matrix B with  field = B @ v, v ~ N(0,1) i.i.d.
GLC only needs linearity in the payload-carrying coefficients, so any of these can host it.

  gabor        sparse-convolution Gabor noise: jittered impulses, cos+sin kernels (2 unknowns/impulse)
  worley_cell  Worley/cellular "cell value" noise: hard Voronoi mosaic, one value per feature point
               (classic F1 distance field is NON-linear in the feature points; this is the linear variant)
  warped_value / warped_gradient
               domain-warped fBm: base lattice evaluated at coordinates displaced by a (key-derived,
               receiver-known) warp field.  Linear in the base lattice once the warp is fixed.
"""
from __future__ import annotations
import numpy as np, scipy.sparse as sp
from scipy.spatial import cKDTree
from .latent import _fade, _smooth


def _jittered_points(res, shape, seed):
    h, w = shape; rng = np.random.default_rng(seed)
    cy, cx = h / res, w / res
    gy, gx = np.meshgrid(np.arange(res), np.arange(res), indexing="ij")
    py = (gy + rng.random((res, res))) * cy; px = (gx + rng.random((res, res))) * cx
    return np.stack([py.ravel(), px.ravel()], 1), (cy + cx) / 2, rng


def _pix(shape):
    h, w = shape
    yy, xx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
    return np.stack([yy.ravel(), xx.ravel()], 1)


def build_gabor(shape, res, seed=0, sigma_cells=0.9, freq_cells=0.55):
    pts, c, rng = _jittered_points(res, shape, seed * 1000 + res)
    sig = sigma_cells * c; f = freq_cells / c; rad = 2.0 * sig
    th = rng.random(len(pts)) * np.pi
    P = _pix(shape)
    D = cKDTree(P).sparse_distance_matrix(cKDTree(pts), rad, output_type="coo_matrix")
    r, j = D.row, D.col
    dy, dx = P[r, 0] - pts[j, 0], P[r, 1] - pts[j, 1]
    env = np.exp(-np.pi * (dy * dy + dx * dx) / sig ** 2)
    ph = 2 * np.pi * f * (dx * np.cos(th[j]) + dy * np.sin(th[j]))
    n = len(pts)
    M = sp.csr_matrix((np.concatenate([env * np.cos(ph), env * np.sin(ph)]),
                       (np.concatenate([r, r]), np.concatenate([j, j + n]))),
                      shape=(shape[0] * shape[1], 2 * n))
    return M


def build_worley_cell(shape, res, seed=0):
    pts, c, rng = _jittered_points(res, shape, seed * 1000 + res)
    P = _pix(shape)
    _, idx = cKDTree(pts).query(P, k=1)
    npx = len(P)
    return sp.csr_matrix((np.ones(npx), (np.arange(npx), idx)), shape=(npx, len(pts)))


def make_warp(shape, seed, amp_px):
    """Smooth displacement fields (dy, dx) in pixels, from 2-octave Gaussian value noise."""
    from .procedural import fbm
    h, w = shape
    dy = fbm(shape, octaves=2, base_res=4, persistence=0.5, seed=seed)
    dx = fbm(shape, octaves=2, base_res=4, persistence=0.5, seed=seed + 7919)
    s = max(dy.std(), 1e-9)
    return amp_px * dy / s, amp_px * dx / (max(dx.std(), 1e-9))


def build_value_at(Y, X, res):
    """Value-noise basis at arbitrary (flattened) lattice coordinates Y,X in [0,res]."""
    Y = np.clip(Y, 0, res); X = np.clip(X, 0, res)
    y0 = np.minimum(np.floor(Y).astype(int), res - 1); x0 = np.minimum(np.floor(X).astype(int), res - 1)
    fy, fx = _smooth(Y - y0), _smooth(X - x0); n = res + 1
    rows = np.arange(len(Y)); R, C, V = [], [], []
    for b, wy in ((0, 1 - fy), (1, fy)):
        for a, wx in ((0, 1 - fx), (1, fx)):
            R.append(rows); C.append((y0 + b) * n + (x0 + a)); V.append(wy * wx)
    M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(Y), n * n))
    M.sum_duplicates(); return M


def build_gradient_at(Y, X, res):
    Y = np.clip(Y, 0, res); X = np.clip(X, 0, res)
    y0 = np.minimum(np.floor(Y).astype(int), res - 1); x0 = np.minimum(np.floor(X).astype(int), res - 1)
    fy, fx = Y - y0, X - x0; n = res + 1; nn = n * n; rows = np.arange(len(Y)); R, C, V = [], [], []
    for b in (0, 1):
        for a in (0, 1):
            wgt = (_fade(fy) if b else 1 - _fade(fy)) * (_fade(fx) if a else 1 - _fade(fx))
            node = (y0 + b) * n + (x0 + a)
            R += [rows, rows]; C += [node, node + nn]; V += [wgt * (fx - a), wgt * (fy - b)]
    M = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(Y), 2 * nn))
    M.sum_duplicates(); return M


def build_warped(shape, res, base, warp):
    h, w = shape; dy, dx = warp
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    Y = (yy + dy) / (h - 1) * res; X = (xx + dx) / (w - 1) * res
    f = build_value_at if base == "value" else build_gradient_at
    return f(Y.ravel(), X.ravel(), res)
