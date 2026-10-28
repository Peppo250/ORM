"""
grf.py — Gaussian-random-field (spectral synthesis) host for Generative Latent Coding.

Field   y = IDCT( A(k) * c ),  c ~ N(0,1) i.i.d.,  A(k) = (1+|k|^2)^(-gamma/2)  (power-law spectrum)
The orthonormal 2-D DCT-II basis makes extraction a plain forward transform (no linear solve):
        c_hat = DCT(y_obs) / A(k).
Coefficients are grouped into radial bands (band = floor(log2(1+|k|))) so the same band/k-schedule
machinery as the lattice bases applies.  Clipped (0/255) pixels are re-filled iteratively.
"""
from __future__ import annotations
import numpy as np
from scipy.fft import dctn, idctn
from .latent import LatentChannel


class GRFChannel(LatentChannel):
    def __init__(self, name, shape, shaping, gamma=1.86, sigma_y=0.9, band_div=1.0):
        h, w = shape
        I, J = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        k = np.hypot(I, J).ravel()
        band = np.floor(np.log2(1 + k) * band_div).astype(int)
        order = np.argsort(band, kind="stable")
        A = (1 + k ** 2) ** (-gamma / 2)
        A *= sigma_y / np.sqrt((A ** 2).sum() / (h * w))
        self.name, self.shape, self.shaping, self.basis = name, shape, shaping, "grf"
        self.order, self.amp = order, A[order]
        cnt = np.bincount(band)
        self.sizes = [int(c) for c in cnt]; self.off = np.concatenate([[0], np.cumsum(cnt)]).astype(int)
        self.octs = [(b, 1.0) for b in range(len(cnt))]
        self.n = h * w; self.sigma_y = sigma_y; self.span = 3.0 * sigma_y; self.norm = 1.0

    def render(self, v):
        h, w = self.shape
        coef = np.zeros(self.n); coef[self.order] = self.amp * v
        y = idctn(coef.reshape(h, w), norm="ortho")
        return self.shape_fwd(self._x_of_y(y))

    def estimate(self, img_u8, known_mask=None, v_known=None, noise_sigma_u8=0.29, iters=6, **kw):
        h, w = self.shape
        q = img_u8.astype(np.float64)
        yobs = (self.shape_inv(q / 255.0) - 0.5) * 2 * self.span
        valid = (q > 0) & (q < 255) & (np.abs(yobs) < self.span * 0.98)
        known = np.zeros(self.n, bool) if known_mask is None else known_mask
        vk = np.zeros(self.n) if v_known is None else v_known
        yfill = np.where(valid, yobs, 0.0)
        c = np.zeros(self.n)
        for _ in range(iters):
            Y = dctn(yfill, norm="ortho").ravel()
            c = Y[self.order] / self.amp            # gather: band-ordered coefficient estimates
            c = np.where(known, vk, c)
            coef = np.zeros(self.n); coef[self.order] = self.amp * c
            ypred = idctn(coef.reshape(h, w), norm="ortho")
            yfill = np.where(valid, yobs, ypred)
        return c
