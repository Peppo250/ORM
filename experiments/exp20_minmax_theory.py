"""Exp 20 — (a) generator with data-dependent MIN-MAX normalisation: receiver estimates the affine map from the key-derived carrier
octaves (1-pass) and then refines it against the full decoded field (2-pass).  (b) capacity theory: loaded bits vs
Gaussian per-node sum vs total mutual-information bound 0.5*log2 det(I + Au^T W Au) (Au = unknown-node columns)."""
from node_common import *
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from orm_hbre.latent import LatentChannel

def affine_pre(c, img, ks, u, passes=1, vhat=None):
    v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u); km = ks == 0
    q = img.astype(float).ravel() / 255.0; x = c.shape_inv(q)
    ok = (q > 0.01) & (q < 0.99)
    P = c.A[:, np.where(km)[0]] @ v0[km] if vhat is None else c.A @ vhat
    a, b = np.polyfit(P[ok], x[ok], 1)
    y = (x - b) / a; xf = np.clip(0.5 + y / (2 * c.span), 0, 1)
    return c.to_u8(c.shape_fwd(xf).reshape(c.shape)), (a, b)

def decode_aff(c, img, ks, u, vt, bits, noise=0.29):
    res = {}
    pre, ab1 = affine_pre(c, img, ks, u)
    v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u)
    vh = c.estimate(pre, known_mask=(ks == 0), v_known=v0, noise_sigma_u8=noise)
    got = np.concatenate([b for _, b in decode_lattice(vh, ks, u)]); res["1-pass"] = float((got != bits).mean())
    pre2, ab2 = affine_pre(c, img, ks, u, vhat=vh)
    vh2 = c.estimate(pre2, known_mask=(ks == 0), v_known=v0, noise_sigma_u8=noise)
    got2 = np.concatenate([b for _, b in decode_lattice(vh2, ks, u)]); res["2-pass"] = float((got2 != bits).mean())
    res["a1"], res["a2"] = float(ab1[0]), float(ab2[0]); return res

if __name__ != "__main__": raise SystemExit
out = {"minmax": {}, "theory": {}}
for basis, S, n in (("gradient", 128, 6), ("gradient", 256, 3), ("value", 256, 3)):
    rows = {"fixed": [], "minmax-1pass": [], "minmax-2pass": []}
    for sd in range(n):
        H = host(S, basis, 1100 + sd)
        for mm in (False, True):
            rgb = render_rgb(H, minmax=mm)
            if not mm:
                b, _ = decode_channel(H["r"], rgb[:, :, 1], H["ksr"], H["ur"], H["vr"], H["br"]); rows["fixed"].append(b)
            else:
                d = decode_aff(H["r"], rgb[:, :, 1], H["ksr"], H["ur"], H["vr"], H["br"])
                rows["minmax-1pass"].append(d["1-pass"]); rows["minmax-2pass"].append(d["2-pass"])
    res = {k: dict(mean=round(float(np.mean(v)), 4), max=round(float(np.max(v)), 4)) for k, v in rows.items()}
    out["minmax"][f"{basis}{S}"] = dict(trials=n, raw_ber_roughness=res)
    print(f"{basis}{S} roughness raw BER (n={n}):", res, flush=True)

for basis, S in (("gradient", 128), ("gradient", 256), ("value", 256)):
    H = host(S, basis, 1300); rgb = render_rgb(H); row = {}
    for nm, c, ks, u, vt, bits, ch in (("roughness", H["r"], H["ksr"], H["ur"], H["vr"], H["br"], 1), ("occlusion", H["o"], H["kso"], H["uo"], H["vo"], H["bo"], 0)):
        ber, po = decode_channel(c, rgb[:, :, ch], ks, u, vt, bits)
        # information bound: weights as in estimate()
        q = rgb[:, :, ch].astype(float).ravel(); yfull = (c.shape_inv(q / 255.) - .5) * 2 * c.span
        eps = 1e-3 * c.span; yc = np.clip(yfull, -c.span + 2 * eps, c.span - 2 * eps)
        slope = (c.shape_fwd(c._x_of_y(yc + eps)) - c.shape_fwd(c._x_of_y(yc - eps))) / (2 * eps)
        sy = (0.29 / 255.) / np.maximum(np.abs(slope), 1e-4); valid = (q > 0) & (q < 255) & (np.abs(yfull) < c.span * .98)
        w = np.where(valid, 1 / sy ** 2, 0.0); unk = np.where(ks > 0)[0]  # payload nodes unknown; k=0 nodes are known carriers
        # treat every node with ks==0 as known (carriers), so unknown set = payload nodes
        Au = c.A[:, unk].tocsc(); Mm = (Au.T @ sp.diags(w) @ Au + sp.identity(len(unk))).tocsc()
        lu = splu(Mm); logdet = float(np.sum(np.log(np.abs(lu.U.diagonal()))))   # det(L)=1 up to permutation
        mi_bits = 0.5 * logdet / np.log(2)
        row[nm] = dict(loaded_bits=int(ks.sum()), gaussian_sum_bits=round(gauss_cap(po)), mi_bound_bits=round(mi_bits), raw_ber=round(ber, 4),
                       efficiency_loaded_over_mi=round(float(ks.sum()) / mi_bits, 3))
        print(f"{basis}{S} {nm:9s} loaded {int(ks.sum()):6d}  Gaussian-sum {gauss_cap(po):8.0f}  MI bound {mi_bits:8.0f}  rawBER {ber:.4f}  loaded/MI {ks.sum()/mi_bits:.2f}", flush=True)
    out["theory"][f"{basis}{S}"] = row
save("exp20_minmax_theory.json", out)
