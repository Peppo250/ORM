"""Exp 24 — min-max-normalised generator: self-calibrating affine estimation.  x_obs = a*y + b with (a,b) unknown (a = 1/(ymax-ymin)).
 (A) carrier regression only (Exp 20)           (B) + variance matching: std of estimated unknown nodes must be 1 (N(0,1) prior)
 (C) + extreme matching: decoded field min/max must map to x=0/1 (min-max definition)   (D) B then C
Raw BER of the roughness channel; fixed-normalisation baseline for reference."""
from node_common import *
def pre_from(c, q, a, b):
    x = c.shape_inv(q); y = (x - b) / a; xf = np.clip(0.5 + y / (2 * c.span), 0, 1); return c.to_u8(c.shape_fwd(xf).reshape(c.shape))
def est(c, pre, ks, v0, noise=0.29): return c.estimate(pre, known_mask=(ks == 0), v_known=v0, noise_sigma_u8=noise)
def run(c, img, ks, u, bits, mode, iters=3):
    v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u); km = ks == 0
    q = img.astype(float).ravel() / 255.0; x = c.shape_inv(q); ok = (q > .01) & (q < .99)
    P = c.A[:, np.where(km)[0]] @ v0[km]; a, b = np.polyfit(P[ok], x[ok], 1)
    vh = est(c, pre_from(c, q, a, b), ks, v0)
    for _ in range(iters if mode != "A" else 0):
        if mode in ("B", "D"):
            s = float(vh[~km].std()); a *= s; vh = est(c, pre_from(c, q, a, b), ks, v0)
        if mode in ("C", "D"):
            yh = c.A @ vh; lo, hi = np.percentile(yh, 0.01), np.percentile(yh, 99.99)    # robust extremes
            a_new = 1.0 / (hi - lo); b_new = -lo / (hi - lo); a, b = a_new, b_new; vh = est(c, pre_from(c, q, a, b), ks, v0)
    got = np.concatenate([bb for _, bb in decode_lattice(vh, ks, u)]); return float((got != bits).mean()), a
out = {}
for basis, S, n in (("gradient", 128, 6), ("gradient", 256, 4), ("value", 256, 4)):
    rows = {m: [] for m in ("fixed", "A", "B", "C", "D")}
    for sd in range(n):
        H = host(S, basis, 2100 + sd); r = H["r"]
        rgb = render_rgb(H); rows["fixed"].append(decode_channel(r, rgb[:, :, 1], H["ksr"], H["ur"], H["vr"], H["br"])[0])
        rgb = render_rgb(H, minmax=True)
        for m in "ABCD": rows[m].append(run(r, rgb[:, :, 1], H["ksr"], H["ur"], H["br"], m)[0])
    res = {k: dict(mean=round(float(np.mean(v)), 4), max=round(float(np.max(v)), 4)) for k, v in rows.items()}
    out[f"{basis}{S}"] = dict(trials=n, raw_ber=res); print(f"{basis}{S} (n={n}):", {k: v["mean"] for k, v in res.items()}, flush=True)
save("exp24_minmax_fix.json", out)
