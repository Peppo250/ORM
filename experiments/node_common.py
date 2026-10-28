"""Lattice-level harness: encode random whitened bits into the production layout, perturb, decode, report per-octave node error."""
from glc_common import *
from orm_hbre.latent import encode_lattice, decode_lattice
from orm_hbre.procedural import generate_orm

def host(S, basis, seed, ks_r=None, ks_o=None, minmax=False):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    ksr = ksr if ks_r is None else ks_r; kso = kso if ks_o is None else ks_o
    rng = np.random.default_rng(seed)
    br = rng.integers(0, 2, int(ksr.sum())).astype(np.uint8); bo = rng.integers(0, 2, int(kso.sum())).astype(np.uint8)
    ur, uo = rng.random(r.n), rng.random(o.n)
    vr, vo = encode_lattice(br, ksr, ur), encode_lattice(bo, kso, uo)
    metal = generate_orm((S, S), seed=seed).as_rgb_uint8()[:, :, 2]
    return dict(p=p, r=r, o=o, ksr=ksr, kso=kso, br=br, bo=bo, ur=ur, uo=uo, vr=vr, vo=vo, metal=metal)

def render_rgb(H, minmax=False):
    if not minmax:
        return np.stack([H["o"].to_u8(H["o"].render(H["vo"])), H["r"].to_u8(H["r"].render(H["vr"])), H["metal"]], -1)
    imgs = []
    for c, v in ((H["o"], H["vo"]), (H["r"], H["vr"])):
        y = c.A @ v; x = (y - y.min()) / (y.max() - y.min()); imgs.append(c.to_u8(c.shape_fwd(x).reshape(c.shape)))
    return np.stack([imgs[0], imgs[1], H["metal"]], -1)

def decode_channel(c, img, ks, u, v_true, bits, noise=0.29, pre=None):
    v0 = encode_lattice(np.zeros(int(ks.sum()), np.uint8), ks, u)
    vh = c.estimate(img if pre is None else pre, known_mask=(ks == 0), v_known=v0, noise_sigma_u8=noise)
    got = np.concatenate([b for _, b in decode_lattice(vh, ks, u)])
    pay = ks > 0; err = (vh - v_true)
    per_oct = {}
    for oi in range(len(c.off) - 1):
        m = np.zeros(c.n, bool); m[c.off[oi]:c.off[oi + 1]] = True; m &= pay
        if m.any(): per_oct[oi] = dict(k=int(ks[m][0]), sigma_e=float(err[m].std()), nodes=int(m.sum()))
    ber = float((got != bits).mean()) if len(bits) else 0.0
    return ber, per_oct

def gauss_cap(per_oct):  # bits per node (Gaussian channel) summed
    return float(sum(d["nodes"] * 0.5 * np.log2(1 + 1 / max(d["sigma_e"], 1e-6) ** 2) for d in per_oct.values()))
