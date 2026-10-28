"""Calibrate per-size / per-basis bit loading: measure node error sigma per payload octave (production carrier layout),
set k = floor(log2(1.25/(z*sigma))), validate raw BER over 2 seeds.  Prints a table to paste into glc._K_TABLE."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import orm_hbre.glc as g
from orm_hbre.latent import encode_lattice, decode_lattice
Z = float(os.environ.get("Z", 2.0)); out = {}
for spec in sys.argv[1:]:
    basis, S = spec.split(":"); S = int(S)
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); res = {}
    for c, kmap, tag in ((r, p["rough"]["k"], "rough"), (o, p["occ"]["k"], "occ")):
        pay = sorted(kmap); K = pay[0]; n = len(c.octs)
        rng = np.random.default_rng(1); v = rng.standard_normal(c.n); km = np.zeros(c.n, bool); km[:int(c.off[K])] = True
        t = time.time(); vh = c.estimate(c.to_u8(c.render(v)), known_mask=km, v_known=v); dt = time.time() - t
        sig = [float((vh - v)[c.off[oo]:c.off[oo + 1]].std()) for oo in pay]
        ks = [int(min(6, max(0, np.floor(np.log2(1.25 / (Z * s)))))) for s in sig]
        res[tag] = dict(octaves=pay, sigma=[round(s, 4) for s in sig], k=ks, solve_s=round(dt, 1))
    # validate
    ksr2 = np.zeros(r.n, int); kso2 = np.zeros(o.n, int)
    for oo, k in zip(res["rough"]["octaves"], res["rough"]["k"]): ksr2[r.off[oo]:r.off[oo + 1]] = k
    for oo, k in zip(res["occ"]["octaves"], res["occ"]["k"]): kso2[o.off[oo]:o.off[oo + 1]] = k
    bers = []
    for seed in (11, 12):
        rng = np.random.default_rng(seed); row = []
        for c, ks in ((r, ksr2), (o, kso2)):
            u = rng.random(c.n); bits = rng.integers(0, 2, int(ks.sum())); v = encode_lattice(bits, ks, u)
            vh = c.estimate(c.to_u8(c.render(v)), known_mask=(ks == 0), v_known=v)
            row.append(round(float(np.mean(bits != np.concatenate([b for _, b in decode_lattice(vh, ks, u)]))), 4))
        bers.append(row)
    res["raw_bits"] = int(ksr2.sum() + kso2.sum()); res["ber[rough,occ] per seed"] = bers
    out[spec] = res; print(spec, json.dumps(res), flush=True)
