"""Exp 11b — does domain warping hurt GLC capacity, and how much warp is tolerable? (256², roughness)"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from orm_hbre.latent import LatentChannel, octave_specs, encode_lattice, decode_lattice
from orm_hbre.noise_bases import make_warp
S, NO = 256, 5; out = {}
for fam in ("warped_value", "warped_gradient"):
    for amp in (0.0, 0.005, 0.01, 0.02, 0.04):
        warp = make_warp((S, S), 5, amp * S) if amp > 0 else (np.zeros((S, S)), np.zeros((S, S)))
        c = LatentChannel("r", (S, S), octave_specs(NO, 5, 0.55), "sigmoid", fam, warp); K = NO - 3
        rng = np.random.default_rng(1); v = rng.standard_normal(c.n); img = c.to_u8(c.render(v))
        km = np.zeros(c.n, bool); km[:int(c.off[K])] = True
        t = time.time(); vh = c.estimate(img, known_mask=km, v_known=v); ts = time.time() - t
        g = sum(0.5 * np.log2(1 + 1 / max((vh - v)[c.off[o]:c.off[o + 1]].std(), 1e-4) ** 2) * c.sizes[o] for o in range(K, NO))
        best = 0
        for k in (1, 2, 3):
            r = np.random.default_rng(2); u = r.random(c.n); ks = np.zeros(c.n, int)
            for o in range(K, NO): ks[c.off[o]:c.off[o + 1]] = k
            bits = r.integers(0, 2, int(ks.sum())); vv = encode_lattice(bits, ks, u)
            vh2 = c.estimate(c.to_u8(c.render(vv)), known_mask=(ks == 0), v_known=vv)
            ber = float(np.mean(bits != np.concatenate([b for _, b in decode_lattice(vh2, ks, u)])))
            if ber <= 0.003: best = int(ks.sum())
            else: break
        out[f"{fam}@{amp}"] = dict(gaussian_cap_bits=int(g), solve_s=round(ts, 1), bits_at_ber03=best)
        print(f"{fam:16s} warp={amp:5.3f}*S  GaussCap={g/1000:6.1f} kb  bits@BER<=0.3%={best:6d}  solve={ts:.1f}s", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_glc", "exp11b_warp_strength.json"), "w"), indent=1)
