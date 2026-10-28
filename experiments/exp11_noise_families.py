"""Exp 11 — which noise family hosts GLC best?  256x256 roughness channel, 5 octaves (res 5..80),
3 finest octaves carry payload, coarser octaves are key-derived carriers.
Reports Gaussian capacity (from node error sigma), solve time and the largest uniform bit-loading
with raw BER <= 0.3% (worst of 2 seeds)."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from orm_hbre.latent import LatentChannel, octave_specs, encode_lattice, decode_lattice
from orm_hbre.noise_bases import make_warp
S = 256; NO = 5
FAMILIES = ["value", "gradient", "gabor", "worley_cell", "warped_value", "warped_gradient"]
res = {}
for fam in FAMILIES:
    t = time.time()
    warp = make_warp((S, S), seed=5, amp_px=0.04 * S) if fam.startswith("warped") else None
    c = LatentChannel("r", (S, S), octave_specs(NO, 5, 0.55), "sigmoid", fam, warp)
    tb = time.time() - t; K = NO - 3
    rng = np.random.default_rng(1); v = rng.standard_normal(c.n); img = c.to_u8(c.render(v))
    km = np.zeros(c.n, bool); km[:int(c.off[K])] = True
    t = time.time(); vh = c.estimate(img, known_mask=km, v_known=v, noise_sigma_u8=0.29); ts = time.time() - t
    gcap = 0; sig = []
    for o in range(K, NO):
        s = (vh - v)[c.off[o]:c.off[o + 1]].std(); sig.append(round(float(s), 3)); gcap += 0.5 * np.log2(1 + 1 / s ** 2) * c.sizes[o]
    best = None
    for k in (1, 2, 3, 4, 5):
        bers = []
        for seed in (1, 2):
            r = np.random.default_rng(seed); u = r.random(c.n); ks = np.zeros(c.n, int)
            for o in range(K, NO): ks[c.off[o]:c.off[o + 1]] = k
            bits = r.integers(0, 2, int(ks.sum())); vv = encode_lattice(bits, ks, u)
            im = c.to_u8(c.render(vv)); vh2 = c.estimate(im, known_mask=(ks == 0), v_known=vv, noise_sigma_u8=0.29)
            got = np.concatenate([b for _, b in decode_lattice(vh2, ks, u)]); bers.append(float(np.mean(bits != got)))
        if max(bers) <= 0.003: best = (k, int(ks.sum()), max(bers))
        else: break
    res[fam] = dict(nodes=c.n, build_s=round(tb, 1), solve_s=round(ts, 1), sigma_e=sig, gaussian_cap_bits=int(gcap),
                    best_uniform_k=best[0] if best else 0, payload_bits_at_ber03=best[1] if best else 0)
    print(f"{fam:16s} nodes={c.n:6d} solve={ts:5.1f}s sigma_e={sig} GaussCap={gcap/1000:6.1f}kb  "
          f"best k={best[0] if best else 0} -> {best[1] if best else 0} bits (BER {best[2]:.4f})" if best else f"{fam:16s} no k<=0.3% BER; sigma_e={sig}", flush=True)
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_glc", "exp11_noise_families.json"), "w"), indent=1)
