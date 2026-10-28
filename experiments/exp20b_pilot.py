"""Exp 20b — min-max generator with extra key-derived 'pilot' octaves (the coarsest payload octave set to k=0) to anchor the affine estimate."""
import sys
sys.argv = [sys.argv[0]]
from node_common import *
import importlib.util
spec = importlib.util.spec_from_file_location("e20", "exp20_minmax_theory.py"); src = open("exp20_minmax_theory.py").read().split('if __name__')[0]
ns = {}; exec(compile(src, "e20", "exec"), ns); decode_aff = ns["decode_aff"]
out = {}
for basis, S, n in (("gradient", 128, 6), ("gradient", 256, 3)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    pay_oct = [oc for oc in range(len(r.off) - 1) if ksr[r.off[oc]] > 0]
    for npil in (0, 1):
        ks = ksr.copy()
        for oc in pay_oct[:npil]: ks[r.off[oc]:r.off[oc + 1]] = 0
        b1, b2 = [], []
        for sd in range(n):
            H = host(S, basis, 1500 + sd, ks_r=ks); rgb = render_rgb(H, minmax=True)
            d = decode_aff(r, rgb[:, :, 1], ks, H["ur"], H["vr"], H["br"]); b1.append(d["1-pass"]); b2.append(d["2-pass"])
        out[f"{basis}{S}|pilot_octaves{npil}"] = dict(loaded_bits=int(ks.sum()), raw_ber_1pass=round(float(np.mean(b1)), 4), raw_ber_2pass=round(float(np.mean(b2)), 4), max_1pass=round(float(np.max(b1)), 4))
        print(basis, S, "pilot octaves", npil, out[f"{basis}{S}|pilot_octaves{npil}"], flush=True)
save("exp20b_pilot.json", out)
