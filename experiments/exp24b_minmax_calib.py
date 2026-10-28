"""Exp 24b — calibrate bit loading for a MIN-MAX-normalised host (affine from carriers).  Search per-octave k reductions (0/-1)
for the 3 payload roughness octaves and occlusion (0/-1); report raw BER and bits; pick max bits with BER <= 0.5% in both channels."""
import itertools, sys
sys.argv = ['x']
from node_common import *
src = open('exp24_minmax_fix.py').read().split('out = {}')[0]; exec(src)
def ber_ch(c, img, ks, u, bits):
    return run(c, img, ks, u, bits, "A")[0]
out = {}
for basis, S, n in (("gradient", 128, 3), ("gradient", 256, 2), ("value", 256, 2), ("value", 128, 3)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    octs_r = [i for i in range(len(r.off) - 1) if ksr[r.off[i]] > 0]; octs_o = [i for i in range(len(o.off) - 1) if kso[o.off[i]] > 0]
    best = None; table = []
    for dr in itertools.product((0, 1), repeat=len(octs_r)):
        kr = ksr.copy()
        for oc, d in zip(octs_r, dr): kr[r.off[oc]:r.off[oc + 1]] -= d
        if (kr[np.isin(np.arange(r.n), np.arange(r.n))] < 0).any(): continue
        for do in (0, 1):
            ko = kso.copy(); ko[o.off[octs_o[0]]:o.off[octs_o[-1] + 1]] = np.maximum(0, ko[o.off[octs_o[0]]:o.off[octs_o[-1] + 1]] - do) if octs_o else ko[o.off[0]:]
            br, bo = [], []
            for sd in range(n):
                H = host(S, basis, 2300 + sd, ks_r=kr, ks_o=ko); rgb = render_rgb(H, minmax=True)
                br.append(ber_ch(H["r"], rgb[:, :, 1], kr, H["ur"], H["br"])); bo.append(ber_ch(H["o"], rgb[:, :, 0], ko, H["uo"], H["bo"]) if ko.sum() else 0.0)
            bits = int(kr.sum() + ko.sum()); row = dict(dk_rough=dr, dk_occ=do, bits=bits, ber_rough=round(float(np.mean(br)), 4), ber_occ=round(float(np.mean(bo)), 4)); table.append(row)
            if row["ber_rough"] <= 0.005 and row["ber_occ"] <= 0.005 and (best is None or bits > best["bits"]): best = row
    out[f"{basis}{S}"] = dict(std_bits=int(raw), best=best, table=table); print(basis, S, "std bits", raw, "best min-max config:", best, flush=True)
save("exp24b_minmax_calib.json", out)
