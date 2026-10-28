"""Exp 24c — min-max host, gradient basis: deeper bit-loading reductions (per-octave k reduced by 1..2)."""
import sys; sys.argv = ['x']
from node_common import *
src = open('exp24_minmax_fix.py').read().split('out = {}')[0]; exec(src)
out = {}
for S, n in ((128, 3), (256, 2)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, "gradient"); octs = [i for i in range(len(r.off) - 1) if ksr[r.off[i]] > 0]; ooc = [i for i in range(len(o.off) - 1) if kso[o.off[i]] > 0]
    rows = []
    for dr in ((1, 1, 1), (1, 2, 2), (2, 2, 2), (1, 2, 1), (2, 1, 1), (2, 2, 1)):
        for do in (1, 2):
            kr = ksr.copy()
            for oc, d in zip(octs, dr): kr[r.off[oc]:r.off[oc + 1]] = np.maximum(0, kr[r.off[oc]:r.off[oc + 1]] - d)
            ko = kso.copy(); sl = slice(o.off[ooc[0]], o.off[ooc[-1] + 1]); ko[sl] = np.maximum(0, ko[sl] - do)
            br, bo = [], []
            for sd in range(n):
                H = host(S, "gradient", 2500 + sd, ks_r=kr, ks_o=ko); rgb = render_rgb(H, minmax=True)
                br.append(run(H["r"], rgb[:, :, 1], kr, H["ur"], H["br"], "A")[0]); bo.append(run(H["o"], rgb[:, :, 0], ko, H["uo"], H["bo"], "A")[0])
            row = dict(dk_rough=dr, dk_occ=do, bits=int(kr.sum() + ko.sum()), ber_rough=round(float(np.mean(br)), 4), ber_occ=round(float(np.mean(bo)), 4)); rows.append(row); print(S, row, flush=True)
    ok = [r_ for r_ in rows if r_["ber_rough"] <= .005 and r_["ber_occ"] <= .005]
    out[f"gradient{S}"] = dict(std_bits=int(raw), best=max(ok, key=lambda r_: r_["bits"]) if ok else None, rows=rows)
save("exp24c_minmax_gradient.json", out)
