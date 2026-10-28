"""Exp 34 — latent sign-bit baseline vs calibrated GLC bit loading.
Sign-bit baseline: k=1 on EVERY lattice node of roughness and occlusion (no bit loading, no key-derived carriers).
Also: k=1 on the shipped payload octaves only (carriers kept, no bit loading) to separate the two effects.
Per layout: loaded bits, raw BER (lossless 8-bit and BC7-sim), and BSC-equivalent capacity bits*(1-h2(BER))."""
from node_common import *
from orm_hbre.compress import apply_compression
def h2(p): p = min(max(p, 1e-12), .5); return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))
SEEDS = int(os.environ.get("NSEED", 4)); CH = (("lossless", lambda x: x, .29), ("BC7 (sim)", lambda x: apply_compression(x, "BC7"), 1.5))
if __name__ != "__main__": raise SystemExit
out = {}; t0 = time.time()
for basis, S in (("gradient", 128), ("gradient", 256), ("value", 256)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    layouts = {"GLC calibrated (shipped)": (ksr, kso),
               "sign-bit, payload octaves only (carriers kept)": ((ksr > 0).astype(int), (kso > 0).astype(int)),
               "sign-bit, all nodes (no carriers)": (np.ones(r.n, int), np.ones(o.n, int))}
    for lname, (kr, ko) in layouts.items():
        for cn, fn, nz in CH:
            bers = []
            for sd in range(SEEDS):
                H = host(S, basis, 34000 + sd, ks_r=kr, ks_o=ko); x = fn(render_rgb(H))
                br, _ = decode_channel(r, x[:, :, 1], kr, H["ur"], H["vr"], H["br"], noise=nz)
                bo, _ = decode_channel(o, x[:, :, 0], ko, H["uo"], H["vo"], H["bo"], noise=nz)
                bers.append((kr.sum() * br + ko.sum() * bo) / (kr.sum() + ko.sum()))
            nb = int(kr.sum() + ko.sum()); ber = float(np.mean(bers))
            out[f"{basis}{S}|{lname}|{cn}"] = dict(loaded_bits=nb, raw_ber=round(ber, 4), bsc_capacity_bits=round(nb * (1 - h2(ber))))
            print(f"{basis}{S:4d} {lname:48s} {cn:10s} bits {nb:6d}  rawBER {ber:.4f}  BSC-cap {nb*(1-h2(ber)):8.0f}  ({time.time()-t0:.0f}s)", flush=True)
save("exp34_signbit_baseline.json", out); print(f"total {time.time()-t0:.0f}s")
