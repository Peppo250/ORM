"""Exp 21 — how much of the ORM lattice survives channel perturbation, and where?  Node-error sigma per roughness octave under
JPEG / noise / resize / BC7 / BC1, for (a) the shipped fine-octave layout and (b) a 'robust' layout that puts payload in a
COARSE octave only (all other octaves key-derived and subtracted).  Gaussian capacity = sum 0.5*log2(1+1/sigma_e^2) per node."""
from node_common import *
from PIL import Image
from orm_hbre.compress import apply_compression
def jpeg(q):
    def f(x):
        b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q, subsampling=0); return np.array(Image.open(io.BytesIO(b.getvalue())))
    return f
def gauss(s): return lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, s, x.shape)), 0, 255).astype(np.uint8)
def rs(x):
    h = x.shape[0]; return np.array(Image.fromarray(x).resize((h // 2, h // 2), Image.BILINEAR).resize((h, h), Image.BILINEAR))
PERT = [("none", lambda x: x, .29), ("gauss 0.5", gauss(.5), .6), ("gauss 1", gauss(1), 1.0), ("gauss 2", gauss(2), 2.0),
        ("JPEG q98", jpeg(98), 1.0), ("JPEG q90", jpeg(90), 2.0), ("JPEG q75", jpeg(75), 3.0), ("resize 0.5", rs, 3.0),
        ("BC7 (sim)", lambda x: apply_compression(x, "BC7"), 1.5), ("BC1 (sim)", lambda x: apply_compression(x, "BC1"), 4.0)]
if __name__ != '__main__': raise SystemExit
out = {}
for basis, S, seeds in (("gradient", 128, 3), ("gradient", 256, 2)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); nr = len(r.off) - 1
    layouts = {"shipped": ksr.copy()}
    kr = np.zeros(r.n, int); kr[r.off[1]:r.off[2]] = 2; layouts["robust-coarse(octave1,k=2)"] = kr
    for lname, ks in layouts.items():
        for pn, fn, nz in PERT:
            res = []
            for sd in range(seeds):
                H = host(S, basis, 700 + sd, ks_r=ks, ks_o=np.zeros(o.n, int))
                rgb = fn(render_rgb(H)); ber, po = decode_channel(r, rgb[:, :, 1], ks, H["ur"], H["vr"], H["br"], noise=nz)
                res.append((ber, po))
            ber = float(np.mean([a for a, _ in res])); po = res[0][1]
            sig = {k: round(float(np.mean([x[1][k]["sigma_e"] for x in res])), 3) for k in po}
            cap = float(np.mean([gauss_cap(x[1]) for x in res]))
            out[f"{basis}{S}|{lname}|{pn}"] = dict(raw_ber=round(ber, 4), sigma_e=sig, gauss_cap_bits=round(cap), loaded_bits=int(ks.sum()))
            print(f"{basis}{S:4d} {lname:28s} {pn:10s} rawBER {ber:.4f}  sigma_e {sig}  Gauss-cap {cap:.0f} bits (loaded {int(ks.sum())})", flush=True)
save("exp21_robust_curve.json", out)
