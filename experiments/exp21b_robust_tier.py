"""Exp 21b — sizing a robust tier: payload in coarse roughness octaves 1..j with k bits/node, all other octaves key-derived.
Raw BER under BC7 / BC1 / JPEG q75 / resize-0.5 / gauss 2.  RS(255,207) corrects ~9% symbol errors, so raw bit BER <= ~1.5% is the usable region."""
from node_common import *
from PIL import Image
from orm_hbre.compress import apply_compression
def jpeg(q):
    def f(x):
        b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q, subsampling=0); return np.array(Image.open(io.BytesIO(b.getvalue())))
    return f
def rs(x):
    h = x.shape[0]; return np.array(Image.fromarray(x).resize((h // 2, h // 2), Image.BILINEAR).resize((h, h), Image.BILINEAR))
gauss2 = lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, 2, x.shape)), 0, 255).astype(np.uint8)
PERT = [("BC7", lambda x: apply_compression(x, "BC7"), 1.5), ("BC1", lambda x: apply_compression(x, "BC1"), 4.0), ("JPEG q75", jpeg(75), 3.0),
        ("resize 0.5", rs, 3.0), ("gauss 2", gauss2, 2.0)]
out = {}
for basis, S in (("gradient", 128), ("gradient", 256)):
    p, r, o, *_ = g._layout(S, basis)
    for octs in ((1,), (1, 2), (1, 2, 3)):
        for k in (1, 2, 3):
            ks = np.zeros(r.n, int)
            for oc in octs: ks[r.off[oc]:r.off[oc + 1]] = k
            row = {}
            for pn, fn, nz in PERT:
                H = host(S, basis, 900, ks_r=ks, ks_o=np.zeros(o.n, int)); rgb = fn(render_rgb(H))
                ber, _po = decode_channel(r, rgb[:, :, 1], ks, H["ur"], H["vr"], H["br"], noise=nz); row[pn] = round(ber, 4)
            out[f"{basis}{S}|octs{octs}|k{k}"] = dict(bits=int(ks.sum()), raw_ber=row)
            print(f"{basis}{S} octs{octs} k={k} bits={int(ks.sum()):5d}  " + "  ".join(f"{a}:{b:.4f}" for a, b in row.items()), flush=True)
save("exp21b_robust_tier.json", out)
