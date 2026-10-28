"""Exp 33 — robustness comparison table: raw BER (no ECC) after channel perturbation, 256 px gradient host, same attack list as Exp 23.
Rows: LSB-replacement and LSB-matching at GLC std full-capacity bit count (receiver knows the keyed positions), GLC std tier
(shipped calibrated layout, node-level raw BER over roughness+occlusion), GLC robust tier (coarse-octave layout, node-level raw BER).
End-to-end robust-tier OK/REJECT counts are copied from exp23_robust_e2e.json for the same attacks."""
from node_common import *
from PIL import Image
from orm_hbre import baselines as B
from orm_hbre.compress import apply_compression
from exp13_steganalysis import cover_imgs
def jpeg(q):
    def f(x):
        b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q, subsampling=0); return np.array(Image.open(io.BytesIO(b.getvalue())))
    return f
def gauss(s): return lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, s, x.shape)), 0, 255).astype(np.uint8)
def rsz(f):
    def r(x):
        h = x.shape[0]; return np.array(Image.fromarray(x).resize((int(h * f), int(h * f)), Image.BILINEAR).resize((h, h), Image.BILINEAR))
    return r
# (name, fn, decoder noise sigma in u8 units for the std-tier ridge solve; same values as Exp 21 where the attack overlaps)
ATT = [("none", lambda x: x, .29), ("BC7 (sim)", lambda x: apply_compression(x, "BC7"), 1.5), ("BC1 (sim)", lambda x: apply_compression(x, "BC1"), 4.0),
       ("JPEG q95", jpeg(95), 1.0), ("JPEG q90", jpeg(90), 2.0), ("JPEG q75", jpeg(75), 3.0), ("JPEG q50", jpeg(50), 4.0),
       ("Gaussian s=1", gauss(1), 1.0), ("Gaussian s=2", gauss(2), 2.0), ("Gaussian s=4", gauss(4), 4.0),
       ("resize 0.5x and back", rsz(.5), 3.0), ("resize 0.75x and back", rsz(.75), 2.0),
       ("LSB flip 10%", lambda x: x ^ (np.random.default_rng(3).random(x.shape) < .1).astype(np.uint8), .6)]
S, basis, N = 256, "gradient", int(os.environ.get("NIMG", 6))
if __name__ != "__main__": raise SystemExit
NB = g.capacity(S, basis)["max_container_bytes"] * 8; t0 = time.time()
e2e = json.load(open(os.path.join(RES, "exp23_robust_e2e.json")))["robust256"]
rows = {a: {} for a, _, _ in ATT}
# LSB baselines: embed into a genuine cover (R=occlusion, G=roughness, B=metal kept), attack the RGB image, read LSBs at known positions
for meth, fn_e in (("LSB-replace", B.lsb_replace), ("LSB-match", B.lsb_match)):
    acc = {a: [] for a, _, _ in ATT}
    for i in range(N):
        rng = np.random.default_rng(33000 + i); o, r = cover_imgs(S, basis, rng)
        (so, sr), (idx, bits) = fn_e([o, r], NB, rng); metal = np.full((S, S), 128, np.uint8)
        rgb = np.stack([so, sr, metal], -1)
        for a, fn, _ in ATT:
            x = fn(rgb); flat = np.concatenate([x[:, :, 0].ravel(), x[:, :, 1].ravel()]).astype(np.int16)
            acc[a].append(float(((flat[idx] & 1) != bits).mean()))
    for a in acc: rows[a][meth] = round(float(np.mean(acc[a])), 4)
    print(f"{meth} done ({time.time()-t0:.0f}s)", flush=True)
# GLC tiers, node-level raw BER over both payload channels
for tier in ("std", "robust"):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis, tier); acc = {a: [] for a, _, _ in ATT}
    for i in range(N):
        H = host(S, basis, 33500 + i, ks_r=ksr, ks_o=kso); rgb = render_rgb(H)
        for a, fn, nz in ATT:
            x = fn(rgb); nz_ = nz if tier == "std" else p["noise"]
            br, _ = decode_channel(r, x[:, :, 1], ksr, H["ur"], H["vr"], H["br"], noise=nz_)
            if kso.sum():
                bo, _ = decode_channel(o, x[:, :, 0], kso, H["uo"], H["vo"], H["bo"], noise=nz_); w = ksr.sum() / (ksr.sum() + kso.sum()); ber = w * br + (1 - w) * bo
            else: ber = br
            acc[a].append(float(ber))
    for a in acc: rows[a][f"GLC {tier}"] = round(float(np.mean(acc[a])), 4)
    print(f"GLC {tier} done, loaded bits {raw} ({time.time()-t0:.0f}s)", flush=True)
for a in rows:
    if a in e2e["results"]: rows[a]["GLC robust e2e (exp23)"] = e2e["results"][a]
print(f"{'attack':24s} {'LSB-replace':>12s} {'LSB-match':>10s} {'GLC std':>9s} {'GLC robust':>11s}  robust e2e")
for a, v in rows.items():
    print(f"{a:24s} {v['LSB-replace']:12.4f} {v['LSB-match']:10.4f} {v['GLC std']:9.4f} {v['GLC robust']:11.4f}  {v.get('GLC robust e2e (exp23)')}")
save("exp33_robustness_comparison.json", dict(rows=rows, config=dict(size=S, basis=basis, N=N, lsb_bits=NB,
     glc_std_loaded_bits=g._layout(S, basis)[5], glc_robust_loaded_bits=g._layout(S, basis, "robust")[5],
     robust_e2e_payload_bytes=e2e["payload_bytes"], note="raw BER, no ECC; 0.5 = no information")))
print(f"total {time.time()-t0:.0f}s")
