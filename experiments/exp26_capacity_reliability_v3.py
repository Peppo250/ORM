"""Exp 26 — v3 (exact capacity, scrypt, random attempt ids): full-capacity round trips through the public API."""
from glc_common import *
cfgs = [("gradient", 128, 16), ("value", 128, 16), ("gradient", 256, 8), ("value", 256, 8), ("value", 512, 4), ("gradient", 512, 3)]
out = {}
for basis, S, N in cfgs:
    mx = g.capacity(S, basis)["max_container_bytes"]; ok = 0; te, td, pl = [], [], []; fail = 0
    for i in range(N):
        payload = rand_bytes(mx - 2, 5000 + i); key = f"v3rel-{basis}-{S}-{i}"
        t = time.time()
        try: png = g.encode_png(payload, key, compress=False, size=S, basis=basis)
        except RuntimeError: fail += 1; continue
        te.append(time.time() - t); t = time.time(); d = g.decode_payload(png, key, basis)[1]; td.append(time.time() - t); ok += d == payload; pl.append(len(png))
    out[f"{basis}{S}"] = dict(trials=N, ok=ok, encode_failed=fail, max_container_bytes=mx, payload_bytes=mx - 2, enc_s=round(float(np.mean(te)), 1) if te else -1,
                              dec_s=round(float(np.mean(td)), 1) if td else -1, png_bytes=int(np.mean(pl)) if pl else -1, rss_mb=round(rss_mb()))
    print(basis, S, out[f"{basis}{S}"], flush=True); save("exp26_capacity_reliability_v3.json", out)
