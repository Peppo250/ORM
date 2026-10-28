"""Exp 27 — min-max-normalised host (tier 'mm'), full-capacity round trips through the public API."""
from glc_common import *
out = {}
for basis, S, N in (("gradient", 128, 12), ("value", 256, 8), ("gradient", 256, 6)):
    mx = g.capacity(S, basis, "mm")["max_container_bytes"]; ok = fail = 0; te, td = [], []
    for i in range(N):
        payload = rand_bytes(mx - 2, 8000 + i); key = f"mm-{basis}-{S}-{i}"; t = time.time()
        try: png = g.encode_png(payload, key, compress=False, size=S, basis=basis, tier="mm")
        except RuntimeError: fail += 1; continue
        te.append(time.time() - t); t = time.time(); ok += g.decode_payload(png, key, basis)[1] == payload; td.append(time.time() - t)
    out[f"{basis}{S}"] = dict(trials=N, ok=ok, encode_failed=fail, payload_bytes=mx - 2, std_payload_bytes=g.capacity(S, basis)["max_container_bytes"] - 2,
                              enc_s=round(float(np.mean(te)), 1), dec_s=round(float(np.mean(td)), 1)); print(basis, S, out[f"{basis}{S}"], flush=True)
save("exp27_minmax_e2e.json", out)
