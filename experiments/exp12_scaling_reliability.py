"""Exp 12 — capacity scaling, storage overhead, timing, memory and reliability of GLC (value vs Perlin gradient)."""
from glc_common import *
cfgs = [("value", 128, 12), ("value", 256, 12), ("value", 512, 6), ("value", 1024, 2),
        ("gradient", 128, 12), ("gradient", 256, 12), ("gradient", 512, 4)]
if len(sys.argv) > 1: cfgs = [c for c in cfgs if f"{c[0]}{c[1]}" in sys.argv[1:]]
out = {}
for basis, S, N in cfgs:
    cap = g.capacity(S, basis); mx = cap["max_container_bytes"]
    if mx <= 0: print(basis, S, "no capacity"); continue
    rows = []
    for load in ((1.0, 0.5) if S <= 256 else (1.0,)):
        att, te, td, pl, okc = [], [], [], [], 0
        n = N if load == 1.0 else max(4, N // 3)
        for i in range(n):
            payload = rand_bytes(int(load * (mx - 2 - 2)), 100 + i)      # incompressible; container adds 2 B
            c = g.pack_container(payload, "", compress=False); key = f"k-{basis}-{S}-{i}"
            t = time.time(); png, a = full_attempts(c, key, S, basis); te.append(time.time() - t)
            if png is None: att.append(g.MAX_ATTEMPTS + 1); continue
            t = time.time(); _, d = g.decode_payload(png, key, basis); td.append(time.time() - t)
            okc += d == payload; att.append(a); pl.append(len(png))
        rows.append(dict(load=load, trials=n, success=int(okc), first_try=int(sum(a == 1 for a in att)),
                         attempts=att, enc_s=round(float(np.mean(te)), 1), dec_s=round(float(np.mean(td)) if td else -1, 1),
                         png_bytes=int(np.mean(pl)) if pl else -1, payload_bytes=int(load * (mx - 4))))
        r = rows[-1]
        print(f"{basis:8s} {S:5d}  load={load:.0%}  success {r['success']}/{n}  first-try {r['first_try']}/{n}  "
              f"attempts={att}  enc {r['enc_s']}s dec {r['dec_s']}s  PNG {r['png_bytes']} B for {r['payload_bytes']} B payload  RSS {rss_mb():.0f} MB", flush=True)
    out[f"{basis}{S}"] = dict(capacity=cap, rows=rows, rss_mb=round(rss_mb()))
    save(f"exp12_{'_'.join(sys.argv[1:]) or 'all'}.json", out)
