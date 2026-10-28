"""Exp 25 — feature-based steganalysis (GBM/RF, corrected AUC) of v3 stego covers: standard tier (exact capacity) and robust tier,
full load, N=100+100 at 256 px.  Cover = genuine generator sample."""
from exp13_steganalysis import *
def stego(S, basis, rng, tier):
    mx = g.capacity(S, basis, tier)["max_container_bytes"]
    c = g.pack_container(rng.integers(0, 256, mx - 2, dtype=np.uint8).tobytes(), "", False)
    key = f"k{rng.integers(1<<30)}"; ident = int(rng.integers(0, 1 << 16)); rgb = g._encode_attempt(c, key, g._master(key), ident, S, basis, tier)
    return rgb[:, :, 0], rgb[:, :, 1], len(g._to_png(rgb))
out = {}
for S, basis, tier, N in ((256, "gradient", "std", 100), (256, "value", "std", 100), (256, "gradient", "robust", 100)):
    X, Y, sz = [], [], []; t = time.time()
    for i in range(2 * N):
        st = i % 2; rng = np.random.default_rng(60000 + i); Y.append(st)
        if st: a, b, n = stego(S, basis, rng, tier)
        else:
            a, b = cover_imgs(S, basis, rng); n = len(g._to_png(np.stack([a, b, np.zeros_like(a)], -1)))
        X.append(feats(a) + feats(b)); sz.append(n)
    r = auc_report(np.array(X), np.array(Y)); out[f"{basis}{S}|{tier}"] = r; print(f"{basis}{S} {tier}: N={N}+{N} {r} ({time.time()-t:.0f}s)", flush=True)
save("exp25_steganalysis_v3.json", out)
