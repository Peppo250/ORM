"""Exp 18 — matched-payload baselines against the SAME detectors (GBM/RF on hand-crafted features, 5-fold CV, corrected AUC).
Cover = genuine generator sample (same procedural host).  Embedders at the same bit count as GLC's full-capacity payload (and 10%):
LSB-replacement and LSB-matching (+-1) into the R,G channels at random positions.  GLC rows reproduce Exp 13 for side-by-side."""
from exp13_steganalysis import *
def lsb(a, b, nbits, rng, matching):
    flat = np.concatenate([a.ravel(), b.ravel()]).astype(np.int16); idx = rng.permutation(flat.size)[:nbits]; bit = rng.integers(0, 2, nbits)
    if not matching: flat[idx] = (flat[idx] & ~1) | bit
    else:
        wrong = (flat[idx] & 1) != bit; step = rng.choice([-1, 1], nbits); v = flat[idx] + np.where(wrong, step, 0)
        v = np.where((v < 0), 1, np.where(v > 255, 254, v)); flat[idx] = v
    flat = flat.astype(np.uint8); return flat[:a.size].reshape(a.shape), flat[a.size:].reshape(b.shape)
def run_b(label, S, basis, N, frac, matching):
    X, Y = [], []; nbits = int(frac * g.capacity(S, basis)["max_container_bytes"] * 8); t = time.time()
    for i in range(2 * N):
        st = i % 2; rng = np.random.default_rng(40000 + i); a, b = cover_imgs(S, basis, rng)
        if st: a, b = lsb(a, b, nbits, rng, matching)
        X.append(feats(a) + feats(b)); Y.append(st)
    r = auc_report(np.array(X), np.array(Y)); print(f"{label:52s} bits={nbits:6d} N={N}+{N} {r} ({time.time()-t:.0f}s)", flush=True); return dict(bits=nbits, **r)
out = {}
for S, basis, N in ((256, "gradient", 150), (256, "value", 150)):
    for frac in (1.0, 0.1):
        for matching in (False, True):
            nm = "LSB-matching" if matching else "LSB-replace"
            out[f"{basis}{S}|{nm}|load{frac}"] = run_b(f"{nm} {basis}{S} load {frac:.0%}", S, basis, N, frac, matching)
save("exp18_baselines.json", out)
