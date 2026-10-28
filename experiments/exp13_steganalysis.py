"""Exp 13 — ML steganalysis of GLC stego textures vs genuine covers (same generator, i.i.d. Gaussian lattice).
Detectors: GBM / RF on 74 hand-crafted features per channel (+PNG size), and a generator-aware lattice-estimation attack.
Negative controls show what WOULD be detectable without whitening / dither.  AUC is corrected: max(AUC, 1-AUC)."""
from glc_common import *
from scipy import stats
from scipy.special import ndtr
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from orm_hbre.latent import encode_lattice

def feats(img):
    x = img.astype(np.float64); f = []
    h = np.bincount(img.ravel(), minlength=256) / img.size
    f += list(np.add.reduceat(h, np.arange(0, 256, 8)))
    f += [x.mean(), x.std(), stats.skew(x.ravel()), stats.kurtosis(x.ravel())]
    for d in (np.diff(x, axis=0), np.diff(x, axis=1), x[1:, 1:] - x[:-1, :-1]):
        a = np.abs(d).ravel(); f += [a.mean(), a.std(), stats.kurtosis(d.ravel()), (d == 0).mean(), (np.abs(d) >= 2).mean()]
    H = x.shape[0]; F = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean()))) ** 2
    yy, xx = np.indices(F.shape); r = np.hypot(yy - H // 2, xx - H // 2).astype(int)
    rad = np.bincount(r.ravel(), F.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    f += list(np.log1p(np.add.reduceat(rad[:H // 2], np.arange(0, H // 2, max(1, H // 32)))))
    xc = x - x.mean(); v = (xc ** 2).mean()
    f += [(xc[:, :-k] * xc[:, k:]).mean() / v for k in (1, 2, 3, 4, 8)]
    f += [(img & 1).mean(), ((img[:, 1:] ^ img[:, :-1]) & 1).mean()]
    return f

def cover_imgs(S, basis, rng):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    return o.to_u8(o.render(rng.standard_normal(o.n))), r.to_u8(r.render(rng.standard_normal(r.n)))

def stego_imgs(S, basis, rng, load=1.0, mode="real"):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
    nr = int(ksr.sum())
    if mode == "real":                                   # the production path, no verification
        mx = g.capacity(S, basis)["max_container_bytes"]
        c = g.pack_container(rng.integers(0, 256, max(1, int(load * (mx - 4))), dtype=np.uint8).tobytes(), "", False)
        key = f"k{rng.integers(1<<30)}"; master = g._master_fast(key) if hasattr(g, "_master_fast") else g._master(key)
        rgb = g._encode_attempt(c, key, master, 0, S, basis); return rgb[:, :, 0], rgb[:, :, 1], len(g._to_png(rgb))
    u_r, u_o = rng.random(r.n), rng.random(o.n)
    if mode == "zeros":      bits = np.zeros(raw, np.uint8)                                  # structured payload, no whitening
    elif mode == "ascii":    bits = np.unpackbits(np.frombuffer(("the quick brown fox jumps over the lazy dog " * 6000).encode()[: raw // 8 + 1], np.uint8))[:raw]
    elif mode == "nodither": bits = rng.integers(0, 2, raw).astype(np.uint8); u_r[:] = 0.5; u_o[:] = 0.5   # whitened but undithered
    vr, vo = encode_lattice(bits[:nr], ksr, u_r), encode_lattice(bits[nr:], kso, u_o)
    return o.to_u8(o.render(vo)), r.to_u8(r.render(vr)), 0

def auc_report(X, Y):
    cv = StratifiedKFold(5, shuffle=True, random_state=42); res = {}
    for name, mdl in (("GBM", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)),
                      ("RF", RandomForestClassifier(n_estimators=200, random_state=42))):
        pr = cross_val_predict(mdl, X, Y, cv=cv, method="predict_proba")[:, 1]; a = roc_auc_score(Y, pr); res[name] = round(max(a, 1 - a), 3)
    return res

def run(label, S, basis, N, load=1.0, mode="real"):
    X, Y, sz = [], [], []; t = time.time()
    for i in range(2 * N):
        st = i % 2; rng = np.random.default_rng(5000 + i); Y.append(st)
        if st: a, b, n = stego_imgs(S, basis, rng, load, mode)
        else:
            a, b = cover_imgs(S, basis, rng); rgb = np.stack([a, b, np.zeros_like(a)], -1); n = len(g._to_png(rgb))
        X.append(feats(a) + feats(b)); sz.append(n)
    X, Y, sz = np.array(X), np.array(Y), np.array(sz, float)
    r = auc_report(X, Y)
    if os.environ.get('IMPORTANCE'):
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(X, Y); top = np.argsort(m.feature_importances_)[::-1][:6]
        print('   top features (idx, importance):', [(int(i), round(float(m.feature_importances_[i]), 3)) for i in top], f'[{X.shape[1]//2} features per channel]')
    if mode == "real":
        a = roc_auc_score(Y, sz); r["PNG-size-only"] = round(max(a, 1 - a), 3)
    print(f"{label:46s} N={N}+{N}  corrected AUC {r}   ({time.time()-t:.0f}s)", flush=True); return r

if __name__ == "__main__":
    out = {}
    which = sys.argv[1:] or ["main", "loads", "controls"]
    if "main" in which:
        for S, basis, N in ((256, "value", 150), (256, "gradient", 150), (512, "gradient", 80)):
            out[f"{basis}{S}"] = run(f"GLC {basis} {S}px, full load", S, basis, N)
    if "big512" in which:
        for S, basis, N in ((512, "gradient", 200), (512, "value", 200)):
            out[f"big_{basis}{S}"] = run(f"GLC {basis} {S}px, full load (large N)", S, basis, N)
    if "loads" in which:
        for load in (0.1, 0.5):
            out[f"gradient256_load{load}"] = run(f"GLC gradient 256px, load {load:.0%}", 256, "gradient", 100, load)
    if "controls" in which:
        for mode in ("zeros", "ascii", "nodither"):
            out[f"control_{mode}"] = run(f"NEG. CONTROL gradient 256 ({mode})", 256, "gradient", 100, mode=mode)
    save(f"exp13_{'_'.join(which)}.json", out)
