"""Exp 13d — generator-aware attack: the warden knows the public generator, estimates the lattice of every image
(no key, so no carriers known) and tests the node statistics of the payload octaves for any departure from N(0,1)."""
from glc_common import *
from scipy import stats
from scipy.special import ndtr
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from exp13_steganalysis import cover_imgs, stego_imgs

def node_feats(img, c, first_payload_oct):
    vh = c.estimate(img, known_mask=np.zeros(c.n, bool), v_known=np.zeros(c.n), noise_sigma_u8=0.29); f = []
    for o in range(first_payload_oct, len(c.octs)):
        v = vh[c.off[o]:c.off[o + 1]]; s = v.std()
        z = v / max(s, 1e-9); u = ndtr(z)
        f += [v.mean(), s, stats.skew(v), stats.kurtosis(v), float((np.abs(z) > 2).mean()), stats.kstest(z, "norm").statistic]
        f += list(np.histogram(u, bins=8, range=(0, 1))[0] / len(u))
        f += [float(np.mean(np.abs(np.diff(np.sort(u * 16 % 1.0))) < 1e-3))]      # dither/lattice-cell residue test
    return f
out = {}
for basis, S, N in (("value", 256, 100), ("gradient", 128, 100)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); K = min(p["rough"]["k"]); X, Y = [], []; t = time.time()
    for i in range(2 * N):
        st = i % 2; rng = np.random.default_rng(7000 + i); Y.append(st)
        a, b = (stego_imgs(S, basis, rng)[:2] if st else cover_imgs(S, basis, rng))
        X.append(node_feats(b, r, K))
    X, Y = np.array(X), np.array(Y)
    pr = cross_val_predict(GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42), X, Y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    a_ = roc_auc_score(Y, pr); a_ = max(a_, 1 - a_); out[f"{basis}{S}"] = round(a_, 3)
    print(f"lattice-estimation attack on {basis} {S}px (N={N}+{N}, payload octaves {K}..): corrected AUC {a_:.3f}  [{time.time()-t:.0f}s]", flush=True)
save("exp13d_lattice_attack.json", out)
