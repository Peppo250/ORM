"""Exp 32 — matched-payload comparison of GLC against LSB-replacement, LSB-matching and S-UNIWARD (optimal-embedding simulator), 256 px, gradient host.
Payload = fraction f of GLC's full standard-tier capacity (44,424 bits = 0.339 bits/pixel-channel over R,G): f in {0.1, 0.25, 0.5, 1.0}.
Cover set shared (N covers); each condition has N stego images.  Detectors: GBM, RF, L2-logistic on hand-crafted(74)+SPAM(686) features per channel (R,G).
Per condition: corrected AUC (5-fold CV out-of-fold scores), bootstrap 95% CI, permutation p-value (H0: scores independent of labels).
Pairwise GLC-vs-baseline difference with bootstrap CI."""
from exp13_steganalysis import feats
from glc_common import *
from orm_hbre import baselines as B
from multiprocessing import Pool
import zlib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
S, basis = 256, "gradient"; N = int(os.environ.get("NIMG", 300)); LOADS = (0.1, 0.25, 0.5, 1.0); METHODS = ("lsb_replace", "lsb_match", "suniward", "glc")
CAP_BITS = g.capacity(S, basis)["max_container_bytes"] * 8
def fe(chs): return np.concatenate([np.concatenate([feats(c), B.spam_features(c)]) for c in chs])
def cover(i):
    from exp13_steganalysis import cover_imgs
    return list(cover_imgs(S, basis, np.random.default_rng(310000 + i)))
def make(args):
    method, f, i = args; rng = np.random.default_rng(zlib.crc32(f"{method}|{int(f * 100)}|{i}".encode())); nb = int(f * CAP_BITS)
    if method == "cover": return fe(cover(i))
    chs = cover(i)
    if method == "lsb_replace": out = B.lsb_replace(chs, nb, rng)[0]
    elif method == "lsb_match": out = B.lsb_match(chs, nb, rng)[0]
    elif method == "suniward": out = B.suniward_embed(chs, nb, rng)
    else:
        mx = g.capacity(S, basis)["max_container_bytes"]; c = g.pack_container(rng.integers(0, 256, max(1, int(f * (mx - 2))), dtype=np.uint8).tobytes(), "", False)
        key = f"k{rng.integers(1 << 30)}"; rgb = g._encode_attempt(c, key, g._master(key), int(rng.integers(0, 1 << 16)), S, basis); out = [rgb[:, :, 0], rgb[:, :, 1]]
    return fe(out)
def corr_auc(y, s): a = roc_auc_score(y, s); return max(a, 1 - a)
def detect(X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=42); res = {}
    for name, m in (("GBM", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)), ("RF", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)),
                    ("LR", make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)))):
        res[name] = cross_val_predict(m, X, y, cv=cv, method="predict_proba")[:, 1]
    return res
def boot_ci(y, s, B_=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(B_):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): v.append(corr_auc(y[i], s[i]))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
def perm_p(y, s, P=2000, seed=1):
    rng = np.random.default_rng(seed); obs = corr_auc(y, s); null = np.array([corr_auc(rng.permutation(y), s) for _ in range(P)])
    return float((1 + (null >= obs).sum()) / (P + 1))
if __name__ == "__main__":
    cache = os.path.join(TMP, f"exp32_feats_N{N}.npz"); t0 = time.time()
    if os.path.exists(cache): F = dict(np.load(cache, allow_pickle=True)["F"].item())
    else:
        jobs = [("cover", 0.0, i) for i in range(N)] + [(m, f, i) for m in METHODS for f in LOADS for i in range(N)]
        with Pool(int(os.environ.get("NPROC", 2))) as p: res = p.map(make, jobs, chunksize=8)
        F = {}
        for (m, f, i), v in zip(jobs, res): F.setdefault((m, f), []).append(v)
        F = {k: np.array(v) for k, v in F.items()}; np.savez(cache, F=np.array(F, dtype=object)); print(f"features {time.time()-t0:.0f}s", flush=True)
    Xc = F[("cover", 0.0)]; out = {}; scores = {}
    for m in METHODS:
        for f in LOADS:
            X = np.vstack([Xc, F[(m, f)]]); y = np.array([0] * N + [1] * N); det = detect(X, y); row = {}
            for dn, s in det.items():
                row[dn] = dict(auc=round(corr_auc(y, s), 3), ci95=boot_ci(y, s), p_perm=round(perm_p(y, s), 4))
            out[f"{m}|{f}"] = row; scores[f"{m}|{f}"] = {k: v.tolist() for k, v in det.items()}
            print(f"{m:12s} load {f:4.2f} ({int(f*CAP_BITS)} bits): " + "  ".join(f"{dn} {r['auc']:.3f} {r['ci95']} p={r['p_perm']}" for dn, r in row.items()), flush=True)
    # pairwise: GLC minus baseline, bootstrap (independent test sets)
    pw = {}; y = np.array([0] * N + [1] * N); rng = np.random.default_rng(5)
    for m in METHODS[:-1]:
        for f in LOADS:
            for dn in ("GBM", "RF", "LR"):
                sg, sb = np.array(scores[f"glc|{f}"][dn]), np.array(scores[f"{m}|{f}"][dn]); d = []
                for _ in range(1000):
                    i = rng.integers(0, 2 * N, 2 * N); j = rng.integers(0, 2 * N, 2 * N)
                    if y[i].min() == y[i].max() or y[j].min() == y[j].max(): continue
                    d.append(corr_auc(y[j], sb[j]) - corr_auc(y[i], sg[i]))
                pw[f"{m}-glc|{f}|{dn}"] = dict(mean_diff=round(float(np.mean(d)), 3), ci95=[round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)], p_one_sided=round(float((np.array(d) <= 0).mean()), 4))
    out["pairwise_baseline_minus_glc_AUC"] = pw; out["config"] = dict(N=N, cap_bits=CAP_BITS, loads=LOADS, size=S, basis=basis)
    save("exp32_baseline_comparison.json", out); np.savez_compressed("results_glc/exp32_scores.npz", **{k.replace("|", "_") + "_" + d: np.array(v) for k, dd in scores.items() for d, v in dd.items()}); print(f"total {time.time()-t0:.0f}s")
