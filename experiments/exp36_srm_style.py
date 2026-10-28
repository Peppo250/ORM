"""Exp 36 — SRM-style (reduced spatial rich model) steganalysis of GLC vs LSB-matching and S-UNIWARD, same covers/stego images as Exp 32
(256 px gradient, N covers + N stego per condition, payload = fraction of GLC std full capacity).
Features per channel (R,G): residual families 1st/2nd/3rd order (4 directions each, min and max over directions), SQUARE3x3, EDGE3x3
(4 orientations, min/max), SQUARE5x5 (KV); two quantisation steps c in {0.5, 1}; truncation T=2; 4-pixel horizontal+vertical
co-occurrence with sign symmetrisation (313 bins), sqrt-normalised.  10 residual items x 2 q x 313 = 6,260 dims per channel, 12,520 total.
This is a REDUCED SRM (6 of the 30+ SRM residual families, no per-direction 'spam' submodels, 2 quantisation steps): call it "SRM-style", not SRM.
Classifier: Kodovsky-style ensemble of L random-subspace shrinkage-FLD base learners, 5-fold CV out-of-fold scores.
Reported: corrected AUC = max(AUC, 1-AUC), bootstrap 95% CI, permutation p."""
from glc_common import *
import zlib
from multiprocessing import Pool
from scipy.signal import correlate2d
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from exp32_baseline_comparison import cover, CAP_BITS, corr_auc, boot_ci, perm_p
from orm_hbre import baselines as B
S, basis = 256, "gradient"; N = int(os.environ.get("NIMG", 300)); T = 2
CONDS = [("lsb_match", 0.25), ("suniward", 0.25), ("glc", 0.1), ("glc", 0.25), ("glc", 0.5), ("glc", 1.0)]
K = lambda a: np.array(a, float)
D = np.diag
FAM = {  # name -> list of kernels (min/max over the list), scale s_f = sum|k|/2
    "r1": [K([[0, 0, 0], [0, -1, 1], [0, 0, 0]]), K([[0, 0, 0], [0, -1, 0], [0, 1, 0]]), K([[-1, 0, 0], [0, 1, 0], [0, 0, 0]]), K([[0, 0, -1], [0, 1, 0], [0, 0, 0]])],
    "r2": [K([[0, 0, 0], [1, -2, 1], [0, 0, 0]]), K([[0, 1, 0], [0, -2, 0], [0, 1, 0]]), K([[1, 0, 0], [0, -2, 0], [0, 0, 1]]), K([[0, 0, 1], [0, -2, 0], [1, 0, 0]])],
    "r3": [K([[-1, 3, -3, 1]]), K([[-1], [3], [-3], [1]]), D([-1, 3, -3, 1]).astype(float), np.fliplr(D([-1, 3, -3, 1])).astype(float)],
    "sq3": [K([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]])],
    "e3": [np.rot90(K([[-1, 2, -1], [2, -4, 2], [0, 0, 0]]), r) for r in range(4)],
    "kv5": [K([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]])]}
CS = (0.5, 1.0)
_pw = 5 ** np.arange(3, -1, -1)
def _canon():
    idx = np.arange(625); digs = (idx[:, None] // _pw) % 5; neg = ((4 - digs) * _pw).sum(1); can = np.minimum(idx, neg); u, inv = np.unique(can, return_inverse=True); return inv, len(u)
CANON, NB_ = _canon()
def cooc(q):
    out = np.zeros(625)
    for a in (q, q.T):
        c = (a[:, :-3] * 125 + a[:, 1:-2] * 25 + a[:, 2:-1] * 5 + a[:, 3:]).ravel(); out += np.bincount(c, minlength=625)
    f = np.bincount(CANON, out, minlength=NB_); return np.sqrt(f / f.sum())
def srm(img):
    x = img.astype(np.float64); fe = []
    for name, ks in FAM.items():
        s = np.mean([np.abs(k).sum() for k in ks]) / 2
        R = [correlate2d(x, k, mode="same", boundary="symm")[4:-4, 4:-4] for k in ks]
        items = [np.minimum.reduce(R), np.maximum.reduce(R)] if len(R) > 1 else [R[0]]
        if name == "e3": items = [np.minimum.reduce(R), np.maximum.reduce(R)]
        for it in items:
            for c in CS:
                q = (np.clip(np.rint(it / (c * s)), -T, T) + T).astype(np.int64); fe.append(cooc(q))
    return np.concatenate(fe)
def srm_pair(chs): return np.concatenate([srm(c) for c in chs])
def stego(method, f, i):
    rng = np.random.default_rng(zlib.crc32(f"{method}|{int(f * 100)}|{i}".encode())); nb = int(f * CAP_BITS); chs = cover(i)
    if method == "lsb_match": return B.lsb_match(chs, nb, rng)[0]
    if method == "suniward": return B.suniward_embed(chs, nb, rng)
    mx = g.capacity(S, basis)["max_container_bytes"]; c = g.pack_container(rng.integers(0, 256, max(1, int(f * (mx - 2))), dtype=np.uint8).tobytes(), "", False)
    key = f"k{rng.integers(1 << 30)}"; rgb = g._encode_attempt(c, key, g._master(key), int(rng.integers(0, 1 << 16)), S, basis); return [rgb[:, :, 0], rgb[:, :, 1]]
def job(a):
    m, f, i = a; return srm_pair(cover(i) if m == "cover" else stego(m, f, i))
class FLDEns:
    def __init__(s, L=60, dsub=800, seed=0): s.L, s.dsub, s.seed = L, dsub, seed
    def fit(s, X, y):
        r = np.random.default_rng(s.seed); s.sc = StandardScaler().fit(X); Z = s.sc.transform(X); d = min(s.dsub, X.shape[1]); s.m = []
        for _ in range(s.L):
            sub = r.choice(X.shape[1], d, replace=False); s.m.append((sub, LDA(solver="lsqr", shrinkage="auto").fit(Z[:, sub], y)))
        return s
    def score(s, X): Z = s.sc.transform(X); return np.mean([m.decision_function(Z[:, sub]) for sub, m in s.m], 0)
def oof(X, y, seed=42):
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y): out[te] = FLDEns(seed=seed).fit(X[tr], y[tr]).score(X[te])
    return out
if __name__ == "__main__":
    t0 = time.time(); cache = os.path.join(TMP, f"exp36_feats_N{N}.npz")
    jobs = [("cover", 0.0, i) for i in range(N)] + [(m, f, i) for m, f in CONDS for i in range(N)]
    if os.path.exists(cache): Fall = np.load(cache)["F"]
    else:
        with Pool(int(os.environ.get("NPROC", 8))) as p: Fall = np.array(p.map(job, jobs, chunksize=4), dtype=np.float32)
        np.savez(cache, F=Fall)
    print(f"features {Fall.shape} {time.time()-t0:.0f}s", flush=True)
    Xc = Fall[:N]; out = {}; y = np.array([0] * N + [1] * N)
    for k, (m, f) in enumerate(CONDS):
        Xs = Fall[N * (1 + k): N * (2 + k)]; s = oof(np.vstack([Xc, Xs]), y)
        out[f"{m}|{f}"] = dict(auc=round(corr_auc(y, s), 3), ci95=boot_ci(y, s), p_perm=round(perm_p(y, s), 4), bits=int(f * CAP_BITS))
        print(f"{m:10s} load {f:4.2f}: {out[f'{m}|{f}']}  ({time.time()-t0:.0f}s)", flush=True)
    out["config"] = dict(N=N, size=S, basis=basis, dims=int(Fall.shape[1]), ensemble="60 shrinkage-FLD, 800-d random subspaces, 5-fold CV", T=T, c=list(CS))
    save("exp36_srm_style.json", out); print(f"total {time.time()-t0:.0f}s")
