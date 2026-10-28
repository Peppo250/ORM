"""Exp 32b — sanity check of the S-UNIWARD embedding simulator (why is it fully detected at >=25% load in Exp 32?).
Hypothesis A (simulator flaw): costs are not adaptive / change rate is wrong.  Hypothesis B (cover simplicity): the procedural
covers are so smooth that any +-1 change is visible in the SPAM residual statistics.
Tests at 256 px gradient, load f of GLC std capacity, N covers per class, L2-logistic on hand-crafted+SPAM features (5-fold CV):
 1. change rate of the simulator vs the ternary entropy bound and vs LSB-matching at the same payload;
 2. cost/texture correlation: mean |high-pass residual| at changed vs unchanged pixels (adaptive => changes in textured areas);
 3. detectability of S-UNIWARD vs NON-adaptive +-1 at the SAME change rate (adaptive should be <= non-adaptive);
 4. the same two on noisy covers (cover + N(0, 2^2), rounded) - a natural-image-like noise floor."""
from exp32_baseline_comparison import fe, cover, corr_auc, CAP_BITS
from glc_common import *
from orm_hbre import baselines as B
from multiprocessing import Pool
from scipy.signal import convolve2d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
N = int(os.environ.get("NIMG", 150)); LOADS = (0.1, 0.25)
KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], float) / 4
def noisy(chs, i): r = np.random.default_rng(320000 + i); return [np.clip(np.rint(c + r.normal(0, 2, c.shape)), 0, 255).astype(np.uint8) for c in chs]
def job(args):
    host_kind, f, i = args; chs = cover(i); chs = noisy(chs, i) if host_kind == "noisy" else chs; rng = np.random.default_rng(321000 + i * 7 + int(f * 100))
    nb = int(f * CAP_BITS); st = B.suniward_embed(chs, nb, rng)
    x = np.concatenate([c.ravel() for c in chs]).astype(int); y = np.concatenate([c.ravel() for c in st]).astype(int); ch = x != y; rate = float(ch.mean())
    res = np.concatenate([np.abs(convolve2d(c.astype(float), KB, mode="same", boundary="symm")).ravel() for c in chs])
    # non-adaptive control: +-1 at uniformly random positions with the same number of changes
    flat = x.copy(); idx = rng.permutation(flat.size)[:int(ch.sum())]; s = rng.choice([-1, 1], idx.size); v = flat[idx] + s
    flat[idx] = np.where(v < 0, 1, np.where(v > 255, 254, v)); na = B._split(flat, chs)
    lm = B.lsb_match(chs, nb, rng)[0]; lm_rate = float((np.concatenate([c.ravel() for c in lm]).astype(int) != x).mean())
    return dict(cover=fe(chs), suni=fe(st), nonadapt=fe(na), rate=rate, lm_rate=lm_rate,
                res_changed=float(res[ch].mean()) if ch.any() else 0., res_all=float(res.mean()), zero_diff=float(np.mean([(np.diff(c.astype(int), axis=1) == 0).mean() for c in chs])))
def auc_lr(Xc, Xs):
    X = np.vstack([Xc, Xs]); y = np.r_[np.zeros(len(Xc)), np.ones(len(Xs))]
    s = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    return round(corr_auc(y, s), 3)
if __name__ == "__main__":
    t0 = time.time(); out = {}
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for hk in ("clean", "noisy"):
            for f in LOADS:
                R = p.map(job, [(hk, f, i) for i in range(N)], chunksize=4); A = lambda k: np.array([r[k] for r in R])
                nb = int(f * CAP_BITS); npx = 2 * 256 * 256; a = nb / npx   # bits per pixel-channel
                row = dict(payload_bits=nb, bpc=round(a, 4), change_rate=round(float(A("rate").mean()), 4), lsb_match_change_rate=round(float(A("lm_rate").mean()), 4),
                           residual_at_changed=round(float(A("res_changed").mean()), 3), residual_mean=round(float(A("res_all").mean()), 3),
                           cover_zero_hdiff_frac=round(float(A("zero_diff").mean()), 3),
                           auc_LR_suniward=auc_lr(np.array(A("cover").tolist()), np.array(A("suni").tolist())),
                           auc_LR_nonadaptive_same_rate=auc_lr(np.array(A("cover").tolist()), np.array(A("nonadapt").tolist())))
                out[f"{hk}|{f}"] = row; print(hk, f, row, f"({time.time()-t0:.0f}s)", flush=True)
    out["config"] = dict(N=N, cap_bits=CAP_BITS, detector="L2-logistic C=0.05 on hand-crafted(74)+SPAM(686) per channel, 5-fold CV",
                         noisy_host="cover + N(0,2^2), rounded; cover and stego both derived from the noisy cover")
    save("exp32b_suniward_sanity.json", out); print(f"total {time.time()-t0:.0f}s")
