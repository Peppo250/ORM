"""Exp 13c — file-size side channel: can PNG size alone separate GLC stego from genuine covers?
Covers and stegos are built identically (same R/G generator path, real procedural metallic channel)."""
from glc_common import *
from sklearn.metrics import roc_auc_score
from exp13_steganalysis import cover_imgs
from orm_hbre.procedural import generate_orm
out = {}
for basis, S, N in (("value", 256, 120), ("gradient", 256, 120), ("gradient", 512, 40)):
    sc, ss = [], []
    mx = g.capacity(S, basis)["max_container_bytes"]
    for i in range(N):
        rng = np.random.default_rng(900 + i)
        a, b = cover_imgs(S, basis, rng); metal = generate_orm((S, S), seed=int(rng.integers(1 << 30))).as_rgb_uint8()[:, :, 2]
        sc.append(len(g._to_png(np.stack([a, b, metal], -1))))
        c = g.pack_container(rng.integers(0, 256, mx - 4, dtype=np.uint8).tobytes(), "", False); key = f"k{i}"
        ss.append(len(g._to_png(g._encode_attempt(c, key, g._master(key), 0, S, basis))))
    y = np.r_[np.zeros(N), np.ones(N)]; a_ = roc_auc_score(y, np.r_[sc, ss]); a_ = max(a_, 1 - a_)
    out[f"{basis}{S}"] = dict(cover_mean=float(np.mean(sc)), cover_std=float(np.std(sc)), stego_mean=float(np.mean(ss)), stego_std=float(np.std(ss)), auc=round(a_, 3))
    print(f"{basis} {S}: PNG bytes cover {np.mean(sc):.0f}±{np.std(sc):.0f}  stego {np.mean(ss):.0f}±{np.std(ss):.0f}   size-only corrected AUC {a_:.3f}", flush=True)
save("exp13c_png_size.json", out)
