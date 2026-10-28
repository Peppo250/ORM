"""Exp 30 — real packed ORM textures (Khronos glTF-Sample-Assets: FlightHelmet x5 'OcclusionRoughMetal', DamagedHelmet metalRoughness).
256x256 crops (native resolution) of the R (occlusion) and G (roughness) channels vs GLC honest covers / GLC stego.  Leave-one-texture-out
(group) cross-validation so crops of one texture never appear in both train and test.  Corrected AUC, GBM."""
from exp13_steganalysis import feats, cover_imgs
from glc_common import *
from PIL import Image
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
Image.MAX_IMAGE_PIXELS = None
D = "/home/claude/real_orm"; files = sorted(f for f in os.listdir(D) if f.endswith((".png", ".jpg")))
rng = np.random.default_rng(0); R, G_ = [], []; grp = []
for gi, f in enumerate(files):
    im = np.array(Image.open(os.path.join(D, f)).convert("RGB")); H = im.shape[0]
    for _ in range(30):
        y, x = rng.integers(0, H - 256, 2); c = im[y:y + 256, x:x + 256]; R.append(feats(c[:, :, 0]) + feats(c[:, :, 1])); grp.append(gi)
Xr = np.array(R); grp = np.array(grp)
def synth(kind, n, seed0):
    X = []
    for i in range(n):
        if kind == "stego":
            r = np.random.default_rng(seed0 + i); mx = g.capacity(256, "gradient")["max_container_bytes"]; c = g.pack_container(r.integers(0, 256, mx - 2, dtype=np.uint8).tobytes(), "", False)
            k = f"a{i}"; rgb = g._encode_attempt(c, k, g._master(k), int(r.integers(0, 1 << 16)), 256, "gradient"); a, b = rgb[:, :, 0], rgb[:, :, 1]
        else: a, b = cover_imgs(256, kind, np.random.default_rng(seed0 + i))
        X.append(feats(a) + feats(b))
    return np.array(X)
out = {"textures": files}
for name, Xs in (("GLC gradient honest cover", synth("gradient", 150, 1000)), ("GLC value honest cover", synth("value", 150, 2000)), ("GLC gradient stego", synth("stego", 150, 3000))):
    aucs = []; yt, ps = [], []
    for gi in range(len(files)):
        te = grp == gi; Xtr = np.vstack([Xr[~te], Xs]); ytr = np.r_[np.zeros((~te).sum()), np.ones(len(Xs))]
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(Xtr, ytr)
        # test: held-out real crops (label 0) vs held-out synthetic fold of equal size taken from the same Xs split
        Xs_te = Xs[np.arange(len(Xs)) % len(files) == gi]; Xte = np.vstack([Xr[te], Xs_te]); yte = np.r_[np.zeros(te.sum()), np.ones(len(Xs_te))]
        # (Xs_te was also in training; so re-fit excluding it)
        keep = np.arange(len(Xs)) % len(files) != gi
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42).fit(np.vstack([Xr[~te], Xs[keep]]), np.r_[np.zeros((~te).sum()), np.ones(keep.sum())])
        p = m.predict_proba(Xte)[:, 1]; yt.append(yte); ps.append(p)
    yt, ps = np.concatenate(yt), np.concatenate(ps); a = roc_auc_score(yt, ps); out[name] = round(max(a, 1 - a), 3); print(name, "vs real ORM crops (leave-one-texture-out):", out[name], flush=True)
save("exp30_real_assets.json", out)
