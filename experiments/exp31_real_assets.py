"""Exp 31 — real ORM assets (Khronos glTF-Sample-Models: WaterBottle, FlightHelmet x5, BoomBox; occlusion=R, roughness=G; research use, not redistributed).
 (a) real 256-px crops vs our honest GLC gradient covers  (b) real asset vs real asset (how separable are real assets from each other)
 (c) our covers with a marginal-matched shaping (roughness/occlusion quantile-mapped to the pooled real marginals)  vs real crops
Corrected AUC, GBM/RF on the same hand-crafted features (R and G channels), 5-fold CV."""
from exp13_steganalysis import *
from PIL import Image
from scipy.special import ndtr
from orm_hbre.latent import LatentChannel
Image.MAX_IMAGE_PIXELS = None
files = sorted(f for f in os.listdir("/tmp/real") if "OcclusionRough" in f or "occlusionRough" in f)
print(len(files), "real ORM images:", files)
rng = np.random.default_rng(7); crops = {}; S = 256
for f in files:
    im = np.array(Image.open(f"/tmp/real/{f}").convert("RGB")); H = im.shape[0]; cs = []
    for _ in range(200):
        y, x = rng.integers(0, H - S, 2); c = im[y:y + S, x:x + S]
        if c[:, :, 0].std() > 2 and c[:, :, 1].std() > 2: cs.append(c)
        if len(cs) == 45: break
    crops[f.split("_")[0] + ("_" + f.split("_")[2] if "Flight" in f else "")] = cs; print(f, "->", len(cs), "crops", flush=True)
allc = [c for v in crops.values() for c in v]; N = len(allc); print("total real crops", N)
FR = lambda c: feats(c[:, :, 0]) + feats(c[:, :, 1])
Xreal = np.array([FR(c) for c in allc]); out = {}
# (a) honest GLC covers
Xg = np.array([feats(a) + feats(b) for a, b in (cover_imgs(256, "gradient", np.random.default_rng(100 + i)) for i in range(N))])
out["a_real_vs_glc_gradient"] = auc_report(np.vstack([Xreal, Xg]), np.array([0] * N + [1] * N)); print("a: real vs GLC gradient covers", out["a_real_vs_glc_gradient"], flush=True)
# (b) real vs real: asset-pair separability (mean over pairs)
names = list(crops); idx = {n: [i for i, c in enumerate(allc) if any(c is cc for cc in crops[n])] for n in names}
pair = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = idx[names[i]], idx[names[j]]; X = np.vstack([Xreal[a], Xreal[b]]); Y = np.array([0] * len(a) + [1] * len(b))
        pair.append(auc_report(X, Y)["RF"])
out["b_real_asset_pairs_RF_mean"] = round(float(np.mean(pair)), 3); out["b_real_asset_pairs_RF_min"] = round(float(np.min(pair)), 3); out["b_pairs"] = len(pair)
print("b: real asset vs real asset (RF): mean %.3f min %.3f over %d pairs" % (np.mean(pair), np.min(pair), len(pair)), flush=True)
# (c) marginal-matched shaping
occ_real = np.sort(np.concatenate([c[:, :, 0].ravel() for c in allc])) / 255.0; rough_real = np.sort(np.concatenate([c[:, :, 1].ravel() for c in allc])) / 255.0
def matched(ch_octs, real_sorted, seed):
    ch = LatentChannel("x", (S, S), ch_octs, "sigmoid", "gradient"); v = np.random.default_rng(seed).standard_normal(ch.n); y = ch.A @ v
    u = ndtr(y / ch.sigma_y); r = np.interp(u, np.linspace(0, 1, len(real_sorted)), real_sorted).reshape(S, S); return ch.to_u8(r)
from orm_hbre.latent import octave_specs
p, r_, o_, *_ = g._layout(256, "gradient")
Xm = np.array([feats(matched(octave_specs(*p["occ"]["octs"]), occ_real, 200 + i)) + feats(matched(octave_specs(*p["rough"]["octs"]), rough_real, 5000 + i)) for i in range(N)])
out["c_real_vs_marginal_matched_glc"] = auc_report(np.vstack([Xreal, Xm]), np.array([0] * N + [1] * N)); print("c: real vs marginal-matched generator", out["c_real_vs_marginal_matched_glc"], flush=True)
save("exp31_real_assets.json", out)
