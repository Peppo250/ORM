"""Exp 17b — deep CNN steganalysis (SRNet-style residual CNN with fixed KV high-pass front-end) of GLC vs genuine covers,
with an LSB-replacement positive control at the same payload bit count. Train/val/test split 60/10/30, seed 42,
bootstrap 95% CI (1000 resamples) on test AUC; reported corrected AUC = max(AUC, 1-AUC)."""
import sys, os, json, time, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))
TMP = os.environ.get("GLC_TMP", tempfile.gettempdir())
DEV = torch.device("cuda" if torch.cuda.is_available() and not os.environ.get("CPU") else "cpu")
KV = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2], [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12
class Net(nn.Module):
    def __init__(s):
        super().__init__()
        w = torch.tensor(KV)[None, None].repeat(2, 1, 1, 1); s.hp = nn.Conv2d(2, 2, 5, padding=2, groups=2, bias=False); s.hp.weight.data = w; s.hp.weight.requires_grad = False
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(blk(2, 16), blk(16, 16), nn.AvgPool2d(2), blk(16, 32), blk(32, 32), nn.AvgPool2d(2), blk(32, 64), blk(64, 64), nn.AvgPool2d(2), blk(64, 128), nn.AdaptiveAvgPool2d(1))
        s.fc = nn.Linear(128, 2)
    def forward(s, x): return s.fc(s.f(s.hp(x)).flatten(1))
def boot_ci(y, p, B=1000, seed=0):
    rng = np.random.default_rng(seed); a = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        v = roc_auc_score(y[i], p[i]); a.append(max(v, 1 - v))
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]
SEED = int(os.environ.get('SEED', 42))
def run(ds, kind, epochs=25):
    d = np.load(os.path.join(TMP, f"ds_{ds}.npz")); T = d["T"]; keep = (T == 0) | (T == kind)
    X = d["X"][keep]; Y = (T[keep] == kind).astype(np.int64)
    rng = np.random.default_rng(SEED); idx = rng.permutation(len(Y)); n = len(Y); a, b = int(.6 * n), int(.7 * n)
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    torch.manual_seed(SEED); net = Net().to(DEV); opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    prep = lambda t: t.to(DEV).float() / 255.0 - 0.5
    BS = int(os.environ.get('BATCH', 32))
    def pred(ii):
        net.eval(); out = []
        with torch.no_grad():
            for j in range(0, len(ii), 64): out.append(F.softmax(net(prep(Xt[ii[j:j + 64]])), 1)[:, 1].cpu())
        return torch.cat(out).numpy()
    best, best_state = -1, None; t = time.time()
    for ep in range(epochs):
        net.train(); perm = rng.permutation(tr)
        for j in range(0, len(perm), BS):
            bi = perm[j:j + BS]; xb = prep(Xt[bi])
            if rng.random() < .5: xb = xb.flip(3)               # flip augmentation (applied to whole batch)
            loss = F.cross_entropy(net(xb), Yt[bi].to(DEV)); opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); pv = pred(va); v = roc_auc_score(Y[va], pv); v = max(v, 1 - v)
        if v > best: best, best_state = v, {k: x.detach().clone() for k, x in net.state_dict().items()}
    net.load_state_dict(best_state); pt = pred(te); auc = roc_auc_score(Y[te], pt); ca = max(auc, 1 - auc)
    acc = float(((pt > .5) == Y[te]).mean())
    r = dict(seed=SEED, dataset=ds, kind="GLC" if kind == 1 else "LSB-replace", n_train=len(tr), n_test=len(te), corrected_auc=round(ca, 3),
             ci95=boot_ci(Y[te], pt), test_acc=round(acc, 3), best_val_auc=round(best, 3), seconds=round(time.time() - t), device=str(DEV))
    print(r, flush=True); return r
if __name__ == "__main__":
    out = []
    for ds in sys.argv[1:]:
        for kind in ((1,) if os.environ.get('GLC_ONLY') else (2, 1)): out.append(run(ds, kind))
    tag = os.environ.get('OUT_TAG', '')     # e.g. OUT_TAG=_gpu: a re-run never overwrites the results used in the paper
    json.dump(out, open(f"results_glc/exp17_cnn_{'_'.join(sys.argv[1:])}_seed{SEED}{tag}.json" if SEED != 42 or os.environ.get('GLC_ONLY') else f"results_glc/exp17_cnn_{'_'.join(sys.argv[1:])}{tag}.json", "w"), indent=1)
