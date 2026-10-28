"""Builds the paper figures from experiments/results_glc/*.json (and, for the texture figure, from the codec itself).
Run from the repo root with the project venv:  .venv/Scripts/python paper/make_figures.py"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results_glc"); OUT = os.path.join(ROOT, "paper", "figures")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "experiments"))
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 4.5})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C = {"GLC": "#2a78d6", "LSB-replace": "#eb6834", "LSB-matching": "#6250d6", "S-UNIWARD": "#008300"}   # validated categorical slots 1, 2, 7, 6
MK = {"GLC": "o", "LSB-replace": "s", "LSB-matching": "^", "S-UNIWARD": "D"}
PREV = os.path.join(OUT, "_preview"); os.makedirs(PREV, exist_ok=True)
def save(fig, name, **kw):
    fig.savefig(os.path.join(OUT, name + ".pdf"), **kw); fig.savefig(os.path.join(PREV, name + ".png"), dpi=170, **kw)
def jl(n): return json.load(open(os.path.join(RES, n)))
def style(ax, grid="y"):
    ax.tick_params(length=2.5, width=0.6, colors=MUTED); ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)
    if grid: ax.grid(axis=grid, color=GRID, linewidth=0.5); ax.set_axisbelow(True)

# ---------------------------------------------------------------- steganalysis vs payload
def fig_steganalysis():
    d = jl("exp32_baseline_comparison.json"); loads = [0.1, 0.25, 0.5, 1.0]; meth = [("lsb_replace", "LSB-replace"), ("lsb_match", "LSB-matching"), ("suniward", "S-UNIWARD"), ("glc", "GLC")]
    srm = None
    if os.path.exists(os.path.join(RES, "exp36_srm_style.json")): srm = jl("exp36_srm_style.json")
    fig, ax = plt.subplots(figsize=(3.45, 2.55)); xs = np.arange(len(loads)); off = {"LSB-replace": -0.09, "LSB-matching": -0.03, "S-UNIWARD": 0.03, "GLC": 0.09}
    for key, name in meth:
        best = []
        for f in loads:
            row = d[f"{key}|{f}"]; dn = max(row, key=lambda k: row[k]["auc"]); best.append((row[dn]["auc"], row[dn]["ci95"]))
        a = np.array([b[0] for b in best]); lo = a - np.array([b[1][0] for b in best]); hi = np.array([b[1][1] for b in best]) - a
        ax.errorbar(xs + off[name], a, yerr=[np.clip(lo, 0, None), np.clip(hi, 0, None)], color=C[name], marker=MK[name], mfc=C[name] if name == "GLC" else "white", capsize=1.8, elinewidth=0.7, label=name, zorder=3)
    if srm:
        ys = [srm[f"glc|{f}"]["auc"] for f in loads if f"glc|{f}" in srm]
        if len(ys) == len(loads): ax.plot(xs + 0.09, ys, ls="none", marker="x", color=INK, ms=5, label="GLC, SRM-style", zorder=4)
    ax.axhline(0.5, color=MUTED, ls=":", lw=0.8); ax.text(1.5, 0.496, "chance level (0.5)", ha="center", va="top", fontsize=6.5, color=MUTED)
    ax.set_xticks(xs); ax.set_xticklabels(["10%", "25%", "50%", "100%"]); ax.set_xlabel("payload (fraction of GLC standard-tier capacity)")
    ax.set_ylabel("corrected AUC (strongest of 3 detectors)"); ax.set_ylim(0.45, 1.04); style(ax)
    ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.62), handletextpad=0.4, labelspacing=0.3)
    fig.tight_layout(pad=0.4); save(fig, "fig_steganalysis"); plt.close(fig)

# ---------------------------------------------------------------- robustness
def fig_robustness():
    d = jl("exp33_robustness_comparison.json"); rows = d["rows"]; att = list(rows)
    lab = {"BC7 (sim)": "BC7*", "BC1 (sim)": "BC1*", "resize 0.5x and back": "resize 0.5x", "resize 0.75x and back": "resize 0.75x", "LSB flip 10%": "10% bit flips"}
    series = [("LSB-matching", "LSB-match", C["LSB-matching"], "^"), ("GLC std", "GLC std", "#9ec3ee", "o"), ("GLC robust", "GLC robust", C["GLC"], "o")]
    fig, ax = plt.subplots(figsize=(3.45, 2.7)); y = np.arange(len(att))[::-1]
    for (name, key, col, mk), dy in zip(series, (0.2, 0, -0.2)):
        v = [rows[a][key] for a in att]; ax.plot(v, y + dy * 0.9, ls="none", marker=mk, color=col, mec=C["GLC"] if name == "GLC std" else col, mfc=col, label=name, ms=4)
    ax.axvline(0.5, color=MUTED, ls=":", lw=0.8); ax.text(0.495, y[-1] - 0.75, "no information", ha="right", va="top", fontsize=6.5, color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels([lab.get(a, a) for a in att]); ax.set_xlim(-0.02, 0.52); ax.set_ylim(y[-1] - 1.2, y[0] + 0.7)
    ax.set_xlabel("raw bit error rate (no error correction)"); style(ax, "x")
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.42, 1.12), columnspacing=0.9, handletextpad=0.2)
    fig.tight_layout(pad=0.4); save(fig, "fig_robustness"); plt.close(fig)

# ---------------------------------------------------------------- textures: honest sample vs GLC stego
def fig_textures():
    from exp13_steganalysis import cover_imgs
    import orm_hbre.glc as g
    S = 256; rng = np.random.default_rng(7); o, r = cover_imgs(S, "gradient", rng)
    mx = g.capacity(S, "gradient")["max_container_bytes"]; payload = np.random.default_rng(11).integers(0, 256, mx - 2, dtype=np.uint8).tobytes()
    png = g.encode_png(payload, "figure-key", compress=False, size=S, basis="gradient"); rgb = g._from_png(png); so, sr = rgb[:, :, 0], rgb[:, :, 1]
    fig = plt.figure(figsize=(7.0, 2.35)); gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 0.08, 1.35, 1.35], wspace=0.08, hspace=0.12)
    for i, (a, b, t) in enumerate(((o, r, "honest sample"), (so, sr, "GLC, full payload"))):
        for j, (im, nm) in enumerate(((a, "occlusion"), (b, "roughness"))):
            ax = fig.add_subplot(gs[i, j]); ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if i == 0: ax.set_title(nm, fontsize=8, color=INK, pad=2)
            if j == 0: ax.set_ylabel(t, fontsize=7.5, color=INK, labelpad=2)
    # pooled marginals over NPOOL honest samples and NPOOL stego images (random keys and payloads; production encoder, no verification loop)
    NPOOL = 30; H0 = [np.zeros(32), np.zeros(32)]; H1 = [np.zeros(32), np.zeros(32)]; bins = np.arange(0, 257, 8)
    for i in range(NPOOL):
        co, cr = cover_imgs(S, "gradient", np.random.default_rng(5000 + i)); r2 = np.random.default_rng(6000 + i)
        c = g.pack_container(r2.integers(0, 256, mx - 4, dtype=np.uint8).tobytes(), "", False); key = f"k{r2.integers(1 << 30)}"
        im = g._encode_attempt(c, key, g._master(key), int(r2.integers(0, 1 << 16)), S, "gradient")
        for k, (a, b) in enumerate(((co, im[:, :, 0]), (cr, im[:, :, 1]))): H0[k] += np.histogram(a, bins)[0]; H1[k] += np.histogram(b, bins)[0]
    for k, nm in enumerate(("occlusion", "roughness")):
        ax = fig.add_subplot(gs[:, 3 + k]); w = np.diff(bins); d0 = H0[k] / H0[k].sum() / w; d1 = H1[k] / H1[k].sum() / w
        ax.stairs(d0, bins, fill=True, color="#cfd8e6", label="honest"); ax.stairs(d1, bins, color=C["GLC"], lw=1.2, label="GLC stego")
        ax.set_xlabel(f"{nm} value (8-bit)"); ax.set_xlim(0, 255); ax.set_ylim(0, max(d0.max(), d1.max()) * 1.32); ax.set_yticks([]); style(ax, None)
        if k == 0: ax.set_ylabel("density"); ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    save(fig, "fig_textures", bbox_inches='tight'); plt.close(fig)


# ---------------------------------------------------------------- pipeline diagram
def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.0, 2.35)); ax.set_xlim(0, 16.4); ax.set_ylim(-3.55, 2.55); ax.axis("off")
    def box(x, y, txt, w=2.9, h=1.12, fc="white", fs=7.2):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=INK, lw=0.7))
        ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.25)
    def arrow(p, q, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=INK, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    X = [1.5, 4.85, 8.2, 11.55, 14.9]
    top = ["message\n(any file)", "container\nflags, name,\noptional zlib", "AES-256-GCM\nAAD: size, tier,\nattempt id", "Reed-Solomon\n255-byte blocks", "keyed whitening\nand bit interleave"]
    for x, t in zip(X, top): box(x, 0.2, t)
    for a, b in zip(X[:-1], X[1:]): arrow((a + 1.47, 0.2), (b - 1.47, 0.2))
    Y2 = -2.35
    X2 = [1.5, 5.4, 9.55, 13.9]
    box(X2[0], Y2, "$k_j$-bit Gray\nsymbols $m_j$")
    box(X2[1], Y2, r"$v_j=\Phi^{-1}\left(\frac{m_j+u_j}{2^{k_j}}\right)$" + "\nkeyed dither $u_j$", w=3.9)
    box(X2[2], Y2, "fBm render $y=Av$,\nfixed shaping,\n8-bit quantise", w=3.5)
    box(X2[3], Y2, "ORM texture\n(PNG)", w=2.6)
    for a, b, wa, wb in ((X2[0], X2[1], 1.47, 1.97), (X2[1], X2[2], 1.97, 1.77), (X2[2], X2[3], 1.77, 1.32)): arrow((a + wa, Y2), (b - wb, Y2))
    ax.plot([X[-1], X[-1], X2[0]], [0.2 - 0.56, -0.95, -0.95], color=INK, lw=0.7); ax.plot([X2[0], X2[0]], [-0.95, Y2 + 0.56], color=INK, lw=0.7); arrow((X2[0], -0.95), (X2[0], Y2 + 0.57))
    ax.add_patch(FancyBboxPatch((3.0, 1.62), 10.4, 0.82, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#ececea", ec=INK, lw=0.7))
    ax.text(8.2, 2.03, r"key $K$  $\rightarrow$  scrypt  $\rightarrow$  HMAC-SHA256 subkeys: cipher key, whitening, permutation, dither, attempt id", ha="center", va="center", fontsize=7, color=INK)
    for x in (X[2], X[4]): arrow((x, 1.62), (x, 0.2 + 0.58), ls=(0, (3, 2)))
    fig.subplots_adjust(0, 0, 1, 1); save(fig, "fig_pipeline"); plt.close(fig)

if __name__ == "__main__":
    which = sys.argv[1:] or ["steg", "rob", "tex", "pipe"]
    if "steg" in which: fig_steganalysis()
    if "rob" in which: fig_robustness()
    if "tex" in which: fig_textures()
    if "pipe" in which: fig_pipeline()
    print("figures written to", OUT)
