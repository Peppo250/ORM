"""Exp 35 — robust-tier validation against a PRODUCTION block-compression encoder (Microsoft DirectXTex `texconv`, CPU encoder), not our simulator.
For each image: encode a full-capacity payload, write PNG -> texconv -f BC7_UNORM|BC1_UNORM -> DDS -> texconv back to PNG -> decode with only the key.
Reports OK / REJECT / WRONG per format and tier, plus pixel PSNR of the real encoder vs our simulator (how far apart they are).
Also runs LSB-matching (raw BER at known sites) and the standard tier as contrast.
Needs texconv.exe: env TEXCONV, default  <repo>/../tools_texconv/texconv.exe  (official release of github.com/microsoft/DirectXTex).
Env: N (default 30), SIZE (default 256), NPROC (default 4)."""
from glc_common import *
import subprocess, shutil, tempfile
from multiprocessing import Pool
from PIL import Image
from orm_hbre.compress import apply_compression
from orm_hbre import baselines as B
from exp13_steganalysis import cover_imgs
TEXCONV = os.environ.get("TEXCONV", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "tools_texconv", "texconv.exe"))
FMT = {"BC7": "BC7_UNORM", "BC1": "BC1_UNORM"}
def run(args):
    r = subprocess.run([TEXCONV, "-nologo", "-y"] + args, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(f"texconv failed: {args}\n{r.stdout}\n{r.stderr}")
def real_codec(rgb, fmt, work):
    """rgb uint8 HxWx3 -> BC-encode with texconv -> decode back -> uint8 HxWx3."""
    src = os.path.join(work, "in.png"); Image.fromarray(rgb).save(src)
    run(["-f", FMT[fmt], "-m", "1", "-nogpu", "-bc", "x" if fmt == "BC7" else "d", "-o", work, src])         # in.DDS
    dds = os.path.join(work, "in.DDS"); out = os.path.join(work, "dec"); os.makedirs(out, exist_ok=True)
    run(["-ft", "png", "-f", "R8G8B8A8_UNORM", "-o", out, dds])
    return np.array(Image.open(os.path.join(out, "in.png")).convert("RGB"))
def psnr(a, b): m = ((a.astype(float) - b) ** 2).mean(); return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))
def trial(args):
    S, i, tiers = args; res = {}
    with tempfile.TemporaryDirectory() as work:
        for tier in tiers:
            mx = g.capacity(S, "gradient", tier)["max_container_bytes"]; payload = rand_bytes(mx - 2, 3500 + i); key = f"real-{tier}-{S}-{i}"
            img = g._from_png(g.encode_png(payload, key, compress=False, size=S, basis="gradient", tier=tier))
            for fmt in FMT:
                dec = real_codec(img, fmt, work); sim = apply_compression(img, fmt)
                try: ok = "OK" if g.decode_payload(g._to_png(dec), key, "gradient")[1] == payload else "WRONG"
                except InvalidTag: ok = "REJECT"
                res[f"{tier}|{fmt}"] = dict(outcome=ok, psnr_real=psnr(img, dec), psnr_sim=psnr(img, sim), psnr_sim_vs_real=psnr(dec, sim))
        # LSB-matching contrast at the standard payload bit count
        rng = np.random.default_rng(3600 + i); o, r = cover_imgs(S, "gradient", rng); nb = g.capacity(S, "gradient")["max_container_bytes"] * 8
        (so, sr), (idx, bits) = B.lsb_match([o, r], nb, rng); rgb = np.stack([so, sr, np.full((S, S), 128, np.uint8)], -1)
        for fmt in FMT:
            x = real_codec(rgb, fmt, work); flat = np.concatenate([x[:, :, 0].ravel(), x[:, :, 1].ravel()]).astype(np.int16); res[f"lsb_match|{fmt}"] = dict(ber=float(((flat[idx] & 1) != bits).mean()))
    return res
if __name__ == "__main__":
    if not os.path.exists(TEXCONV): sys.exit(f"texconv.exe not found at {TEXCONV}. Set TEXCONV or place the official DirectXTex release binary there.")
    S, N = int(os.environ.get("SIZE", 256)), int(os.environ.get("N", 30)); t0 = time.time(); tiers = ("robust", "std") if S <= 256 else ("robust",)
    jobs = [(S, i, tiers if i < int(os.environ.get("NSTD", 8)) else ("robust",)) for i in range(N)]
    with Pool(int(os.environ.get("NPROC", 4))) as p: R = p.map(trial, jobs, chunksize=1)
    out = {}
    for key in sorted({k for r in R for k in r}):
        rows = [r[key] for r in R if key in r]
        if "outcome" in rows[0]:
            out[key] = dict(n=len(rows), OK=sum(r["outcome"] == "OK" for r in rows), REJECT=sum(r["outcome"] == "REJECT" for r in rows), WRONG=sum(r["outcome"] == "WRONG" for r in rows),
                            psnr_real=round(float(np.mean([r["psnr_real"] for r in rows])), 2), psnr_sim=round(float(np.mean([r["psnr_sim"] for r in rows])), 2), psnr_sim_vs_real=round(float(np.mean([r["psnr_sim_vs_real"] for r in rows])), 2))
        else: out[key] = dict(n=len(rows), raw_ber=round(float(np.mean([r["ber"] for r in rows])), 4))
        print(key, out[key], flush=True)
    out["config"] = dict(size=S, N=N, texconv=TEXCONV, encoder_flags="BC7: -bc x (max effort, CPU); BC1: -bc d (dither); -nogpu; single mip")
    save(f"exp35_real_bc7_{S}.json", out); print(f"total {time.time()-t0:.0f}s")
