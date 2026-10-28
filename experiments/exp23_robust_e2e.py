"""Exp 23 — END-TO-END robust tier: encode a full-capacity payload, perturb the PNG pixels, decode with only the key.
Outcomes: OK (exact), REJECT (integrity failure) or WRONG (must never happen).
N256 / N512 images (env, default 30 / 30; v1 used 8 / 3 with the same seeds 700+i, so those are a subset), NPROC256 / NPROC512 worker processes."""
from glc_common import *
from multiprocessing import Pool
from PIL import Image
from orm_hbre.compress import apply_compression
def jpeg(q):
    def f(x):
        b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q, subsampling=0); return np.array(Image.open(io.BytesIO(b.getvalue())))
    return f
def gauss(s): return lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, s, x.shape)), 0, 255).astype(np.uint8)
def rs(x):
    h = x.shape[0]; return np.array(Image.fromarray(x).resize((h // 2, h // 2), Image.BILINEAR).resize((h, h), Image.BILINEAR))
def rs75(x):
    h = x.shape[0]; return np.array(Image.fromarray(x).resize((int(h * .75), int(h * .75)), Image.BILINEAR).resize((h, h), Image.BILINEAR))
ATT = [("none", lambda x: x), ("BC7 (sim)", lambda x: apply_compression(x, "BC7")), ("BC1 (sim)", lambda x: apply_compression(x, "BC1")),
       ("JPEG q95", jpeg(95)), ("JPEG q90", jpeg(90)), ("JPEG q75", jpeg(75)), ("JPEG q50", jpeg(50)),
       ("Gaussian s=1", gauss(1)), ("Gaussian s=2", gauss(2)), ("Gaussian s=4", gauss(4)), ("resize 0.5x and back", rs), ("resize 0.75x and back", rs75),
       ("LSB flip 10%", lambda x: x ^ (np.random.default_rng(3).random(x.shape) < .1).astype(np.uint8)), ("transpose", lambda x: x.transpose(1, 0, 2))]
def trial(args):
    S, i = args; mx = g.capacity(S, "gradient", "robust")["max_container_bytes"]
    payload = rand_bytes(mx - 2, 700 + i); key = f"rob-{S}-{i}"
    png = g.encode_png(payload, key, compress=False, size=S, basis="gradient", tier="robust"); img = g._from_png(png); res = {}
    for a, fn in ATT:
        im2 = fn(img)
        if im2.shape != img.shape: res[a] = "REJECT"; continue
        try: d = g.decode_payload(g._to_png(im2), key, "gradient")[1]; res[a] = "OK" if d == payload else "WRONG"
        except InvalidTag: res[a] = "REJECT"
    return res
if __name__ == "__main__":
    out = {}
    for S, N, npr in ((256, int(os.environ.get("N256", 30)), int(os.environ.get("NPROC256", 6))), (512, int(os.environ.get("N512", 30)), int(os.environ.get("NPROC512", 3)))):
        mx = g.capacity(S, "gradient", "robust")["max_container_bytes"]; t = time.time()
        with Pool(npr) as p: rows = p.map(trial, [(S, i) for i in range(N)], chunksize=1)
        stats = {a: dict(OK=0, REJECT=0, WRONG=0) for a, _ in ATT}
        for r in rows:
            for a, v in r.items(): stats[a][v] += 1
        out[f"robust{S}"] = dict(payload_bytes=mx - 2, trials=N, results=stats, seconds=round(time.time() - t))
        print(f"robust tier {S}px, {mx-2} B payload, N={N}  ({time.time()-t:.0f}s)")
        for a, v in stats.items(): print(f"   {a:24s} {v}", flush=True)
        save("exp23_robust_e2e.json", out)
