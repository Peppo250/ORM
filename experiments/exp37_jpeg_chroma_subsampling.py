"""Exp 37 — robust tier under JPEG with and without chroma subsampling.

All earlier JPEG experiments (exp14, 21, 21b, 23, 33) saved JPEG with 4:4:4 chroma (PIL subsampling=0). Most JPEG writers
default to 4:2:0, which halves the resolution of the colour-difference channels; GLC carries data in R and G, so this is a
harsher attack. Same protocol as exp23 (full-capacity robust payload, seeds 700+i, decode with only the key).
    N (env, default 15) images per size; NPROC worker processes.
"""
from glc_common import *
from multiprocessing import Pool
from PIL import Image

QS = (95, 90, 75, 50)
MODES = {"4:4:4": 0, "4:2:0": 2}


def jpeg(x, q, sub):
    b = io.BytesIO(); Image.fromarray(x).save(b, "JPEG", quality=q, subsampling=sub)
    return np.array(Image.open(io.BytesIO(b.getvalue())))


def trial(args):
    S, i = args
    mx = g.capacity(S, "gradient", "robust")["max_container_bytes"]
    payload = rand_bytes(mx - 2, 700 + i); key = f"rob-{S}-{i}"
    img = g._from_png(g.encode_png(payload, key, compress=False, size=S, basis="gradient", tier="robust"))
    res = {}
    for mode, sub in MODES.items():
        for q in QS:
            try:
                d = g.decode_payload(g._to_png(jpeg(img, q, sub)), key, "gradient")[1]
                res[f"{mode} q{q}"] = "OK" if d == payload else "WRONG"
            except InvalidTag:
                res[f"{mode} q{q}"] = "REJECT"
    return res


if __name__ == "__main__":
    N, npr = int(os.environ.get("N", 15)), int(os.environ.get("NPROC", 6))
    out = {}
    for S in (256, 512):
        t = time.time()
        with Pool(npr if S == 256 else max(1, npr // 2)) as p:
            rows = p.map(trial, [(S, i) for i in range(N)], chunksize=1)
        keys = rows[0].keys()
        out[f"robust{S}"] = dict(payload_bytes=g.capacity(S, "gradient", "robust")["max_container_bytes"] - 2, trials=N,
                                 results={k: {o: sum(r[k] == o for r in rows) for o in ("OK", "REJECT", "WRONG")} for k in keys},
                                 seconds=round(time.time() - t))
        print(S, out[f"robust{S}"], flush=True)
    save("exp37_jpeg_chroma_subsampling.json", out)
