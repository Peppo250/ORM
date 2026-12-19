"""Generate the sample files in data/samples/ and verify the stored CNN dataset (data availability).

    python tools/make_samples.py                 # everything
    python tools/make_samples.py --skip-verify   # samples only
Environment: GLC_TMP = folder holding ds_value512n1000.npz (default: data/datasets, then the system temp dir).

Outputs
  data/samples/app_textures/<config>/      texture.png + key.txt + message.txt (or the hidden file) — open with the app
  data/samples/robustness/                 robust / standard textures after attacks, and outcome.json
  data/samples/cnn_datasets/<dataset>/     cover_i / glc_i / lsb_i PNGs regenerated with experiments/exp17_gen_data.triplet
  data/datasets/value512n1000_verification.json   byte / AEAD verification of the stored 651 MB dataset
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidTag
from orm_hbre import glc
from orm_hbre.compress import bc1_compress_decompress, bc7_approx_compress_decompress

DATA = os.path.join(ROOT, "data")
SAMPLES = os.path.join(DATA, "samples")


def sha256(path_or_bytes) -> str:
    h = hashlib.sha256()
    if isinstance(path_or_bytes, (bytes, bytearray)):
        h.update(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def wjson(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def wfile(path, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


# ----------------------------------------------------------------------------------------- app textures
APP_CONFIGS = [  # (folder, basis, tier, message bytes target -> drives the cover size)
    ("gradient_128_std", "gradient", "std", 200),
    ("gradient_256_std", "gradient", "std", 3000),
    ("gradient_512_std", "gradient", "std", 9000),
    ("value_128_std", "value", "std", 150),
    ("value_256_std", "value", "std", 1200),
    ("value_512_std", "value", "std", 3000),
    ("gradient_256_robust", "gradient", "robust", 100),
    ("gradient_512_robust", "gradient", "robust", 400),
]
LOREM = ("Procedural ORM textures pack ambient occlusion, roughness and metallic maps into the R, G and B channels. "
         "This sample message was hidden with Generative Latent Coding; reveal it with the key in key.txt. ")


def make_app_textures():
    index = []
    for folder, basis, tier, n in APP_CONFIGS:
        t = time.time()
        msg = (LOREM * (n // len(LOREM) + 1))[:n].encode()
        key = f"sample-{folder}-key"
        png = glc.encode_png(msg, key, basis=basis, tier=tier)
        d = os.path.join(SAMPLES, "app_textures", folder)
        wfile(os.path.join(d, "texture.png"), png)
        wfile(os.path.join(d, "key.txt"), key.encode())
        wfile(os.path.join(d, "message.txt"), msg)
        name, out, used = glc.decode_any(png, key)
        size = Image.open(io.BytesIO(png)).size[0]
        index.append(dict(folder=folder, basis=basis, tier=tier, cover_px=size, message_bytes=len(msg),
                          png_bytes=len(png), sha256=sha256(png), decoded_ok=(out == msg and used == basis),
                          encode_plus_verify_s=round(time.time() - t, 1)))
        print("app", index[-1], flush=True)
    # a file payload: the file name is stored and restored
    blob = json.dumps({"note": "any file type works", "values": list(range(50))}, indent=1).encode()
    key = "sample-file-payload-key"
    png = glc.encode_png(blob, key, name="table.json")
    d = os.path.join(SAMPLES, "app_textures", "file_payload")
    wfile(os.path.join(d, "texture.png"), png)
    wfile(os.path.join(d, "key.txt"), key.encode())
    wfile(os.path.join(d, "table.json"), blob)
    name, out, _ = glc.decode_any(png, key)
    index.append(dict(folder="file_payload", basis="gradient", tier="std", cover_px=Image.open(io.BytesIO(png)).size[0],
                      message_bytes=len(blob), png_bytes=len(png), sha256=sha256(png),
                      decoded_ok=(out == blob and name == "table.json"), stored_name=name))
    # multi-cover: a payload split over several textures
    blob = np.random.default_rng(5).bytes(9000)          # incompressible, so it really needs several 256-px textures
    key = "sample-multi-cover-key"
    pngs = glc.encode_multi(blob, key, name="random_data.bin", max_size=256)
    assert len(pngs) > 1, "multi-cover sample must span several textures"
    d = os.path.join(SAMPLES, "app_textures", "multi_cover")
    shutil.rmtree(d, ignore_errors=True)
    for i, p in enumerate(pngs):
        wfile(os.path.join(d, f"texture_{i + 1:03d}.png"), p)
    wfile(os.path.join(d, "key.txt"), key.encode())
    wfile(os.path.join(d, "random_data.bin"), blob)
    name, out, _ = glc.decode_multi_any(pngs, key)
    index.append(dict(folder="multi_cover", basis="gradient", tier="std", covers=len(pngs), message_bytes=len(blob),
                      png_bytes=sum(map(len, pngs)), decoded_ok=(out == blob), stored_name=name))
    wjson(os.path.join(SAMPLES, "app_textures", "index.json"), index)
    return index


# ----------------------------------------------------------------------------------------- robustness
def _rgb(png: bytes) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _png(rgb: np.ndarray) -> bytes:
    b = io.BytesIO(); Image.fromarray(rgb, "RGB").save(b, "PNG"); return b.getvalue()


def _jpeg(rgb, q, sub=0):
    """sub=0: 4:4:4 chroma, as in every JPEG experiment in the paper; sub=2: 4:2:0, the usual writer default."""
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "JPEG", quality=q, subsampling=sub); return b.getvalue()


def _jpeg_spec(name):            # "jpeg444_q75" -> (75, 0)
    mode, q = name[4:].split("_q")
    return int(q), {"444": 0, "420": 2}[mode]


ATTACKS = {
    "none": lambda x: x,
    "bc7_sim": bc7_approx_compress_decompress,
    "bc1_sim": bc1_compress_decompress,
    "jpeg444_q75": lambda x: _rgb(_jpeg(x, 75, 0)),
    "jpeg444_q50": lambda x: _rgb(_jpeg(x, 50, 0)),
    "jpeg420_q75": lambda x: _rgb(_jpeg(x, 75, 2)),
    "jpeg420_q50": lambda x: _rgb(_jpeg(x, 50, 2)),
    "gaussian_sigma2": lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, 2, x.shape)), 0, 255).astype(np.uint8),
    "resize_0.5x_and_back": lambda x: np.array(Image.fromarray(x).resize((x.shape[1] // 2, x.shape[0] // 2), Image.BILINEAR)
                                               .resize((x.shape[1], x.shape[0]), Image.BILINEAR)),
    "rotate_90": lambda x: np.ascontiguousarray(np.rot90(x)),
    "mip_downsize_half": lambda x: np.array(Image.fromarray(x).resize((x.shape[1] // 2, x.shape[0] // 2), Image.BILINEAR)),
}


def make_robustness():
    out = {"note": "Outcome of decoding each attacked texture with the right key. REJECT = the codec refused "
                   "(never wrong data). JPEG files are stored as .jpg so the attack can be reproduced exactly. "
                   "jpeg444 = 4:4:4 chroma (the setting of every JPEG result in the paper); jpeg420 = 4:2:0 chroma "
                   "subsampling, the usual default of JPEG writers, measured in exp37.", "cases": {}}
    msg = b"Robust-tier sample payload: survives block compression, JPEG and mild resampling."
    for tier, basis in (("robust", "gradient"), ("std", "gradient")):
        key = f"sample-robustness-{tier}-key"
        png = glc.encode_png(msg, key, basis=basis, tier=tier, size=256 if tier == "std" else None)
        base = _rgb(png)
        d = os.path.join(SAMPLES, "robustness", f"{tier}_256")
        wfile(os.path.join(d, "key.txt"), key.encode())
        wfile(os.path.join(d, "message.txt"), msg)
        res = {}
        for name, f in ATTACKS.items():
            attacked = f(base.copy())
            if name.startswith("jpeg"):
                wfile(os.path.join(d, f"{name}.jpg"), _jpeg(base, *_jpeg_spec(name)))
            else:
                wfile(os.path.join(d, f"{name}.png"), _png(attacked))
            try:
                _, data, _ = glc.decode_any(_png(attacked), key)
                res[name] = "OK" if data == msg else "WRONG"
            except (InvalidTag, ValueError):
                res[name] = "REJECT"
            print("robust", tier, name, res[name], flush=True)
        out["cases"][f"{tier}_256"] = res
    wjson(os.path.join(SAMPLES, "robustness", "outcome.json"), out)
    return out


# ----------------------------------------------------------------------------------------- CNN dataset samples
CNN_DATASETS = [(128, "gradient"), (128, "value"), (256, "gradient"), (512, "value")]


def _ch2png(arr2: np.ndarray) -> bytes:
    rgb = np.zeros(arr2.shape[1:] + (3,), np.uint8)
    rgb[:, :, 0], rgb[:, :, 1] = arr2[0], arr2[1]
    return _png(rgb)


def make_cnn_samples(n=5):
    from exp17_gen_data import triplet
    info = {}
    for S, basis in CNN_DATASETS:
        d = os.path.join(SAMPLES, "cnn_datasets", f"{basis}{S}")
        rows = []
        for i in range(n):
            for kind, arr in zip(("cover", "glc", "lsb"), triplet(S, basis, i)):
                b = _ch2png(arr)
                wfile(os.path.join(d, f"{kind}_{i:03d}.png"), b)
                rows.append(dict(file=f"{kind}_{i:03d}.png", index=i, kind=kind, sha256=sha256(b)))
        info[f"{basis}{S}"] = rows
        print("cnn samples", basis, S, flush=True)
    wjson(os.path.join(SAMPLES, "cnn_datasets", "index.json"),
          {"note": "Channels: R = occlusion, G = roughness (the two channels the CNN sees); B is left 0. "
                   "cover_i / lsb_i are byte-identical on every regeneration; glc_i differs between runs only through "
                   "the random AES-GCM nonce (see data/datasets/value512n1000_verification.json).", "datasets": info})


# ----------------------------------------------------------------------------------------- dataset verification
def find_dataset():
    for d in (os.environ.get("GLC_TMP"), os.path.join(DATA, "datasets"), r"C:\Users\Porchezhian\big_tmp",
              __import__("tempfile").gettempdir()):
        if d and os.path.exists(os.path.join(d, "ds_value512n1000.npz")):
            return os.path.join(d, "ds_value512n1000.npz")
    return None


def verify_dataset(n_check=20):
    from exp17_gen_data import triplet
    path = find_dataset()
    if not path:
        print("dataset not found; skipping verification")
        return None
    t = time.time()
    X = np.load(path)["X"]
    N = X.shape[0] // 3
    idxs = sorted({0, N - 1, *np.random.default_rng(2026).choice(N, n_check - 2, replace=False).tolist()})
    rows = []
    for i in idxs:
        cov, _, lsb = triplet(512, "value", i)
        rng2 = np.random.default_rng(19000 + i)
        mxc = glc.capacity(512, "value")["max_container_bytes"]
        cc = glc.pack_container(rng2.integers(0, 256, mxc - 2, dtype=np.uint8).tobytes(), "", False)
        kk = f"k{rng2.integers(1 << 30)}"; ident = int(rng2.integers(0, 1 << 16))
        img = np.zeros((512, 512, 3), np.uint8); img[:, :, 0], img[:, :, 1] = X[3 * i + 1]
        try:
            aead_ok = glc._decode_attempt(img, kk, glc._master(kk), ident, 512, "value") == cc
        except InvalidTag:
            aead_ok = False
        rows.append(dict(index=i, cover_identical=bool(np.array_equal(X[3 * i], cov)),
                         lsb_identical=bool(np.array_equal(X[3 * i + 2], lsb)), glc_decrypts_to_seeded_payload=bool(aead_ok)))
    rep = dict(file="ds_value512n1000.npz", bytes=os.path.getsize(path), sha256=sha256(path), shape=list(X.shape),
               rows_layout="row 3i = cover_i (T=0), 3i+1 = GLC stego_i (T=1), 3i+2 = LSB-replace control_i (T=2)",
               generator="experiments/exp17_gen_data.py 512 value 1000  (function triplet)",
               checked_indices=len(rows),
               all_covers_identical=all(r["cover_identical"] for r in rows),
               all_lsb_identical=all(r["lsb_identical"] for r in rows),
               all_glc_authenticated=all(r["glc_decrypts_to_seeded_payload"] for r in rows),
               why_glc_not_bitwise="seccore.seal draws a fresh 96-bit AES-GCM nonce from os.urandom per encryption (required "
                                   "for security), so GLC stego pixels change on every regeneration. Decrypting the stored "
                                   "image with the seeded key/id and recovering exactly the seeded payload proves it came "
                                   "from this pipeline.", rows=rows, seconds=round(time.time() - t))
    wjson(os.path.join(DATA, "datasets", "value512n1000_verification.json"), rep)
    print("verify", {k: v for k, v in rep.items() if k != "rows"}, flush=True)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-verify", action="store_true"); a = ap.parse_args()
    make_app_textures()
    make_robustness()
    make_cnn_samples()
    if not a.skip_verify:
        verify_dataset()
    print("done")
