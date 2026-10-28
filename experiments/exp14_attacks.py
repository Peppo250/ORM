"""Exp 14 — active / malicious-channel attacks on a GLC stego PNG.  A warden (or the channel) transforms the image;
we record whether the receiver (right key) recovers the exact payload (OK), rejects it (REJECT, integrity check failed)
or — which must never happen — returns WRONG data."""
from glc_common import *
from PIL import Image
from orm_hbre.compress import apply_compression

def pil(img, fn):
    return np.array(fn(Image.fromarray(img)))
def jpeg(q):
    def f(img):
        b = io.BytesIO(); Image.fromarray(img).save(b, "JPEG", quality=q, subsampling=0); return np.array(Image.open(io.BytesIO(b.getvalue())))
    return f
def gauss(s): return lambda x: np.clip(np.rint(x + np.random.default_rng(1).normal(0, s, x.shape)), 0, 255).astype(np.uint8)
def saltpep(p):
    def f(x):
        r = np.random.default_rng(2); y = x.copy(); m = r.random(x.shape) < p; y[m] = r.integers(0, 256, m.sum()); return y
    return f
def lsbflip(p):
    def f(x):
        r = np.random.default_rng(3); return x ^ (r.random(x.shape) < p).astype(np.uint8)
    return f
def patch(x): y = x.copy(); y[40:56, 40:56] = 0; return y
def resize_rt(x):
    h = x.shape[0]; im = Image.fromarray(x); return np.array(im.resize((h // 2, h // 2), Image.BILINEAR).resize((h, h), Image.BILINEAR))
ATTACKS = [("none (PNG re-save)", lambda x: x), ("JPEG q=98", jpeg(98)), ("JPEG q=90", jpeg(90)), ("JPEG q=75", jpeg(75)),
           ("Gaussian noise s=0.3", gauss(0.3)), ("Gaussian noise s=0.5", gauss(0.5)), ("Gaussian noise s=1", gauss(1)), ("Gaussian noise s=2", gauss(2)),
           ("salt&pepper 0.1%", saltpep(0.001)), ("salt&pepper 1%", saltpep(0.01)),
           ("random LSB flip 1%", lsbflip(0.01)), ("random LSB flip 10%", lsbflip(0.10)), ("random LSB flip 50%", lsbflip(0.5)),
           ("brightness +1", lambda x: np.clip(x.astype(int) + 1, 0, 255).astype(np.uint8)), ("gamma 0.98", lambda x: np.rint(255 * (x / 255.0) ** 0.98).astype(np.uint8)),
           ("requantise to 7 bit", lambda x: x & 0xFE), ("resize 0.5x and back", resize_rt), ("shift by 1 px", lambda x: np.roll(x, 1, axis=1)),
           ("transpose", lambda x: x.transpose(1, 0, 2)), ("swap R/G", lambda x: x[:, :, [1, 0, 2]]), ("overwrite 16x16 patch", patch),
           ("BC7 compression (sim)", lambda x: apply_compression(x, "BC7")), ("BC1 compression (sim)", lambda x: apply_compression(x, "BC1"))]

def run(S, basis, load=0.5):
    mx = g.capacity(S, basis)["max_container_bytes"]; payload = rand_bytes(int(load * (mx - 4)), 7)
    c = g.pack_container(payload, "f.bin", False); key = "attack-key"
    png, a = full_attempts(c, key, S, basis); assert png is not None
    img = g._from_png(png); rows = {}; wrong = 0
    for name, fn in ATTACKS:
        t = time.time(); out = fn(img.copy()); png2 = g._to_png(np.ascontiguousarray(out.astype(np.uint8)))
        try:
            _, d = g.decode_payload(png2, key, basis); res = "OK" if d == payload else "WRONG"
        except InvalidTag: res = "REJECT"
        except ValueError: res = "REJECT"
        wrong += res == "WRONG"; rows[name] = res; print(f"  {basis:8s}{S:5d}  {name:26s} -> {res:6s} ({time.time()-t:.1f}s)", flush=True)
    return dict(rows=rows, wrong_outputs=wrong, load=load, payload_bytes=len(payload))

if __name__ == "__main__":
    out = {}
    for S, basis in ((256, "value"), (256, "gradient")):
        out[f"{basis}{S}"] = run(S, basis)
    save("exp14_attacks.json", out)
