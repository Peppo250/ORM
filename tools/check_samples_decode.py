"""Regression check: every sample texture in data/samples/app_textures decodes with its key.txt to the stored payload.
    python tools/check_samples_decode.py
"""
import glob, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from orm_hbre import glc

bad = 0
for d in sorted(glob.glob(os.path.join(ROOT, "data", "samples", "app_textures", "*", ""))):
    key = open(os.path.join(d, "key.txt"), encoding="utf-8").read()
    pngs = [open(p, "rb").read() for p in sorted(glob.glob(os.path.join(d, "texture*.png")))]
    payload = [f for f in os.listdir(d) if f not in ("key.txt",) and not f.startswith("texture")][0]
    want = open(os.path.join(d, payload), "rb").read()
    name, got, basis = glc.decode_multi_any(pngs, key) if len(pngs) > 1 else glc.decode_any(pngs[0], key)
    ok = got == want
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {os.path.basename(os.path.dirname(d)):<22} {basis:<18} {len(got)} B")
print("all sample textures decode" if not bad else f"{bad} FAILED")
sys.exit(1 if bad else 0)
