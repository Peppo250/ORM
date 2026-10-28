"""Exp 28 — CA-HBRE (BC7, 512 px, full-capacity payload) vs its honest BC7-compressed covers, with the SAME feature detector (GBM/RF, corrected AUC)
used for GLC.  Cover = compressed generator texture; stego = CA-HBRE embedding of a max-size random payload."""
from exp13_steganalysis import feats, auc_report
from glc_common import *
from orm_hbre.procedural import generate_orm
from orm_hbre.pipeline import encode, capacity_report
from orm_hbre.compress import apply_compression
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50; X, Y = [], []; t = time.time(); mxp = None
for i in range(2 * N):
    st = i % 2; tex = generate_orm((512, 512), seed=70000 + i)
    if st:
        mxp = 1200
        res = encode(tex, np.random.default_rng(i).integers(0, 256, mxp, dtype=np.uint8).tobytes(), f"pw{i}", compressor="BC7", rs_nsym=32); rgb = res.stego_rgb
    else: rgb = apply_compression(tex.as_rgb_uint8(), "BC7")
    X.append(feats(rgb[:, :, 0]) + feats(rgb[:, :, 1])); Y.append(st)
    if i % 20 == 0: print(i, f"{time.time()-t:.0f}s", flush=True)
r = auc_report(np.array(X), np.array(Y)); print("CA-HBRE BC7 512px, 1200 B payload:", r, f"N={N}+{N}"); save("exp28_cahbre_same_detector.json", dict(N=N, payload_bytes=1200, **r))
