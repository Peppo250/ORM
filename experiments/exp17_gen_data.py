"""Exp 17a — build image datasets (cover / GLC stego / LSB-replace positive control) for CNN steganalysis. Cached to npz."""
from glc_common import *
import sys
sys.path.insert(0, os.path.dirname(__file__))
from exp13_steganalysis import cover_imgs, stego_imgs
S, basis, N = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); TIER = os.environ.get('TIER', 'std'); TAG = '' if TIER == 'std' else '_' + TIER
t = time.time(); X, Y, T = [], [], []   # T: 0 cover, 1 GLC, 2 LSB-matched (same bit count as GLC payload, in cover)
for i in range(N):
    rng = np.random.default_rng(9000 + i)
    a, b = cover_imgs(S, basis, rng); X.append(np.stack([a, b])); Y.append(0); T.append(0)
    rng2 = np.random.default_rng(19000 + i)
    mxc = g.capacity(S, basis, TIER)["max_container_bytes"]; cc = g.pack_container(rng2.integers(0, 256, mxc - 2, dtype=np.uint8).tobytes(), "", False)
    kk = f"k{rng2.integers(1<<30)}"; rgb = g._encode_attempt(cc, kk, g._master(kk), int(rng2.integers(0, 1 << 16)), S, basis, TIER)
    X.append(np.stack([rgb[:, :, 0], rgb[:, :, 1]])); Y.append(1); T.append(1)
    # LSB-replacement baseline: fresh cover, embed random bits at the same payload bit count into R,G LSBs
    rng3 = np.random.default_rng(29000 + i)
    a, b = cover_imgs(S, basis, rng3); nbits = g.capacity(S, basis, TIER)["max_container_bytes"] * 8
    flat = np.concatenate([a.ravel(), b.ravel()]).copy(); idx = rng3.permutation(flat.size)[:nbits]
    flat[idx] = (flat[idx] & 0xFE) | rng3.integers(0, 2, nbits).astype(np.uint8)
    X.append(np.stack([flat[:a.size].reshape(a.shape), flat[a.size:].reshape(b.shape)])); Y.append(1); T.append(2)
    if i % 50 == 0: print(i, f"{time.time()-t:.0f}s", flush=True)
np.savez_compressed(os.path.join(TMP, f"ds_{basis}{S}{TAG}.npz"), X=np.array(X, np.uint8), Y=np.array(Y), T=np.array(T))
print("done", time.time() - t)
