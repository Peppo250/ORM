"""Exp 15 — key/crypto security, key-guess cost, false-accept rate of the carrier pre-check, cross-image linkage."""
from glc_common import *
out = {}
# --- key derivation cost (single core) ---
t = time.time(); [g._master(f"k{i}") for i in range(5)]; kdf = (time.time() - t) / 5
print(f"PBKDF2-SHA256 (200k iters): {kdf*1000:.0f} ms per guess per core  -> {1/kdf:.1f} guesses/s/core"); out["pbkdf2_ms"] = kdf * 1000
# --- carrier-check separation: right key vs random wrong masters ---
S, basis = 256, "gradient"; p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis)
mx = g.capacity(S, basis)["max_container_bytes"]; c = g.pack_container(rand_bytes(mx // 2, 1), "", False)
right = []; pngs = []
for i in range(6):
    key = f"sep-{i}"; png, a = full_attempts(c, key, S, basis); pngs.append((key, png)); img = g._from_png(png); master = g._master(key)
    ur = g._uniform(master, g._label("u-rough", a - 1), r.n)
    from orm_hbre.latent import encode_lattice
    v0 = encode_lattice(np.zeros(int(ksr.sum()), np.uint8), ksr, ur); km = ksr == 0
    pred = r.A[:, np.where(km)[0]] @ v0[km]; q = img[:, :, 1].astype(float).ravel() / 255.0
    y = (r.shape_inv(q) - 0.5) * 2 * r.span; ok = (q > 0) & (q < 1); right.append(float(np.corrcoef(y[ok], pred[ok])[0, 1]))
img = g._from_png(pngs[0][1]); q = img[:, :, 1].astype(float).ravel() / 255.0; y = (r.shape_inv(q) - 0.5) * 2 * r.span; ok = (q > 0) & (q < 1)
wrong = []; t = time.time(); rng = np.random.default_rng(0)
for i in range(4000):
    m = rng.bytes(32); ur = g._uniform(m, "u-rough/0", r.n); v0 = encode_lattice(np.zeros(int(ksr.sum()), np.uint8), ksr, ur); km = ksr == 0
    wrong.append(float(np.corrcoef(y[ok], (r.A[:, np.where(km)[0]] @ v0[km])[ok])[0, 1]))
print(f"carrier pre-check correlation: right key min {min(right):.3f} (n=6) | 4000 wrong keys: max {max(wrong):.3f}, std {np.std(wrong):.4f}, passes>0.5: {sum(w>0.5 for w in wrong)}  [{time.time()-t:.0f}s]")
out["carrier_corr"] = dict(right=right, wrong_max=max(wrong), wrong_std=float(np.std(wrong)), false_accepts=int(sum(w > 0.5 for w in wrong)), n_wrong=4000)
# --- end-to-end wrong key cost ---
t = time.time()
try: g.decode_payload(pngs[0][1], "not the key", basis)
except InvalidTag: pass
out["wrong_key_reject_s"] = time.time() - t; print(f"wrong key rejected in {out['wrong_key_reject_s']:.2f} s (incl. PBKDF2)")
# --- tamper: flipping bits in the AES-GCM blob must never yield data ---
from orm_hbre.crypto import encrypt, decrypt
blob = bytearray(encrypt(b"hello world" * 10, "pw")); bad = 0
for i in range(0, len(blob), 3):
    b2 = bytearray(blob); b2[i] ^= 1
    try: decrypt(bytes(b2), "pw"); bad += 1
    except Exception: pass
print(f"AES-GCM single-bit tamper at {len(range(0,len(blob),3))} positions: accepted {bad}"); out["gcm_tamper_accepted"] = bad
# --- cross-image linkage (same key, two images) ---
def coarse(img):
    q = img[:, :, 1].astype(float) / 255.0; y = (r.shape_inv(q) - 0.5) * 2 * r.span; n = y.shape[0] // 8
    return y[:n * 8, :n * 8].reshape(n, 8, n, 8).mean((1, 3)).ravel()
def mk(key, seed):
    png, _ = full_attempts(g.pack_container(rand_bytes(mx // 4, seed), "", False), key, S, basis); return coarse(g._from_png(png))
a, b = mk("shared-key", 11), mk("shared-key", 12); c1 = mk("other-key", 11); d1, d2 = mk("shared-key|img1", 13), mk("shared-key|img2", 14)
corr = lambda u, v: float(np.corrcoef(u, v)[0, 1])
out["linkage"] = dict(same_key=corr(a, b), different_key=corr(a, c1), same_key_with_image_id=corr(d1, d2))
print("cross-image coarse-structure correlation:", {k: round(v, 3) for k, v in out["linkage"].items()})
save("exp15_security.json", out)
