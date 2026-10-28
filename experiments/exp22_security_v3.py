"""Exp 22 — GLC v3 security evaluation: KDF cost, attempt-id search reliability and cost, wrong-key false accepts,
cross-image linkage, AEAD binding / tamper, multi-cover splice, end-to-end reliability."""
from glc_common import *
from orm_hbre import seccore as sc
from orm_hbre.latent import encode_lattice
import hashlib, struct
out = {}
# 1. KDF cost
t = time.time(); [sc.kdf(f"k{i}") for i in range(5)]; s = (time.time() - t) / 5
t = time.time(); [hashlib.pbkdf2_hmac("sha256", b"k", b"s", 200_000) for _ in range(5)]; pb = (time.time() - t) / 5
out["kdf"] = dict(scrypt_ms=round(s * 1000), pbkdf2_200k_ms=round(pb * 1000), scrypt_mem_MiB=64)
print("KDF scrypt(2^16,8,1) %.0f ms, 64 MiB | PBKDF2-200k %.0f ms (no memory hardness)" % (s * 1000, pb * 1000), flush=True)
# 2. id search reliability + 3. wrong-key behaviour
res = {}
for basis, S, N in (("gradient", 128, 30), ("value", 128, 30), ("gradient", 256, 12), ("value", 256, 12)):
    p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); mx = g.capacity(S, basis)["max_container_bytes"]
    rank1 = in_top4 = 0; wrong_acc = []; t_find = []; right_c = []; wrong_c = []
    for i in range(N):
        key = f"sec-{basis}-{S}-{i}"; master = g._master(key); ident = int.from_bytes(os.urandom(2), "big")
        c = g.pack_container(rand_bytes(mx // 2, i), "", False)
        img = g._encode_attempt(c, key, master, ident, S, basis); png = g._to_png(img); img = g._from_png(png)
        t = time.time(); ids = g._find_ids(img, master, S, basis); t_find.append(time.time() - t)
        rank1 += ids[0] == ident; in_top4 += ident in ids
        right_c.append(g._carrier_check(img, master, ident, S, basis, thresh=-1))   # bool; real corr below
        # wrong key on same image
        wm = g._master(f"wrong-{i}"); wids = g._find_ids(img, wm, S, basis)
        cand = [w for w in wids if g._carrier_check(img, wm, w, S, basis)]; wrong_c.append(len(cand)); acc = 0
        for w in cand:
            try: g._decode_attempt(img, f"wrong-{i}", wm, w, S, basis); acc += 1
            except InvalidTag: pass
        wrong_acc.append(acc)
    res[f"{basis}{S}"] = dict(trials=N, id_rank1=int(rank1), id_in_top4=int(in_top4), find_ids_s=round(float(np.mean(t_find)), 2), wrong_keys_with_candidate_after_precheck=int(sum(c > 0 for c in wrong_c)), wrong_key_AEAD_accepts=int(sum(wrong_acc)))
    print(f"{basis}{S}: right id rank-1 {rank1}/{N}, in top-4 {in_top4}/{N}, search {np.mean(t_find):.2f}s; wrong keys leaving a candidate after pre-check {sum(c>0 for c in wrong_c)}/{N}, AEAD accepts {sum(wrong_acc)}", flush=True)
out["id_search"] = res
# 4. cross-image linkage (same key, different public ids) vs v2 (0.978)
S, basis = 256, "gradient"; p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); mx = g.capacity(S, basis)["max_container_bytes"]
def coarse(img):
    q = img[:, :, 1].astype(float) / 255.0; y = (r.shape_inv(q) - 0.5) * 2 * r.span; n = y.shape[0] // 8
    return y[:n * 8, :n * 8].reshape(n, 8, n, 8).mean((1, 3)).ravel()
master = g._master("shared-key"); cs = []
for i in range(10):
    ident = int.from_bytes(os.urandom(2), "big"); c = g.pack_container(rand_bytes(mx // 4, 30 + i), "", False)
    cs.append(coarse(g._encode_attempt(c, "shared-key", master, ident, S, basis)))
cc = np.corrcoef(np.array(cs)); iu = np.triu_indices(10, 1)
out["linkage"] = dict(same_key_mean_abs_corr=float(np.abs(cc[iu]).mean()), same_key_max_abs_corr=float(np.abs(cc[iu]).max()), v2_same_key=0.978, pairs=int(len(iu[0])))
print("linkage, same key / different ids: mean |corr| %.3f, max %.3f  (v2 baseline 0.978)" % (np.abs(cc[iu]).mean(), np.abs(cc[iu]).max()), flush=True)
# birthday: probability that two of n same-key images share an id
out["id_collision"] = {str(n): round(1 - float(np.prod(1 - np.arange(n) / sc.ID_SPACE)), 4) for n in (10, 100, 300, 1000)}
print("P(any id collision among n same-key images):", out["id_collision"])
# 5. AEAD binding and tamper
m = sc.kdf("k"); blob = sc.seal(m, 5, b"A", b"payload" * 8); rej = {}
def tryopen(**kw):
    try: sc.open_(kw.get("m", m), kw.get("i", 5), kw.get("aad", b"A"), kw.get("blob", blob)); return False
    except Exception: return True
rej["wrong_aad"] = tryopen(aad=b"B"); rej["wrong_id"] = tryopen(i=6); rej["wrong_key"] = tryopen(m=sc.kdf("k2"))
rej["bitflips_rejected"] = sum(tryopen(blob=bytes(bytearray(blob[:j]) + bytes([blob[j] ^ 1]) + blob[j + 1:])) for j in range(len(blob))); rej["bitflip_positions"] = len(blob)
out["aead"] = rej; print("AEAD:", rej)
# 6. multi-cover splice: covers of two messages under one key must not be accepted together
data1, data2 = rand_bytes(3000, 91), rand_bytes(3000, 92)
a = g.encode_multi(data1, "mk", basis="gradient", max_size=128, verify=False); b = g.encode_multi(data2, "mk", basis="gradient", max_size=128, verify=False)
ok_a = g.decode_multi(a, "mk", "gradient")[1] == data1
try: g.decode_multi([a[0]] + b[1:], "mk", "gradient"); spliced = "ACCEPTED"
except Exception as e: spliced = "rejected:" + type(e).__name__
out["multi_splice"] = dict(covers=len(a), genuine_ok=bool(ok_a), spliced=spliced); print("multi-cover:", out["multi_splice"], flush=True)
# 7. end-to-end full-capacity reliability (random ids, verify on)
rel = {}
for basis, S, N in (("gradient", 128, 12), ("value", 256, 6), ("gradient", 256, 6)):
    mx = g.capacity(S, basis)["max_container_bytes"]; ok = 0; t = time.time()
    for i in range(N):
        payload = rand_bytes(mx - 2, 300 + i); key = f"rel-{i}"
        png = g.encode_png(payload, key, size=S, basis=basis, compress=False); ok += g.decode_payload(png, key, basis)[1] == payload
    rel[f"{basis}{S}"] = dict(ok=ok, n=N, payload_bytes=mx - 2, s_per_roundtrip=round((time.time() - t) / N, 1)); print("full-capacity round trip", basis, S, rel[f"{basis}{S}"], flush=True)
out["reliability"] = rel
save("exp22_security_v3.json", out)
