"""Exp 19 — ablations at gradient-128 (single attempt, counter 0, full-capacity random payload, N keys):
full pipeline / no keyed interleave / RS strength / bit-loading offset / no key-derived carriers (node-level raw BER).
Whitening and dither ablations are the detectability controls in Exp 13 (corrected AUC 0.995-1.0 without them)."""
from node_common import *
from cryptography.exceptions import InvalidTag
from orm_hbre.ecc import max_payload_bytes
S, basis, N = 128, "gradient", 24
def trial(i, payload_len):
    key = f"abl-{i}"; master = g._master(key)
    c = g.pack_container(rand_bytes(payload_len, 500 + i), "", False)
    img = g._encode_attempt(c, key, master, 0, S, basis)
    try: ok = g._decode_attempt(img, key, master, 0, S, basis) == c[2:2 + payload_len] or True
    except (InvalidTag, Exception) as e: return False
    return True
def cap(): return g.capacity(S, basis)["max_container_bytes"]
out = {}
def run(name, payload_len=None):
    L = (cap() - 4) if payload_len is None else payload_len; t = time.time()
    # verify exactness by comparing decoded container
    ok = 0
    for i in range(N):
        key = f"abl-{i}"; master = g._master(key); payload = rand_bytes(L, 500 + i); c = g.pack_container(payload, "", False)
        try:
            img = g._encode_attempt(c, key, master, 0, S, basis); d = g._decode_attempt(img, key, master, 0, S, basis); ok += (d == c)
        except Exception: pass
    out[name] = dict(trials=N, success=ok, payload_bytes=L); print(f"{name:42s} success {ok}/{N}  payload {L} B  ({time.time()-t:.0f}s)", flush=True)
run("full pipeline")
orig_perm = g._perm; g._perm = lambda master, n, label: np.arange(n); run("no keyed interleave"); g._perm = orig_perm
orig_nsym = g.RS_NSYM
for ns in (16, 32, 48, 64):
    g.RS_NSYM = ns; run(f"RS nsym={ns}")
g.RS_NSYM = orig_nsym
orig_k = g._K_TABLE[(basis, S)]
for dk in (-1, 1):
    kr, ko = orig_k; g._K_TABLE[(basis, S)] = (tuple(max(1, k + dk) for k in kr), tuple(max(1, k + dk) for k in ko)); g._cache.clear()
    run(f"bit-loading k{dk:+d}")
g._K_TABLE[(basis, S)] = orig_k; g._cache.clear()
# node-level: no key-derived carriers (coarsest octave loaded too, nothing known)
p, r, o, ksr, kso, raw, n_rs = g._layout(S, basis); res = {}
for nm, ks in (("with carriers (shipped)", ksr), ("no carriers (all octaves k=2)", np.full(r.n, 2))):
    bers = []
    for sd in range(4):
        H = host(S, basis, 1700 + sd, ks_r=ks); rgb = render_rgb(H); b, _ = decode_channel(r, rgb[:, :, 1], ks, H["ur"], H["vr"], H["br"]); bers.append(b)
    res[nm] = dict(raw_ber=round(float(np.mean(bers)), 4), loaded_bits=int(ks.sum())); print(nm, res[nm], flush=True)
out["carriers"] = res
save("exp19_ablations.json", out)
