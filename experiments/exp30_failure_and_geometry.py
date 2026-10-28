"""Exp 30 — (a) first-attempt verification failure rate at full capacity (the closed-loop sender conditions its output on success, so this
rate bounds the distribution distortion in the security argument);  (b) ROBUST tier vs geometric transforms and mip/resized copies."""
from glc_common import *
from PIL import Image
out = {}
which = sys.argv[1:] or ["a", "b"]
if "a" in which:
    pf = {}
    for basis, S, N in (("gradient", 128, 300), ("value", 128, 300), ("value", 256, 120), ("gradient", 256, 60)):
        mx = g.capacity(S, basis)["max_container_bytes"]; fail = 0; t = time.time()
        for i in range(N):
            key = f"pf-{basis}-{S}-{i}"; master = g._master(key); ident = int(np.random.default_rng(i).integers(0, 1 << 16))
            c = g.pack_container(rand_bytes(mx - 2, 9000 + i), "", False); img = g._from_png(g._to_png(g._encode_attempt(c, key, master, ident, S, basis)))
            try: ok = g._decode_attempt(img, key, master, ident, S, basis) == c and ident in g._find_ids(img, master, S, basis)
            except InvalidTag: ok = False
            fail += (not ok)
        lo = 0.0; hi = 1.0
        from scipy.stats import beta
        ci = [round(float(beta.ppf(.025, fail, N - fail + 1)) if fail else 0.0, 4), round(float(beta.ppf(.975, fail + 1, N - fail)), 4)]
        pf[f"{basis}{S}"] = dict(trials=N, first_attempt_failures=int(fail), rate=round(fail / N, 4), ci95=ci); print("first-attempt failure", basis, S, pf[f"{basis}{S}"], f"({time.time()-t:.0f}s)", flush=True)
    out["first_attempt_failure"] = pf; save("exp30a_first_attempt_failure.json", pf)
if "b" in which:
    S = 256; mx = g.capacity(S, "gradient", "robust")["max_container_bytes"]; N = 5
    r = lambda im, n: np.array(Image.fromarray(im).resize((n, n), Image.BILINEAR))
    ATT = [("transpose", lambda x: x.transpose(1, 0, 2)), ("rotate 90", lambda x: np.rot90(x)), ("rotate 180", lambda x: np.rot90(x, 2)), ("mirror horizontal", lambda x: x[:, ::-1]),
           ("mip level: 128 (downsize)", lambda x: r(x, 128)), ("mip level: 192", lambda x: r(x, 192)), ("upscale to 512", lambda x: r(x, 512)),
           ("128 downsize + transpose", lambda x: r(x, 128).transpose(1, 0, 2)), ("shift by 1 px (wrap)", lambda x: np.roll(x, 1, axis=1)), ("shift (3,-5) px, zero fill", lambda x: g._translate(x, 3, -5)), ("shift (7,7) px + transpose", lambda x: g._translate(x, 7, 7).transpose(1, 0, 2)), ("crop 8 px border + resize back", lambda x: r(x[8:-8, 8:-8], 256))]
    st = {a: dict(OK=0, REJECT=0, WRONG=0) for a, _ in ATT}; t = time.time()
    for i in range(N):
        payload = rand_bytes(mx - 2, 9500 + i); key = f"geo-{i}"; png = g.encode_png(payload, key, compress=False, size=S, basis="gradient", tier="robust"); img = g._from_png(png)
        for a, fn in ATT:
            try: d = g.decode_payload(g._to_png(np.ascontiguousarray(fn(img))), key, "gradient")[1]; st[a]["OK" if d == payload else "WRONG"] += 1
            except (InvalidTag, ValueError): st[a]["REJECT"] += 1
    out["geometry"] = dict(payload_bytes=mx - 2, trials=N, results=st); print("robust tier geometry (N=5):")
    for a, v in st.items(): print(f"   {a:34s} {v}", flush=True)
    save("exp30b_geometry.json", out["geometry"])
