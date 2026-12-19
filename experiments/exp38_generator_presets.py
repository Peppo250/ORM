"""Exp 38 — calibrate and validate the EXPERIMENTAL generator presets (orm_hbre.glc.PRESETS).

A preset changes the per-layer octave persistence of the roughness and occlusion fBm.  For every preset x basis x size:
  1. measure node-error sigma per payload octave (seed 1) and set k = floor(log2(1.25 / (Z sigma))), Z = 2 — the rule of
     experiments/calibrate_bitloading.py used for the standard generator;
  2. validate: full-capacity round trips through the public API (encode_png -> decode_any), and the first-attempt failure
     rate (single attempt, no re-roll).  If more than MAX_FAIL first attempts fail, lower k by one on the octave with the
     largest Z*sigma*2^k and validate again;
  3. quick undetectability check at 128/256 px: cover vs stego of the SAME preset, 8 statistics per image, label-permutation
     test on the max AUC, with an LSB-replacement positive control (same as the app's "Cover vs stego statistics" test).
Writes orm_hbre/presets_k.json (loaded by the library) and experiments/results_glc/exp38_generator_presets.json.
    env: NPROC (default 3), NSTAT (images per class, default 40)
"""
from glc_common import *
from multiprocessing import Pool
from orm_hbre.latent import encode_lattice, decode_lattice

Z, MAX_FAIL = 2.0, 1
SIZES = (128, 256, 512)
TRIALS = {128: (4, 40), 256: (3, 20), 512: (2, 8)}         # (public round trips, first-attempt trials)
NSTAT = int(os.environ.get("NSTAT", 40))


def measure_k(basis, S):
    noise = g.split_basis(basis)[0]
    g.register_preset_k(basis, S, *g._K_TABLE[(noise, S)])     # provisional: defines which octaves carry payload
    p, r, o, *_ = g._layout(S, basis)
    out = {}
    for c, kmap, tag in ((r, p["rough"]["k"], "rough"), (o, p["occ"]["k"], "occ")):
        pay = sorted(kmap); K = pay[0]
        rng = np.random.default_rng(1); v = rng.standard_normal(c.n)
        km = np.zeros(c.n, bool); km[:int(c.off[K])] = True
        vh = c.estimate(c.to_u8(c.render(v)), known_mask=km, v_known=v)
        sig = [float((vh - v)[c.off[oo]:c.off[oo + 1]].std()) for oo in pay]
        out[tag] = dict(octaves=pay, sigma=[round(s, 4) for s in sig],
                        k=[int(min(6, max(0, np.floor(np.log2(1.25 / (Z * s)))))) for s in sig])
    return out


def validate(basis, S):
    n_rt, n_fa = TRIALS[S]
    cap = g.capacity(S, basis)["max_container_bytes"]
    ok = 0
    for i in range(n_rt):
        data = rand_bytes(cap - 2, 38000 + i); key = f"p38-{basis}-{S}-{i}"
        png = g.encode_png(data, key, compress=False, size=S, basis=basis)
        ok += g.decode_any(png, key)[1] == data
    fails = 0
    for i in range(n_fa):
        rng = np.random.default_rng(39000 + i)
        c = g.pack_container(rng.integers(0, 256, cap - 2, dtype=np.uint8).tobytes(), "", False)
        key = f"f38-{i}"; master = g._master(key); ident = int(rng.integers(0, 1 << 16))
        rgb = g._encode_attempt(c, key, master, ident, S, basis)
        try:
            fails += g._decode_attempt(g._from_png(g._to_png(rgb)), key, master, ident, S, basis) != c
        except InvalidTag:
            fails += 1
    return dict(capacity_bytes=cap - 2, roundtrips_ok=ok, roundtrips=n_rt, first_attempt_failures=fails, first_attempt_trials=n_fa)


TARGET_BER = 0.003        # per payload octave, raw (before Reed-Solomon) — the criterion used for the standard generator


def octave_ber(c, ks, seeds):
    """Raw bit error rate per octave of one channel for a full ks layout (carriers known, as in real decoding)."""
    errs, tot = np.zeros(c.n), np.zeros(c.n)
    for sd in seeds:
        rng = np.random.default_rng(sd)
        u = rng.random(c.n); bits = rng.integers(0, 2, int(ks.sum())).astype(np.uint8)
        v = encode_lattice(bits, ks, u)
        vh = c.estimate(c.to_u8(c.render(v)), known_mask=(ks == 0), v_known=v)
        pos = 0
        for (idx, b), k in zip(decode_lattice(vh, ks, u), [k for k in np.unique(ks) if k > 0]):
            true = bits[pos:pos + len(idx) * k]; pos += len(idx) * k
            errs[idx] += (true != b).reshape(len(idx), k).sum(1); tot[idx] += k
    return [float(errs[c.off[o]:c.off[o + 1]].sum() / max(1, tot[c.off[o]:c.off[o + 1]].sum())) for o in range(len(c.octs))]


def tune_channel(basis, S, kr, ko, which, seeds):
    """Lower k on the worst octave of one channel until every payload octave has raw BER <= TARGET_BER."""
    steps = []
    for _ in range(12):
        g.register_preset_k(basis, S, kr, ko)
        p, r, o, ksr, kso, *_ = g._layout(S, basis)
        c, ks, kl, pay = (r, ksr, kr, sorted(p["rough"]["k"])) if which == "rough" else (o, kso, ko, sorted(p["occ"]["k"]))
        ber = octave_ber(c, ks, seeds)
        pb = [ber[oo] for oo in pay]
        steps.append(dict(k=list(kl), ber=[round(x, 5) for x in pb]))
        worst = max(range(len(pay)), key=lambda i: pb[i] if kl[i] > 0 else -1)
        if pb[worst] <= TARGET_BER or kl[worst] == 0:
            break
        kl[worst] -= 1
    return steps


def calibrate(args):
    basis, S = args
    t = time.time()
    m = measure_k(basis, S)
    kr, ko = list(m["rough"]["k"]), list(m["occ"]["k"])
    seeds = (11, 12, 13) if S < 512 else (11, 12)
    tuning = {"rough": tune_channel(basis, S, kr, ko, "rough", seeds), "occ": tune_channel(basis, S, kr, ko, "occ", seeds)}
    history = []
    for step in range(4):
        g.register_preset_k(basis, S, kr, ko)
        v = validate(basis, S)
        history.append(dict(k_rough=list(kr), k_occ=list(ko), **v))
        print(basis, S, history[-1], flush=True)
        if v["roundtrips_ok"] == v["roundtrips"] and v["first_attempt_failures"] <= MAX_FAIL:
            break
        # still failing end to end: lower the octave with the highest measured raw BER
        last = {ch: tuning[ch][-1]["ber"] for ch in tuning}
        cand = [("rough", i, b) for i, b in enumerate(last["rough"]) if kr[i] > 0] + \
               [("occ", i, b) for i, b in enumerate(last["occ"]) if ko[i] > 0]
        ch, i, _ = max(cand, key=lambda x: x[2])
        (kr if ch == "rough" else ko)[i] -= 1
        tuning[ch] += tune_channel(basis, S, kr, ko, ch, seeds)[:1]
    accepted = history[-1]["roundtrips_ok"] == history[-1]["roundtrips"] and history[-1]["first_attempt_failures"] <= MAX_FAIL
    return dict(basis=basis, size=S, measure=m, tuning=tuning, history=history, accepted=accepted, k_rough=kr, k_occ=ko,
                std_capacity_bytes=g.capacity(S, g.split_basis(basis)[0])["max_container_bytes"] - 2, seconds=round(time.time() - t))


def stats(args):
    basis, S, kr, ko = args
    g.register_preset_k(basis, S, kr, ko)
    # same statistic as app_tests.t_statistics, but with this preset's own honest covers
    from app_tests import _perm_test
    _, rr, oo, *_ = g._layout(S, basis)
    cap = g.capacity(S, basis)["max_container_bytes"]
    rng = np.random.default_rng(int(os.environ.get("STATSEED", 380)))

    def feats(chs):
        out = []
        for ch in chs:
            c = ch.astype(float)
            lap = np.abs(4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]).mean()
            h = np.bincount(ch.ravel(), minlength=256).astype(float); a, b = h[0::2], h[1::2]; mk = (a + b) > 0
            out += [c.mean(), c.std(), lap, float(np.sum((a[mk] - b[mk]) ** 2 / (a[mk] + b[mk])) / ch.size)]
        return out
    Cf, Gf, Lf = [], [], []
    for i in range(NSTAT):
        cov = [oo.to_u8(oo.render(rng.standard_normal(oo.n))), rr.to_u8(rr.render(rng.standard_normal(rr.n)))]
        Cf.append(feats(cov))
        key = f"s38-{i}"; rgb = g._encode_attempt(g.pack_container(rng.bytes(cap - 4), "", False), key, g._master(key),
                                                  int(rng.integers(0, 1 << 16)), S, basis)
        Gf.append(feats([rgb[:, :, 0], rgb[:, :, 1]]))
        cov2 = [oo.to_u8(oo.render(rng.standard_normal(oo.n))), rr.to_u8(rr.render(rng.standard_normal(rr.n)))]
        flat = np.concatenate([c.ravel() for c in cov2]); idx = rng.permutation(flat.size)[:cap * 8]
        flat[idx] = (flat[idx] & 0xFE) | rng.integers(0, 2, idx.size).astype(np.uint8)
        Lf.append(feats([flat[:S * S].reshape(S, S), flat[S * S:].reshape(S, S)]))
    C, G, L = map(np.array, (Cf, Gf, Lf))
    pg, ag = _perm_test(C, G, 1000, rng)
    pl, al = _perm_test(C, L, 1000, rng)
    return dict(basis=basis, size=S, images_per_class=NSTAT, max_auc_glc=round(float(ag.max()), 3), p_glc=round(pg, 4),
                max_auc_lsb_control=round(float(al.max()), 3), p_lsb_control=round(pl, 4))


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    bases = [g.join_basis(n, p) for p in g.PRESET_IDS if p != "standard" for n in g.NOISES]
    jobs = [(b, S) for S in SIZES for b in bases]
    with Pool(int(os.environ.get("NPROC", 3))) as pool:
        cal = pool.map(calibrate, jobs, chunksize=1)
    table = {}
    for c in cal:
        if c["accepted"]:
            table.setdefault(c["basis"], {})[str(c["size"])] = [c["k_rough"], c["k_occ"]]
    with open(g.PRESETS_FILE, "w", encoding="utf-8") as fh:
        json.dump({"note": "Calibrated bit loading of the experimental generator presets (orm_hbre.glc.PRESETS): "
                           "[roughness k of the 3 finest octaves, occlusion k of octaves 1..]. Written by "
                           "experiments/exp38_generator_presets.py; see experiments/results_glc/exp38_generator_presets.json.",
                   "k": table}, fh, indent=1)
    st_jobs = [(c["basis"], c["size"], c["k_rough"], c["k_occ"]) for c in cal if c["accepted"] and c["size"] in (128, 256)]
    with Pool(int(os.environ.get("NPROC", 3))) as pool:
        st = pool.map(stats, st_jobs, chunksize=1)
    for s in st:
        print("stats", s, flush=True)
    save("exp38_generator_presets.json", dict(presets={k: v for k, v in g.PRESETS.items()}, z=Z, max_first_attempt_failures=MAX_FAIL,
                                               calibration=cal, statistics=st))
    print("done")
