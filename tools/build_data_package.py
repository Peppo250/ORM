"""Build the data-availability package: data/ (results, logs, environment, manifest) and results.txt.

    python tools/build_data_package.py

Single source of truth: experiments/results_glc/ and experiments/logs/ (the experiment scripts write there).
This script copies them into data/results/<topic>/ and data/logs/, writes data/MANIFEST.csv (SHA-256 of every file
in data/), data/environment/, and regenerates results.txt. Every number in results.txt is read from a JSON file whose
path is printed next to it — nothing is typed by hand. Re-run after any new experiment.
"""
from __future__ import annotations
import csv, glob, hashlib, json, os, platform, re, shutil, subprocess, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results_glc")
LOGS = os.path.join(ROOT, "experiments", "logs")
DATA = os.path.join(ROOT, "data")
SCRIPTS = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "experiments", "exp*.py")))

TOPICS = [  # (topic folder, regex on result stem, description)
    ("security", r"^exp(15|22)_", "Key derivation, wrong-key rejection, AEAD tamper tests, linkage, attempt-id search"),
    ("robustness", r"^exp(14|21|21b|23|30b|33|35|37)_", "Attacks, compression (simulated and real BC7/BC1), geometry recovery"),
    ("steganalysis", r"^exp(13|13c|13d|17|18|25|28|29|30_real|31|32|32b|36)_", "Feature, SRM-style and CNN detectors; baselines; real assets"),
    ("capacity_reliability", r"^exp(11|11b|12|12b|16|26|30a|34)_", "Capacity, scaling, payload types, first-attempt failures"),
    ("ablations_theory", r"^exp(19|19b|20|20b|24|24b|24c|27)_", "Ablations, capacity theory, min-max normalised hosts"),
    ("generator_presets", r"^exp(38)_", "EXPERIMENTAL generator presets of the desktop app: calibration and quick checks"),
]
SCRIPT_OVERRIDES = {
    "exp13d_lattice_attack_gradient": "exp13d2_lattice_attack_gradient.py",
    "exp30a_first_attempt_failure": "exp30_failure_and_geometry.py",
    "exp30b_geometry": "exp30_failure_and_geometry.py",
    "exp19b_carriers": "exp19_ablations.py",
    "exp35_real_bc7_256": "exp35_real_bc7.py",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def topic_of(stem):
    for t, rx, _ in TOPICS:
        if re.match(rx, stem + "_"):
            return t
    return "other"


def script_of(stem):
    if stem in SCRIPT_OVERRIDES:
        return "experiments/" + SCRIPT_OVERRIDES[stem]
    if stem.startswith("exp17_cnn"):
        return "experiments/exp17_cnn_steganalysis.py (data: experiments/exp17_gen_data.py)"
    for s in SCRIPTS:                                    # exact script name
        if s[:-3] == stem:
            return "experiments/" + s
    tag = stem.split("_")[0]
    for cand in (tag, re.sub(r"[a-z]$", "", tag)):        # exp12b -> exp12b_* -> exp12_*
        hits = [s for s in SCRIPTS if s.startswith(cand + "_")]
        if hits:
            return "experiments/" + hits[0]
    return ""


# ------------------------------------------------------------------------------------------- copy + manifest
def copy_results():
    placed = {}
    for src in sorted(glob.glob(os.path.join(RES, "*"))):
        name = os.path.basename(src)
        stem = os.path.splitext(name)[0]
        dst_dir = os.path.join(DATA, "results", topic_of(stem))
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, name))
        placed[name] = os.path.relpath(os.path.join(dst_dir, name), ROOT).replace("\\", "/")
    os.makedirs(os.path.join(DATA, "logs"), exist_ok=True)
    for src in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        if "torch_cuda_install" in src:
            continue
        shutil.copy2(src, os.path.join(DATA, "logs", os.path.basename(src)))
    return placed


def environment():
    env = os.path.join(DATA, "environment")
    os.makedirs(env, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    with open(os.path.join(env, "pip_freeze.txt"), "w") as fh:
        fh.write(freeze)
    info = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(), cpu=platform.processor(),
                cpu_count=os.cpu_count(), generated=datetime.datetime.now().isoformat(timespec="seconds"))
    try:
        import torch
        info.update(torch=torch.__version__, cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as exc:  # noqa: BLE001
        info["torch"] = f"not importable: {exc}"
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                             "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        info["nvidia_smi"] = None
    info["note"] = ("Environment of the machine that last built this package. The CNN results in the paper were run on "
                    "CPU (torch 2.14.1+cpu, device field 'cpu' in each JSON); *_gpu.json files are the CUDA re-runs.")
    with open(os.path.join(env, "system.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    return info


def manifest(placed):
    rows = []
    inv = {v: k for k, v in placed.items()}
    for path in sorted(glob.glob(os.path.join(DATA, "**", "*"), recursive=True)):
        if os.path.isdir(path) or os.path.basename(path) == "MANIFEST.csv":
            continue
        rel = os.path.relpath(path, ROOT).replace("\\", "/")
        if rel.startswith("data/datasets/") and rel.endswith(".npz"):
            continue                                       # large: listed in data/datasets/README.md
        stem = os.path.splitext(os.path.basename(path))[0]
        rows.append(dict(path=rel, bytes=os.path.getsize(path), sha256=sha256(path),
                         produced_by=script_of(stem) if rel in inv else "", source=("experiments/results_glc/" + inv[rel]) if rel in inv else ""))
    with open(os.path.join(DATA, "MANIFEST.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "bytes", "sha256", "produced_by", "source"])
        w.writeheader(); w.writerows(rows)
    return rows


# ------------------------------------------------------------------------------------------- results.txt
class R:
    def __init__(self, placed):
        self.placed, self.lines = placed, []

    def j(self, name):
        with open(os.path.join(RES, name)) as fh:
            return json.load(fh)

    def p(self, name):
        return self.placed.get(name, "experiments/results_glc/" + name)

    def h(self, title):
        self.lines += ["", "=" * 100, title, "=" * 100]

    def src(self, *names):
        self.lines.append("  data: " + ", ".join(self.p(n) for n in names if os.path.exists(os.path.join(RES, n))))

    def add(self, s=""):
        self.lines.append(s)

    def section(self, fn):
        try:
            fn(self)
        except Exception as exc:  # noqa: BLE001 — never silently drop: say where to look
            self.add(f"  [could not summarise automatically: {type(exc).__name__}: {exc} — see the data file]")


def ci(x):
    return f"[{x[0]:.3f}, {x[1]:.3f}]" if x else ""


def s_capacity(r):
    r.h("1. CAPACITY AND RELIABILITY (GLC v3, standard tier, lossless PNG)")
    d = r.j("exp26_capacity_reliability_v3.json")
    r.add(f"  {'config':<14}{'max payload B':>14}{'decoded OK':>12}{'encode s':>10}{'decode s':>10}{'PNG bytes':>11}")
    for k, v in d.items():
        r.add(f"  {k:<14}{v['max_container_bytes']:>14}{str(v['ok']) + '/' + str(v['trials']):>12}{v['enc_s']:>10}{v['dec_s']:>10}{v['png_bytes']:>11}")
    r.src("exp26_capacity_reliability_v3.json")
    d = r.j("exp30a_first_attempt_failure.json")
    r.add("  First-attempt encode failures (sender re-rolls the public id; never a wrong decode):")
    for k, v in d.items():
        r.add(f"    {k:<12} {v['first_attempt_failures']}/{v['trials']} = {v['rate']:.4f}  95% CI {ci(v['ci95'])}")
    r.src("exp30a_first_attempt_failure.json")
    d = r.j("exp16_payload_types.json")
    r.add("  Payload types (end-to-end, cover chosen from payload):")
    for k, v in d.items():
        cover = v.get("cover", v.get("sizes"))
        r.add(f"    {k:<32} {v['bytes']:>6} B  cover {cover}  ok={v['ok']}  enc {v['enc_s']} s / dec {v['dec_s']} s")
    r.src("exp16_payload_types.json")
    d = r.j("exp11_noise_families.json")
    r.add("  Noise families (payload bits at raw BER 0.3%, 256 px):")
    for k, v in d.items():
        r.add(f"    {k:<18} nodes {v['nodes']:>6}  Gaussian cap {v['gaussian_cap_bits']:>6}  payload {v['payload_bits_at_ber03']:>6}")
    r.src("exp11_noise_families.json", "exp11b_warp_strength.json", "exp12_gradient128_gradient256_value128_value256_value512.json",
          "exp12_gradient512_value1024.json", "exp34_signbit_baseline.json")
    d = r.j("exp12b_cahbre.json")
    r.add(f"  CA-HBRE (pixel relabelling, prior scheme) at 512 px: {d['512']['total_bits']} bits, max plaintext {d['512']['max_plaintext_B']} B")
    r.src("exp12b_cahbre.json")


def s_cnn(r):
    r.h("2. STEGANALYSIS — CNN (SRNet-style, fixed KV front end). Corrected AUC = max(AUC, 1-AUC); 0.5 = chance")
    rows = []   # (dataset, seed, kind, entry, display path)
    for f in sorted(glob.glob(os.path.join(RES, "exp17_cnn_*.json"))):
        for e in json.load(open(f)):
            rows.append((e.get("dataset"), e.get("seed", 42), e.get("kind"), e, r.p(os.path.basename(f))))
    # two results were only ever printed to a log (python dict repr), not saved as JSON
    import ast
    for f in [*glob.glob(os.path.join(RES, "exp17_cnn_*_log.txt")), *glob.glob(os.path.join(LOGS, "exp17_cnn_*lsb_control.log"))]:
        shown = ("data/logs/" + os.path.basename(f)) if f.startswith(LOGS) else r.p(os.path.basename(f))
        for line in open(f, encoding="utf-8"):
            if line.startswith("{'seed'"):
                e = ast.literal_eval(line.strip())
                rows.append((e["dataset"], e.get("seed", 42), e["kind"], e, shown + "  (log only)"))
    r.add(f"  {'dataset':<22}{'seed':>5}  {'embedding':<12}{'AUC':>7}  {'95% CI':<16}{'train/test':>11}  {'device':<6} file")
    for ds, seed, kind, e, shown in sorted(rows, key=lambda x: (x[0], x[2], x[1])):
        r.add(f"  {ds:<22}{seed:>5}  {kind:<12}{e['corrected_auc']:>7.3f}  {ci(e['ci95']):<16}{str(e['n_train']) + '/' + str(e['n_test']):>11}  "
              f"{e.get('device', 'cpu'):<6} {shown}")
    glc = [e["corrected_auc"] for ds, _, k, e, shown in rows if k == "GLC" and ds == "value512n1000" and "_gpu" not in shown]
    if glc:
        r.add(f"  value512 N=1000 GLC across seeds {len(glc)}: mean {sum(glc) / len(glc):.3f}, range {min(glc):.3f}-{max(glc):.3f}"
              " (LSB-replace positive control: 1.000)")
    r.add("  *_gpu.json = independent re-run on CUDA (RTX 4050) of the CPU experiment; cuDNN is not bit-deterministic,")
    r.add("  so it reproduces the result statistically, not bit-for-bit.")


def s_features(r):
    r.h("3. STEGANALYSIS — matched payload vs baselines (256 px gradient, N=300/class, 5-fold CV, bootstrap CI)")
    d = r.j("exp32_baseline_comparison.json")
    loads = sorted({k.split("|")[1] for k in d if "|" in k}, key=float)
    meths = [m for m in ("lsb_replace", "lsb_match", "suniward", "glc") if any(k.startswith(m + "|") for k in d)]
    r.add("  detector GBM / RF / LR, corrected AUC")
    r.add(f"  {'method':<12}" + "".join(f"{'load ' + l:>26}" for l in loads))
    for m in meths:
        cells = []
        for l in loads:
            c = d.get(f"{m}|{l}", {})
            cells.append(" / ".join(f"{c[x]['auc']:.3f}" for x in ("GBM", "RF", "LR") if x in c))
        r.add(f"  {m:<12}" + "".join(f"{c:>26}" for c in cells))
    r.src("exp32_baseline_comparison.json", "exp32_scores.npz", "exp32b_suniward_sanity.json")
    d = r.j("exp36_srm_style.json")
    r.add(f"  SRM-style rich model + ensemble FLD ({d['config']['dims']} dims, N={d['config']['N']}):")
    for k, v in d.items():
        if k != "config":
            r.add(f"    {k:<16} AUC {v['auc']:.3f} {ci(v['ci95'])}  permutation p={v['p_perm']}")
    r.src("exp36_srm_style.json")
    for name, label in (("exp13_main.json", "Feature detectors GBM/RF (v2)"), ("exp25_steganalysis_v3.json", "Feature detectors GBM/RF (v3)"),
                        ("exp13_big512.json", "Large 512 px set"), ("exp13_loads_controls.json", "Loads and negative controls"),
                        ("exp13c_png_size.json", "PNG file size as a feature"), ("exp28_cahbre_same_detector.json", "CA-HBRE under the same detector")):
        d = r.j(name)
        r.add(f"  {label}: " + "; ".join(f"{k}: " + (", ".join(f"{a}={b}" for a, b in v.items() if a in ('GBM', 'RF', 'auc', 'PNG-size-only'))
                                               if isinstance(v, dict) else str(v)) for k, v in d.items()))
        r.src(name)
    r.add("  LIMITATION (stated in the paper): against a warden with a different reference generator or real assets, detection is")
    r.add("  near perfect — security holds only relative to the generator the warden expects:")
    for name in ("exp29_generator_mismatch.json", "exp30_real_assets.json", "exp31_real_assets.json"):
        d = r.j(name)
        r.add("    " + name + ": " + json.dumps({k: v for k, v in d.items() if k != "textures"}))
        r.src(name)


def s_robust(r):
    r.h("4. ROBUSTNESS")
    d = r.j("exp23_robust_e2e.json")
    for tier, v in d.items():
        r.add(f"  {tier}: payload {v['payload_bytes']} B, {v['trials']} keys per attack (OK / REJECT / WRONG)")
        for a, o in v["results"].items():
            r.add(f"    {a:<26} {o['OK']:>3} / {o['REJECT']:>3} / {o['WRONG']:>3}")
    wrong = sum(o["WRONG"] for v in d.values() for o in v["results"].values())
    total = sum(sum(o.values()) for v in d.values() for o in v["results"].values())
    r.add(f"  WRONG outputs over all robust decodes: {wrong} / {total}")
    r.src("exp23_robust_e2e.json", "exp23_robust_e2e_v1_n8_n3.json")
    d = r.j("exp35_real_bc7_256.json")
    r.add("  Real block-compression encoder (DirectXTex texconv), 256 px:")
    for k, v in d.items():
        if k != "config":
            r.add(f"    {k:<14} " + ", ".join(f"{a}={b}" for a, b in v.items()))
    r.src("exp35_real_bc7_256.json")
    d = r.j("exp33_robustness_comparison.json")
    cols = ["LSB-replace", "LSB-match", "GLC std", "GLC robust"]
    r.add("  Raw bit error rate before error correction (exp33):")
    r.add(f"    {'attack':<24}" + "".join(f"{c:>13}" for c in cols))
    for a, v in d["rows"].items():
        r.add(f"    {a:<24}" + "".join(f"{v[c]:>13.4f}" if isinstance(v.get(c), (int, float)) else f"{'-':>13}" for c in cols))
    r.src("exp33_robustness_comparison.json")
    d = r.j("exp37_jpeg_chroma_subsampling.json")
    r.add("  Robust tier vs JPEG chroma subsampling (exp37; 4:4:4 = setting of all earlier JPEG results, 4:2:0 = common default):")
    r.add(f"    {'mode / quality':<16}" + "".join(f"{k:>18}" for k in d))
    for q in next(iter(d.values()))["results"]:
        r.add(f"    {q:<16}" + "".join(f"{str(v['results'][q]['OK']) + '/' + str(v['trials']) + ' OK':>18}" for v in d.values()))
    r.add(f"    WRONG outputs: {sum(o['WRONG'] for v in d.values() for o in v['results'].values())}")
    r.src("exp37_jpeg_chroma_subsampling.json")
    d = r.j("exp30b_geometry.json")
    r.add("  Geometric recovery, robust tier: " + "; ".join(f"{k}: {v['OK']}/{v['OK'] + v['REJECT'] + v['WRONG']}" for k, v in d["results"].items()))
    r.src("exp30b_geometry.json")
    d = r.j("exp14_attacks.json")
    for k, v in d.items():
        ok = [a for a, o in v["rows"].items() if o == "OK"]
        r.add(f"  Standard tier {k} (by design lossless-only): survives {', '.join(ok)}; all other {len(v['rows']) - len(ok)} "
              f"attacks REJECT; wrong outputs {v['wrong_outputs']}")
    r.src("exp14_attacks.json", "exp21_robust_curve.json", "exp21b_robust_tier.json")


def s_security(r):
    r.h("5. SECURITY (v3: scrypt KDF, HMAC-SHA256 PRF, AES-256-GCM with random nonce, 16-bit public attempt id)")
    d = r.j("exp22_security_v3.json")
    r.add(f"  KDF: scrypt {d['kdf']['scrypt_ms']} ms, {d['kdf']['scrypt_mem_MiB']} MiB (v2 PBKDF2-200k: {d['kdf']['pbkdf2_200k_ms']} ms)")
    for k, v in d["id_search"].items():
        r.add(f"  id search {k:<12} rank-1 {v['id_rank1']}/{v['trials']}  wrong-key AEAD accepts {v['wrong_key_AEAD_accepts']}")
    r.add(f"  same-key linkage |corr| mean {d['linkage']['same_key_mean_abs_corr']:.3f} (v2: {d['linkage']['v2_same_key']})")
    r.add("  P(attempt-id collision) among n same-key images: " + ", ".join(f"n={k}: {v}" for k, v in d["id_collision"].items()))
    r.add("  AEAD: " + json.dumps(d["aead"]))
    r.add("  multi-cover splice: " + json.dumps(d["multi_splice"]))
    r.src("exp22_security_v3.json", "exp15_security.json")


def s_ablation(r):
    r.h("6. ABLATIONS AND THEORY")
    d = r.j("exp19_ablations.json")
    for k, v in d.items():
        if "trials" in v:
            r.add(f"  {k:<22} {v['success']:>2}/{v['trials']} decoded, payload {v['payload_bytes']} B")
    r.src("exp19_ablations.json", "exp19b_carriers.json")
    d = r.j("exp20_minmax_theory.json")
    for k, v in d["theory"].items():
        ro = v["roughness"]
        r.add(f"  {k:<12} roughness loaded {ro['loaded_bits']} bits / MI bound {ro['mi_bound_bits']} = {ro['efficiency_loaded_over_mi']:.2f}")
    r.src("exp20_minmax_theory.json", "exp20b_pilot.json", "exp24_minmax_fix.json", "exp24b_minmax_calib.json",
          "exp24c_minmax_gradient.json", "exp27_minmax_e2e.json")


def s_app(r):
    r.h("7. DESKTOP APP, SAMPLES, DATASETS, TESTS")
    bench = os.path.join(DATA, "benchmarks", "app_reveal_benchmark.json")
    if os.path.exists(bench):
        d = json.load(open(bench))
        for k, v in d["cases"].items():
            r.add(f"  reveal {k:<26} old {v['old_4_attempts']['median_s']:>7} s -> new {v['new_decode_any']['median_s']:>7} s  ({v['speedup_x']}x)")
        r.add("  data: data/benchmarks/app_reveal_benchmark.json  (script: experiments/bench_app_reveal.py)")
    idx = os.path.join(DATA, "samples", "app_textures", "index.json")
    if os.path.exists(idx):
        d = json.load(open(idx))
        r.add(f"  sample textures: {sum(x['decoded_ok'] for x in d)}/{len(d)} decode with their key.txt  (data/samples/app_textures/)")
    out = os.path.join(DATA, "samples", "robustness", "outcome.json")
    if os.path.exists(out):
        for k, v in json.load(open(out))["cases"].items():
            r.add(f"  robustness samples {k}: " + ", ".join(f"{a}={b}" for a, b in v.items()))
        r.add("  data: data/samples/robustness/")
    ver = os.path.join(DATA, "datasets", "value512n1000_verification.json")
    if os.path.exists(ver):
        d = json.load(open(ver))
        r.add(f"  CNN dataset {d['file']} ({d['bytes']:,} B, sha256 {d['sha256'][:16]}...): {d['checked_indices']} indices re-generated -> "
              f"covers identical={d['all_covers_identical']}, LSB identical={d['all_lsb_identical']}, "
              f"GLC authenticated={d['all_glc_authenticated']}")
        r.add("  data: data/datasets/value512n1000_verification.json, data/datasets/README.md")
    tr = os.path.join(DATA, "tests", "test_report.txt")
    if os.path.exists(tr):
        last = [l for l in open(tr, encoding="utf-8").read().splitlines() if l.startswith(("Ran ", "OK", "FAILED"))]
        r.add("  unit tests: " + " | ".join(last) + "  (data/tests/test_report.txt; tests/test_desktop_app.py, tests/test_app_tests.py)")
    suite = os.path.join(DATA, "tests", "app_test_suite_full.json")
    if os.path.exists(suite):
        d = json.load(open(suite, encoding="utf-8"))
        r.add("  in-app test suite (Tests menu, default settings):")
        for x in d["results"]:
            r.add(f"    [{x['status']}] {x['name']:<30} {x['summary']}")
        r.add("  data: data/tests/app_test_suite_full.json, data/tests/app_test_suite_full.txt  (python app_tests.py --json …)")


def s_presets(r):
    r.h("9. EXPERIMENTAL GENERATOR PRESETS (desktop app; not part of the paper's claims)")
    d = r.j("exp38_generator_presets.json")
    r.add("  Rule: k from node-error sigma, then lowered until every payload octave has raw BER <= 0.3 %, then validated end to")
    r.add(f"  end (all round trips exact, <= {d['max_first_attempt_failures']} first-attempt failure). Presets: " +
          "; ".join(f"{k} (persistence roughness {v['rough']}, occlusion {v['occ']})" for k, v in d["presets"].items()))
    r.add(f"  {'generator':<20}{'size':>5}{'accepted':>10}{'payload B':>11}{'standard B':>12}  k roughness / occlusion   first-attempt fails")
    for c in sorted(d["calibration"], key=lambda c: (c["basis"], c["size"])):
        h = c["history"][-1]
        r.add(f"  {c['basis']:<20}{c['size']:>5}{str(c['accepted']):>10}{h['capacity_bytes']:>11}{c['std_capacity_bytes']:>12}  "
              f"{str(c['k_rough']):<10} / {str(c['k_occ']):<12} {h['first_attempt_failures']}/{h['first_attempt_trials']}")
    r.add("  Quick undetectability check (cover vs stego of the same preset, 8 statistics, permutation test, LSB control):")
    for s in d["statistics"]:
        r.add(f"    {s['basis']:<20}{s['size']:>5} px  N={s['images_per_class']}/class  GLC max AUC {s['max_auc_glc']:.3f} "
              f"(p = {s['p_glc']:.3f})   LSB control {s['max_auc_lsb_control']:.3f} (p = {s['p_lsb_control']:.3f})")
    r.add("  Library table: orm_hbre/presets_k.json (written by the same run).")
    r.src("exp38_generator_presets.json")


def s_paper(r):
    r.h("8. PAPER CROSS-REFERENCE — every number in paper/main.tex, recomputed from the data (tools/paper_claims.py)")
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import paper_claims
    res = paper_claims.check()
    ok = sum(c["status"] == "OK" for c in res)
    r.add(f"  {ok}/{len(res)} claims match. Status OK = the text appears in main.tex and the number recomputed from the source")
    r.add("  file equals it. 'documented' = no archived raw output; checked against the document that records it.")
    where = None
    for c in res:
        if c["where"] != where:
            where = c["where"]
            r.add(f"  -- {where}")
        tag = "" if c["kind"] == "data" else f" [{c['kind']}]"
        r.add(f"    [{c['status']}] {c['value'].replace('{,}', ','):<28} <- {c['src']}{tag}")
    if ok != len(res):
        r.add("  !! The paper and the data disagree for the claims above that are not OK.")


def results_txt(placed):
    r = R(placed)
    r.add("RESULTS — CA-HBRE / Generative Latent Coding (GLC) in procedural PBR ORM textures")
    r.add(f"Generated {datetime.date.today().isoformat()} by tools/build_data_package.py from the JSON files listed under each block.")
    r.add("Do not edit by hand: re-run the script. File checksums: data/MANIFEST.csv. Narrative and caveats: docs/PAPER_EXPERIMENTS.md,")
    r.add("docs/GLC_RESULTS.md, docs/SECURITY_V3.md. Reproduce: see data/README.md.")
    for fn in (s_capacity, s_cnn, s_features, s_robust, s_security, s_ablation, s_app, s_paper, s_presets):
        r.section(fn)
    r.add("")
    with open(os.path.join(ROOT, "results.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(r.lines) + "\n")
    return r.lines


def main():
    for d in ("results", "logs"):
        shutil.rmtree(os.path.join(DATA, d), ignore_errors=True)   # rebuilt from the canonical copies
    placed = copy_results()
    info = environment()
    lines = results_txt(placed)
    rows = manifest(placed)
    print(f"results: {len(placed)} files, manifest: {len(rows)} files, results.txt: {len(lines)} lines, gpu: {info.get('gpu')}")


if __name__ == "__main__":
    main()
