"""Paper <-> data cross-reference: every number in paper/main.tex, recomputed from the result files.

    python tools/paper_claims.py            # check; exit code 1 if any claim fails
Used by tools/build_data_package.py to write section 8 of results.txt.

Each claim has:
    where   place in the paper (section / table)
    paper   the exact LaTeX text that must appear in paper/main.tex
    value   the same number(s) recomputed from the data and formatted as the paper prints them; must occur inside `paper`
    src     the file(s) the value comes from
Claims of kind "documented" have no archived raw result file; they are checked against the document that records them.
"""
from __future__ import annotations
import json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results_glc")
TEX = os.path.join(ROOT, "paper", "main.tex")


def J(name):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        return json.load(fh)


def suite():
    p = os.path.join(ROOT, "data", "tests", "app_test_suite_full.json")
    with open(p, encoding="utf-8") as fh:
        return {r["test_id"]: r for r in json.load(fh)["results"]}


def th(n: int) -> str:                    # 15073 -> 15{,}073 (LaTeX thousands)
    return f"{n:,}".replace(",", "{,}")


def _r(x, d):                             # round half up on the stored decimal value (0.0455 -> 0.046), as printed in the paper
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def f2(x): return _r(x, 2)
def f3(x): return _r(x, 3)
def p_(x): return (_r(x, 3) if x < 0.1 else _r(x, 2)).lstrip("0")      # paper style: .69, .046
def ci_(c): return f"[{f3(c[0]).lstrip('0')}, {f3(c[1]).lstrip('0')}]"
def pct(x, d=0): return f"{100 * x:.{d}f}"


def cnn(dataset, kind="GLC", seed=None, device="cpu"):
    import glob
    for f in sorted(glob.glob(os.path.join(RES, "exp17_cnn_*.json"))):
        for e in json.load(open(f)):
            if e["dataset"] == dataset and e["kind"] == kind and e.get("device", "cpu") == device \
                    and (seed is None or e.get("seed", 42) == seed):
                return e, os.path.basename(f)
    import ast                                                      # two results were only printed to a log
    logs = {("gradient128", "GLC", 1): os.path.join(RES, "exp17_cnn_seed1_gradient128_log.txt"),
            ("value512n1000", "LSB-replace", 42): os.path.join(ROOT, "experiments", "logs", "exp17_cnn_value512n1000_seed42_lsb_control.log")}
    f = logs.get((dataset, kind, 42 if seed is None else seed))
    if f and device == "cpu":
        line = next(l for l in open(f, encoding="utf-8") if l.startswith("{'seed'"))
        return ast.literal_eval(line.strip()), os.path.basename(f)
    raise KeyError((dataset, kind, seed, device))


def claims():
    C = []

    def add(where, paper, value, *src, kind="data"):
        C.append(dict(where=where, paper=paper, value=value, src=", ".join(src), kind=kind))

    # ---------------------------------------------------------------- capacity
    e26 = J("exp26_capacity_reliability_v3.json")
    for b, s in (("gradient", 128), ("gradient", 256), ("gradient", 512), ("value", 256), ("value", 512)):
        n = e26[f"{b}{s}"]["payload_bytes"]
        add("Table capacity", f"{b} & {s} & {th(n)} & {f3(8 * n / s / s)}", f"{th(n)} & {f3(8 * n / s / s)}",
            "exp26_capacity_reliability_v3.json")
    cap = {(r["tier"], r["basis"], r["size"]): r["payload_bytes"] for r in suite()["capacity"]["details"]["rows"]}
    n = cap[("std", "value", 1024)]
    add("Table capacity", f"value & 1024 & {th(n)} & {f3(8 * n / 1024 / 1024)}", th(n),
        "data/tests/app_test_suite_full.json (capacity test = glc.capacity)")
    e23 = J("exp23_robust_e2e.json")
    for s in (256, 512):
        n = e23[f"robust{s}"]["payload_bytes"]
        add("Table capacity", f"gradient, robust tier & {s} & {n} & {f3(8 * n / s / s)}", str(n), "exp23_robust_e2e.json")
    n = J("exp27_minmax_e2e.json")["gradient256"]["payload_bytes"]
    add("Table capacity", f"gradient, min--max tier & 256 & {th(n)} & {f3(8 * n / 256 / 256)}", th(n), "exp27_minmax_e2e.json")
    g512, cah = e26["gradient512"]["payload_bytes"], J("exp12b_cahbre.json")
    add("Sec. capacity", f"carries {th(g512)} bytes, 0.46 bits per pixel, which is {g512 / cah['512']['max_plaintext_B']:.1f} times "
        f"what CA-HBRE manages at the same size ({th(cah['512']['max_plaintext_B'])} bytes)",
        f"{g512 / cah['512']['max_plaintext_B']:.1f}", "exp26_capacity_reliability_v3.json", "exp12b_cahbre.json")
    add("Sec. capacity", "At 256 px, CA-HBRE has no usable payload", "no usable payload" if cah["256"]["max_plaintext_B"] == 0 else "??",
        "exp12b_cahbre.json")
    raw = J("exp12_gradient128_gradient256_value128_value256_value512.json")["gradient256"]["capacity"]["raw_bits"]
    add("Sec. capacity", f"puts {th(raw)} raw bits through the channel", th(raw), "exp12_gradient128_..._value512.json")
    th20 = J("exp20_minmax_theory.json")["theory"]
    ge = [th20[k]["roughness"]["efficiency_loaded_over_mi"] for k in ("gradient128", "gradient256")]
    ve = th20["value256"]["roughness"]["efficiency_loaded_over_mi"]
    rng = f"{pct(min(ge))}--{pct(max(ge))}"
    add("Sec. capacity", f"reaches {rng}\\% of the log-determinant", rng, "exp20_minmax_theory.json")
    add("Contributions", f"reaches {rng}\\% of the Gaussian information bound", rng, "exp20_minmax_theory.json")
    add("Sec. capacity", f"about {pct(round(ve, 1))}\\% with value noise", pct(round(ve, 1)), "exp20_minmax_theory.json")
    rt = f"{e26['gradient512']['ok']} of {e26['gradient512']['trials']} (512-px gradient)"
    add("Sec. capacity", f"{e26['gradient128']['ok']} of {e26['gradient128']['trials']} (128-px gradient), {e26['value128']['ok']} of "
        f"{e26['value128']['trials']} (128-px value), {e26['gradient256']['ok']} of {e26['gradient256']['trials']} and "
        f"{e26['value256']['ok']} of {e26['value256']['trials']} (256 px), {e26['value512']['ok']} of {e26['value512']['trials']} "
        f"(512-px value) and {e26['gradient512']['ok']} of {e26['gradient512']['trials']} (512-px gradient)", rt,
        "exp26_capacity_reliability_v3.json")
    g = e26["gradient512"]
    add("Sec. capacity", f"about {round(g['enc_s'])} s to encode and {round(g['dec_s'])} s to decode on the two-core container, with "
        f"{g['rss_mb'] * 1024 * 1024 / 1e9:.1f} GB of peak memory", f"{g['rss_mb'] * 1024 * 1024 / 1e9:.1f} GB",
        "exp26_capacity_reliability_v3.json")
    add("Abstract", "carries about 15 kilobytes", str(round(g512 / 1000)), "exp26_capacity_reliability_v3.json")
    add("Conclusion", "carries up to 15 kilobytes", str(round(g512 / 1000)), "exp26_capacity_reliability_v3.json")

    # ---------------------------------------------------------------- method / security
    e19 = J("exp19_ablations.json")
    add("Sec. bit loading", f"drove all {e19['bit-loading k+1']['trials']} test keys to failure",
        str(e19["bit-loading k+1"]["trials"]) if e19["bit-loading k+1"]["success"] == 0 else "??", "exp19_ablations.json")
    loss = pct(1 - e19["bit-loading k-1"]["payload_bytes"] / e19["full pipeline"]["payload_bytes"])
    add("Sec. bit loading", f"lowering it by one cost {loss}\\% of the payload", loss, "exp19_ablations.json")
    add("Sec. ablation", f"Dropping one bit per node loses {loss}\\% of the payload", loss, "exp19_ablations.json")
    e22 = J("exp22_security_v3.json")
    ms = e22["kdf"]["scrypt_ms"] / 1000
    add("Sec. keyed container", f"about {e22['kdf']['scrypt_mem_MiB']} MiB and {f2(ms)} s per guess on one core", f2(ms),
        "exp22_security_v3.json")
    lk = e22["linkage"]
    nimg = int((1 + (1 + 8 * lk["pairs"]) ** 0.5) / 2)
    add("Sec. keyed container", f"fell from {f3(lk['v2_same_key'])} without the identifier to {f3(lk['same_key_mean_abs_corr'])} with it "
        f"({'ten' if nimg == 10 else nimg} images, maximum {f3(lk['same_key_max_abs_corr'])})", f3(lk["same_key_mean_abs_corr"]),
        "exp22_security_v3.json")
    e30a = J("exp30a_first_attempt_failure.json")
    s = (f"{e30a['gradient128']['first_attempt_failures']} of {e30a['gradient128']['trials']} first attempts failed for 128-px gradient "
         f"noise, {e30a['value128']['first_attempt_failures']} of {e30a['value128']['trials']} ({pct(e30a['value128']['rate'], 1)}\\%) for "
         f"128-px value noise, {e30a['value256']['first_attempt_failures']} of {e30a['value256']['trials']} "
         f"({pct(e30a['value256']['rate'], 1)}\\%) for 256-px value noise, and {e30a['gradient256']['first_attempt_failures']} of "
         f"{e30a['gradient256']['trials']} for 256-px gradient noise")
    add("Sec. security (re-roll)", s, f"{e30a['value128']['first_attempt_failures']} of {e30a['value128']['trials']}",
        "exp30a_first_attempt_failure.json")
    add("Sec. security (integrity)", f"All {e22['aead']['bitflips_rejected']} single-bit flips we tried were rejected",
        str(e22["aead"]["bitflip_positions"]) if e22["aead"]["bitflips_rejected"] == e22["aead"]["bitflip_positions"] else "??",
        "exp22_security_v3.json")
    nwk = sum(v["trials"] for v in e22["id_search"].values())
    acc = sum(v["wrong_key_AEAD_accepts"] for v in e22["id_search"].values())
    add("Sec. security (key entropy)", f"In {nwk} wrong-key trials the tag accepted none", str(nwk) if acc == 0 else "??", "exp22_security_v3.json")
    add("Sec. security tests", f"In {nwk} wrong-key trials no authenticated decode succeeded", str(nwk) if acc == 0 else "??", "exp22_security_v3.json")
    v = e22["id_search"]["value128"]
    add("Sec. security (key entropy)", f"let {v['wrong_keys_with_candidate_after_precheck']} of {v['trials']} wrong keys through on "
        f"128-px value noise", f"{v['wrong_keys_with_candidate_after_precheck']} of {v['trials']}", "exp22_security_v3.json")
    e14 = J("exp14_attacks.json")
    nops = len(next(iter(e14.values()))["rows"])
    nd = sum(len(x["rows"]) for x in e14.values())
    wrong = sum(x["wrong_outputs"] for x in e14.values())
    add("Sec. security tests", f"Across {nops} transformations at 256 px (two bases, {nd} decodes), no tampered image produced a wrong message",
        f"{nd} decodes" if wrong == 0 else "??", "exp14_attacks.json")

    # ---------------------------------------------------------------- steganalysis
    e32 = J("exp32_baseline_comparison.json")
    bits = e32["config"]["cap_bits"]
    add("Sec. setup", f"which is {th(bits)} bits or {f3(bits / (2 * 256 * 256))} bits per pixel", f3(bits / (2 * 256 * 256)),
        "exp32_baseline_comparison.json")
    for L, lab in (("0.1", "10"), ("0.25", "25"), ("0.5", "50"), ("1.0", "100")):
        cells = " & ".join(f"{f3(e32[f'glc|{L}'][d]['auc'])} {ci_(e32[f'glc|{L}'][d]['ci95'])} ({p_(e32[f'glc|{L}'][d]['p_perm'])})"
                           for d in ("GBM", "RF", "LR"))
        add("Table glcauc", f"{lab}\\% & {cells}", cells, "exp32_baseline_comparison.json")
    glc = [e32[f"glc|{L}"][d] for L in ("0.1", "0.25", "0.5", "1.0") for d in ("GBM", "RF", "LR")]
    np11 = sum(c["p_perm"] > 0.11 for c in glc)
    add("Sec. steganalysis", f"exceeds 0.11 in {np11} of 12 cells", str(np11), "exp32_baseline_comparison.json")
    lows = [c["ci95"][0] for c in glc]
    add("Sec. steganalysis", f"lower ends {f3(min(lows))} to {f3(max(lows))}", f"{f3(min(lows))} to {f3(max(lows))}", "exp32_baseline_comparison.json")
    lr = e32["glc|0.1"]["LR"]
    add("Sec. steganalysis", f"$\\mathrm{{AUC}}={f3(lr['auc'])}$, $p={f3(lr['p_perm'])}$", f3(lr["auc"]), "exp32_baseline_comparison.json")
    diffs = [v["mean_diff"] for v in e32["pairwise_baseline_minus_glc_AUC"].values()]
    allex = all(v["ci95"][0] > 0 for v in e32["pairwise_baseline_minus_glc_AUC"].values())
    add("Sec. steganalysis", f"lies between {f2(min(diffs))} and {f2(max(diffs))} AUC", f"{f2(min(diffs))} and {f2(max(diffs))}" if allex else "??",
        "exp32_baseline_comparison.json")
    sb = J("exp32b_suniward_sanity.json")
    c1, n1, n2 = sb["clean|0.1"], sb["noisy|0.1"], sb["noisy|0.25"]
    add("Sec. steganalysis (S-UNIWARD)", f"It changes {pct(c1['change_rate'], 2)}\\% of pixels at the 10\\% load, against "
        f"{pct(c1['lsb_match_change_rate'], 2)}\\% for LSB matching", pct(c1["change_rate"], 2), "exp32b_suniward_sanity.json")
    add("Sec. steganalysis (S-UNIWARD)", f"({f2(c1['residual_at_changed'])} against {f2(c1['residual_mean'])})", f2(c1["residual_at_changed"]),
        "exp32b_suniward_sanity.json")
    add("Sec. steganalysis (S-UNIWARD)", f"(AUC {f3(c1['auc_LR_suniward'])} and {f2(c1['auc_LR_nonadaptive_same_rate'])} for a "
        f"logistic-regression detector on {sb['config']['N']} images per class)", f3(c1["auc_LR_suniward"]), "exp32b_suniward_sanity.json")
    add("Sec. steganalysis (S-UNIWARD)", f"{pct(c1['cover_zero_hdiff_frac'])}\\% of horizontal neighbour differences are exactly zero",
        pct(c1["cover_zero_hdiff_frac"]), "exp32b_suniward_sanity.json")
    nz = [n1["auc_LR_suniward"], n2["auc_LR_suniward"]]
    add("Sec. steganalysis (S-UNIWARD)", f"detection fell only to {f2(min(nz))}--{f2(max(nz))}", f"{f2(min(nz))}--{f2(max(nz))}",
        "exp32b_suniward_sanity.json")
    e36 = J("exp36_srm_style.json")
    add("Sec. steganalysis (SRM)", f"The reduced rich model with {th(e36['config']['dims'])} features", th(e36["config"]["dims"]), "exp36_srm_style.json")
    g36 = [e36[f"glc|{L}"] for L in ("0.1", "0.25", "0.5", "1.0")]
    s = ", ".join(f3(x["auc"]) for x in g36[:3]) + ", and " + f3(g36[3]["auc"])
    add("Sec. steganalysis (SRM)", f"and {s} for GLC", s, "exp36_srm_style.json")
    lo36 = [x["ci95"][0] for x in g36]
    add("Sec. steganalysis (SRM)", f"intervals start at {f3(min(lo36))}--{f3(max(lo36))}, $p\\ge{f2(min(x['p_perm'] for x in g36))}$",
        f"{f3(min(lo36))}--{f3(max(lo36))}", "exp36_srm_style.json")
    lm, su = e36["lsb_match|0.25"]["auc"], e36["suniward|0.25"]["auc"]
    add("Sec. steganalysis (SRM)", f"corrected AUC of {f3(lm)} for LSB matching and for the simulated S-UNIWARD embedder", f3(su),
        "exp36_srm_style.json")
    e28, big = J("exp28_cahbre_same_detector.json"), J("exp13_big512.json")["big_gradient512"]
    add("Sec. steganalysis (CA-HBRE)", f"with a {th(e28['payload_bytes'])}-byte payload and {e28['N']} + {e28['N']} images, our earlier "
        f"modification-based scheme gives {f3(e28['GBM'])} (gradient boosting) and {f3(e28['RF'])} (random forest)", f3(e28["GBM"]),
        "exp28_cahbre_same_detector.json")
    add("Sec. steganalysis (CA-HBRE)", f"gives {f3(big['GBM'])} and {f3(big['RF'])}", f3(big["GBM"]), "exp13_big512.json")
    m512 = J("exp13_main.json")["gradient512"]
    add("Sec. steganalysis (early scare)", f"gave {f2(m512['GBM'])}--{f2(m512['RF'])}, and 200 images brought it to "
        f"{f2(min(big['GBM'], big['RF']))}--{f2(max(big['GBM'], big['RF']))}", f"{f2(m512['GBM'])}--{f2(m512['RF'])}", "exp13_main.json",
        "exp13_big512.json")
    add("Introduction", "a feature-based detector still reached a corrected area under the ROC curve (AUC) between 0.70 and 0.88",
        f"{f2(e28['RF'])} and 0.88", "exp28_cahbre_same_detector.json (0.70)", "docs/PROGRESS.md (0.88, exp05; raw output not archived)",
        kind="data+documented")
    add("Sec. steganalysis (early scare)", "AUC between 0.66 and 0.95 at 10\\% load", "0.66 and 0.95",
        "docs/PAPER_EXPERIMENTS.md (N=20 smoke test, superseded; not archived)", kind="documented")

    # ---------------------------------------------------------------- CNN
    def seeds(ds):
        return [cnn(ds, seed=s)[0]["corrected_auc"] for s in (42, 1, 2)]
    for ds, lab in (("gradient128", "gradient 128"), ("value128", "value 128"), ("gradient256", "gradient 256 (standard)")):
        lsb = cnn(ds, "LSB-replace")[0]["corrected_auc"]
        vals = ", ".join(f3(x) for x in seeds(ds))
        add("Table cnn", f"{lab} & {f3(lsb)} & {vals}", vals, "exp17_cnn_*.json")
    rb = cnn("gradient256_robust", seed=42)[0]["corrected_auc"]
    add("Table cnn", f"gradient 256 (robust) & --- & {f3(rb)} (seed 42)", f3(rb), "exp17_cnn_gradient256_robust_seed42.json")
    v5, v5l = cnn("value512", seed=42)[0], cnn("value512", "LSB-replace")[0]
    add("Table cnn", f"value 512, $N{{=}}300$/class & {f3(v5l['corrected_auc'])} & {f3(v5['corrected_auc'])} {ci_(v5['ci95'])} (seed 42)",
        f3(v5["corrected_auc"]), "exp17_cnn_value512.json")
    n1k = [cnn("value512n1000", seed=s)[0] for s in (42, 1, 2)]
    add("Table cnn", "value 512, $N{=}1000$/class & 1.000 & " + ", ".join(f3(e["corrected_auc"]) for e in n1k),
        ", ".join(f3(e["corrected_auc"]) for e in n1k), "exp17_cnn_value512n1000_seed{42,1,2}.json",
        "data/logs/exp17_cnn_value512n1000_seed42_lsb_control.log (LSB 1.000)")
    small = [a for ds in ("gradient128", "value128", "gradient256") for a in seeds(ds)]
    add("Sec. CNN", f"GLC stays between {f3(min(small))} and {f3(max(small))} at 128 and 256 px over three seeds each, and at {f3(rb)}",
        f"{f3(min(small))} and {f3(max(small))}", "exp17_cnn_*.json")
    add("Sec. CNN", f"gave {f3(v5['corrected_auc'])} (interval {f3(v5['ci95'][0])}--{f3(v5['ci95'][1])}, {v5['n_test']} test images)",
        f3(v5["corrected_auc"]), "exp17_cnn_value512.json")
    s = (f"Seeds 42, 1, and 2 gave {f3(n1k[0]['corrected_auc'])}, {f3(n1k[1]['corrected_auc'])}, and {f3(n1k[2]['corrected_auc'])} "
         f"(intervals {f3(n1k[0]['ci95'][0])}--{f3(n1k[0]['ci95'][1])}, {f3(n1k[1]['ci95'][0])}--{f3(n1k[1]['ci95'][1])}, and "
         f"{f3(n1k[2]['ci95'][0])}--{f3(n1k[2]['ci95'][1])}; {n1k[0]['n_test']} test images each), a mean of "
         f"{f3(sum(e['corrected_auc'] for e in n1k) / 3)}")
    add("Sec. CNN", s, f3(sum(e["corrected_auc"] for e in n1k) / 3), "exp17_cnn_value512n1000_seed{42,1,2}.json")
    gpu = cnn("value512n1000", seed=42, device="cuda")[0]
    gpul = cnn("value512n1000", "LSB-replace", seed=42, device="cuda")[0]
    add("Sec. CNN (GPU re-run)", f"gave {f3(gpu['corrected_auc'])} (interval {f3(gpu['ci95'][0])}--{f3(gpu['ci95'][1])}) with the "
        f"LSB control at {f3(gpul['corrected_auc'])}", f3(gpu["corrected_auc"]), "exp17_cnn_value512n1000_gpu.json")
    cpu_s = [e["seconds"] for e in n1k] + [cnn("value512n1000", "LSB-replace", seed=42)[0]["seconds"]]
    gpu_min = round(max(gpu["seconds"], gpul["seconds"]) / 60)
    add("Sec. CNN (GPU re-run)", f"in {gpu_min} minutes per model instead of {round(min(cpu_s) / 60)} to {round(max(cpu_s) / 60)} minutes "
        f"on the CPU", f"{round(min(cpu_s) / 60)} to {round(max(cpu_s) / 60)}", "exp17_cnn_value512n1000_*.json",
        "data/logs/exp17_cnn_value512n1000_seed42_lsb_control.log")

    # ---------------------------------------------------------------- robustness
    e33 = J("exp33_robustness_comparison.json")["rows"]
    lsbmin = min(min(v["LSB-replace"], v["LSB-match"]) for k, v in e33.items() if k not in ("none", "LSB flip 10%"))
    add("Sec. robustness", f"0.5 (no information; {f2(lsbmin)} at worst)", f2(lsbmin), "exp33_robustness_comparison.json")
    add("Sec. robustness", f"from {f2(e33['Gaussian s=1']['GLC std'])} at $\\sigma=1$ noise to "
        f"{f2(max(e33['JPEG q50']['GLC std'], e33['resize 0.5x and back']['GLC std']))} after JPEG quality 50 or a $0.5\\times$ resize",
        f2(e33["Gaussian s=1"]["GLC std"]), "exp33_robustness_comparison.json")
    rob = {k: v["GLC robust"] for k, v in e33.items()}
    worst_other = max(v for k, v in rob.items() if k != "resize 0.5x and back")
    add("Sec. robustness", f"at or below {pct(round(worst_other + 0.0005, 3), 1)}\\% raw error for every operation except resizing to half "
        f"size and back, where it reaches {pct(rob['resize 0.5x and back'], 2)}\\%", pct(rob["resize 0.5x and back"], 2),
        "exp33_robustness_comparison.json")
    r256, r512 = e23["robust256"]["results"], e23["robust512"]["results"]
    full = [k for k, v in r256.items() if v["OK"] == e23["robust256"]["trials"]]
    expect = ["none", "BC7 (sim)", "BC1 (sim)", "JPEG q95", "JPEG q90", "JPEG q75", "JPEG q50", "Gaussian s=1", "Gaussian s=2",
              "resize 0.75x and back", "LSB flip 10%", "transpose"]
    add("Sec. robustness (end to end)", "decoded 30 of 30 images exactly after simulated BC7, BC1, JPEG at qualities 95, 90, 75, and 50, "
        "Gaussian noise with $\\sigma=1$ and 2, resizing to $0.75\\times$, 10\\% bit flips, and transposition",
        "30 of 30" if sorted(full) == sorted(expect) else "??", "exp23_robust_e2e.json")
    add("Sec. robustness (end to end)", f"It decoded {r256['Gaussian s=4']['OK']} of 30 after $\\sigma=4$ noise and after a $0.5\\times$ resize",
        f"{r256['resize 0.5x and back']['OK']} of 30" if r256["Gaussian s=4"]["OK"] == r256["resize 0.5x and back"]["OK"] else "??",
        "exp23_robust_e2e.json")
    add("Sec. robustness (end to end)", f"At 512 px ({e23['robust512']['payload_bytes']}-byte payload, 30 images)", str(e23["robust512"]["payload_bytes"]),
        "exp23_robust_e2e.json")
    add("Sec. robustness (end to end)", f"JPEG at quality 50 was rejected for all 30 images, and noise was less well tolerated "
        f"({r512['Gaussian s=2']['OK']} of 30 at $\\sigma=2$, {r512['Gaussian s=4']['OK']} of 30 at $\\sigma=4$)",
        f"{r512['Gaussian s=4']['OK']} of 30" if r512["JPEG q50"]["REJECT"] == 30 else "??", "exp23_robust_e2e.json")
    tot = sum(sum(o.values()) for v in e23.values() for o in v["results"].values())
    wr = sum(o["WRONG"] for v in e23.values() for o in v["results"].values())
    add("Sec. robustness (end to end)", f"({tot} decodes), no decode returned a wrong message", str(tot) if wr == 0 else "??", "exp23_robust_e2e.json")
    e37 = J("exp37_jpeg_chroma_subsampling.json")
    a, b = e37["robust256"]["results"], e37["robust512"]["results"]
    n37 = e37["robust256"]["trials"]
    add("Sec. robustness (JPEG chroma)", f"With 4:2:0 subsampling ({n37} images per size), the 256-px robust tier decoded {a['4:2:0 q90']['OK']} "
        f"of {n37} at quality 90 and above and {a['4:2:0 q75']['OK']} of {n37} at quality 75, and rejected all {n37} at quality 50; at "
        f"512 px it decoded {b['4:2:0 q90']['OK']} of {n37} at quality 90 and above and rejected all {n37} at quality 75",
        f"{a['4:2:0 q75']['OK']} of {n37}", "exp37_jpeg_chroma_subsampling.json")
    ok444_256 = all(a[f"4:4:4 q{q}"]["OK"] == n37 for q in (95, 90, 75, 50))
    ok444_512 = all(b[f"4:4:4 q{q}"]["OK"] == n37 for q in (95, 90, 75)) and b["4:4:4 q50"]["REJECT"] == n37
    add("Sec. robustness (JPEG chroma)", "all decoded down to quality 50 at 256 px and down to quality 75 at 512 px",
        "quality 50" if ok444_256 and ok444_512 else "??", "exp37_jpeg_chroma_subsampling.json")
    t256 = min(q for q in (95, 90, 75, 50) if a[f"4:2:0 q{q}"]["OK"] >= n37 - 1)
    t512 = min(q for q in (95, 90, 75, 50) if b[f"4:2:0 q{q}"]["OK"] >= n37 - 1)
    add("Discussion", f"it needs JPEG quality {t256} or more at 256 px and {t512} or more at 512 px", f"{t256} or more",
        "exp37_jpeg_chroma_subsampling.json")
    w37 = sum(o["WRONG"] for v in e37.values() for o in v["results"].values())
    add("Sec. robustness (JPEG chroma)", "none of these decodes returned a wrong message", "none" if w37 == 0 else "??",
        "exp37_jpeg_chroma_subsampling.json")
    e35 = J("exp35_real_bc7_256.json")
    add("Sec. robustness (production encoder)", f"The robust tier decoded {e35['robust|BC7']['OK']} of {e35['robust|BC7']['n']} after real BC7 "
        f"and {e35['robust|BC1']['OK']} of {e35['robust|BC1']['n']} after real BC1", f"{e35['robust|BC1']['OK']} of {e35['robust|BC1']['n']}",
        "exp35_real_bc7_256.json")
    add("Sec. robustness (production encoder)", f"tried on {e35['std|BC7']['n']} images for contrast, was rejected after both "
        f"({e35['std|BC1']['REJECT']} of {e35['std|BC1']['n']})", f"{e35['std|BC7']['REJECT']} of {e35['std|BC7']['n']}", "exp35_real_bc7_256.json")
    lb = sorted([e35["lsb_match|BC1"]["raw_ber"], e35["lsb_match|BC7"]["raw_ber"]])
    add("Sec. robustness (production encoder)", f"read back at {f2(lb[0])} to {f2(lb[1])} bit error rate", f"{f2(lb[0])} to {f2(lb[1])}",
        "exp35_real_bc7_256.json")
    add("Sec. robustness (production encoder)", f"real BC7 output has a PSNR of {e35['robust|BC7']['psnr_real']:.1f}~dB against "
        f"{e35['robust|BC7']['psnr_sim']:.1f}~dB for our simulator, and real BC1 output {e35['robust|BC1']['psnr_real']:.1f}~dB against "
        f"{e35['robust|BC1']['psnr_sim']:.1f}~dB", f"{e35['robust|BC7']['psnr_real']:.1f}", "exp35_real_bc7_256.json")

    # ---------------------------------------------------------------- ablations / sign bit
    rows = (("full pipeline", "full pipeline"), ("no keyed interleave", "no keyed interleave"), ("RS parity 16 bytes", "RS nsym=16"),
            ("RS parity 32 bytes", "RS nsym=32"), ("RS parity 48 bytes", "RS nsym=48"), ("RS parity 64 bytes", "RS nsym=64"),
            ("bit loading $-1$", "bit-loading k-1"), ("bit loading $+1$", "bit-loading k+1"))
    for lab, k in rows:
        r = e19[k]
        add("Table ablate", f"{lab} & {r['success']}/{r['trials']} & {th(r['payload_bytes'])}", f"{r['success']}/{r['trials']}", "exp19_ablations.json")
    e34 = J("exp34_signbit_baseline.json")

    def bsc(h, lay, ch):
        return e34[f"{h}|{lay}|{ch}"]["bsc_capacity_bits"]
    G, S_all, S_pay = "GLC calibrated (shipped)", "sign-bit, all nodes (no carriers)", "sign-bit, payload octaves only (carriers kept)"
    for h, lab in (("gradient128", "gradient 128"), ("gradient256", "gradient 256"), ("value256", "value 256")):
        add("Table sign", f"GLC loading & {th(bsc(h, G, 'lossless'))} & {th(bsc(h, G, 'BC7 (sim)'))}", th(bsc(h, G, "lossless")),
            "exp34_signbit_baseline.json")
        add("Table sign", f"sign-bit, all nodes & {th(bsc(h, S_all, 'lossless'))} & {th(bsc(h, S_all, 'BC7 (sim)'))}",
            th(bsc(h, S_all, "lossless")), "exp34_signbit_baseline.json")
    ratio = [bsc(h, G, "lossless") / bsc(h, S_all, "lossless") for h in ("gradient128", "gradient256", "value256")]
    add("Sec. ablation (sign bit)", f"the loading gives {min(ratio):.1f} to {max(ratio):.1f} times as many reliable bits",
        f"{min(ratio):.1f} to {max(ratio):.1f}", "exp34_signbit_baseline.json")

    def rel(h):            # sign-bit layouts relative to GLC loading under BC7 (both sign-bit variants)
        return sorted(bsc(h, s, "BC7 (sim)") / bsc(h, G, "BC7 (sim)") - 1 for s in (S_all, S_pay))
    g1, g2, v2 = rel("gradient128"), rel("gradient256"), rel("value256")
    add("Sec. ablation (sign bit)", f"the sign-bit layout is {pct(g1[0])}--{pct(g1[1])}\\% ahead on 128-px gradient noise, within "
        f"{pct(max(abs(x) for x in g2))}\\% on 256-px gradient noise, and {pct(-v2[1])}--{pct(-v2[0])}\\% behind on 256-px value noise",
        f"{pct(-v2[1])}--{pct(-v2[0])}", "exp34_signbit_baseline.json")

    # ---------------------------------------------------------------- mismatch / real assets
    e29, e31 = J("exp29_generator_mismatch.json"), J("exp31_real_assets.json")
    allone = all(v["GBM"] == 1.0 and v["RF"] == 1.0 for v in e29.values())
    add("Sec. mismatch", "apart from textures produced by the generator we use for CA-HBRE at AUC 1.000", "1.000" if allone else "??",
        "exp29_generator_mismatch.json")
    a31 = e31["a_real_vs_glc_gradient"]
    add("Sec. mismatch", f"are separated from our covers at {f3(a31['GBM'])} (gradient boosting) and {f3(a31['RF'])} (random forest)",
        f3(a31["GBM"]), "exp31_real_assets.json")
    add("Sec. mismatch", f"at {f3(e31['b_real_asset_pairs_RF_mean'])} on average ({e31['b_pairs']} pairs, minimum "
        f"{f3(e31['b_real_asset_pairs_RF_min'])})", f3(e31["b_real_asset_pairs_RF_mean"]), "exp31_real_assets.json")
    c31 = e31["c_real_vs_marginal_matched_glc"]
    add("Sec. mismatch", f"does not close the gap ({f3(c31['GBM'])} and {f3(c31['RF'])})", f3(c31["GBM"]), "exp31_real_assets.json")
    add("Sec. mismatch", "315 crops of 256 px from seven ORM maps", "315",
        f"experiments/exp31_real_assets.py (printed at run time; {e31['b_pairs']} pairs = 7 maps)", kind="documented")

    # ---------------------------------------------------------------- discussion
    add("Discussion", f"({e23['robust256']['payload_bytes']} bytes at 256 px, {e23['robust512']['payload_bytes']} bytes at 512 px)",
        str(e23["robust256"]["payload_bytes"]), "exp23_robust_e2e.json")
    return C


DOCS = {"docs/PROGRESS.md": "0.88", "docs/PAPER_EXPERIMENTS.md": "0.66"}


def check():
    tex = open(TEX, encoding="utf-8").read()
    tex_flat = re.sub(r"\s+", " ", tex)
    out = []
    for c in claims():
        in_paper = re.sub(r"\s+", " ", c["paper"]) in tex_flat
        consistent = c["value"] != "??" and c["value"] in c["paper"]
        if c["kind"] != "data":
            doc = next((d for d in DOCS if d in c["src"]), None)
            if doc:
                consistent &= DOCS[doc] in open(os.path.join(ROOT, doc), encoding="utf-8").read()
        status = "OK" if in_paper and consistent else ("MISMATCH (data)" if not consistent else "NOT IN PAPER (text differs)")
        out.append({**c, "status": status})
    return out


if __name__ == "__main__":
    for stream in (sys.stdout,):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    res = check()
    bad = [r for r in res if r["status"] != "OK"]
    for r in res:
        if r["status"] != "OK":
            print(f"[{r['status']}] {r['where']}\n    expected in paper: {r['paper']}\n    data value: {r['value']}  ({r['src']})")
    print(f"{len(res) - len(bad)}/{len(res)} paper claims match the data")
    sys.exit(1 if bad else 0)
