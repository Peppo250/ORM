"""
run_all_experiments.py
=======================
Master runner for all CA-HBRE experiments.

Usage:
  python3 run_all_experiments.py [--fast]

  --fast: use smaller N_SEEDS (3) and SIZE=128 for quick validation.
  Default: full runs as configured in each experiment file.

Output: prints all experiment results + timing summary.
"""
import sys, os, time, subprocess, importlib.util

os.chdir(os.path.dirname(os.path.abspath(__file__)) or ".")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FAST = "--fast" in sys.argv

EXPERIMENTS = [
    ("Exp 01", "Statistical Distribution Preservation", "experiments/exp01_statistical_preservation.py"),
    ("Exp 02", "Compression Survival + Coupling",        "experiments/exp02_compression_survival.py"),
    ("Exp 03", "Capacity Characterization",              "experiments/exp03_capacity_characterization.py"),
    ("Exp 04", "Perceptual Quality Metrics",             "experiments/exp04_quality_metrics.py"),
    ("Exp 05", "ML Steganalysis Resistance",             "experiments/exp05_steganalysis.py"),
    ("Exp 06", "Render-Level Fidelity",                  "experiments/exp06_render_fidelity.py"),
    ("Exp 07+08", "Parameter Sensitivity + Security",    "experiments/exp07_08_params_security.py"),
    ("Exp 09", "Mip Robustness + Keyed Security",        "experiments/exp09_mip_and_keyed_security.py"),
]

print("=" * 90)
print("CA-HBRE Experiment Suite")
print("Channel-Adaptive Half-Bin Relabeling for Procedural ORM Textures")
print("=" * 90)
print()
import numpy, scipy, sklearn
print(f"  numpy  {numpy.__version__}")
print(f"  scipy  {scipy.__version__}")
print(f"  sklearn {sklearn.__version__}")
print()

timings = []
for label, desc, script in EXPERIMENTS:
    if not os.path.exists(script):
        print(f"[SKIP] {label}: {script} not found")
        continue
    print()
    print("▶" * 90)
    print(f"  {label}: {desc}")
    print("▶" * 90)
    t0 = time.time()
    # Run in-process for cleaner output
    spec = importlib.util.spec_from_file_location("exp", script)
    mod  = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass
    elapsed = time.time() - t0
    timings.append((label, desc, elapsed))
    print(f"\n  ⏱  {label} completed in {elapsed:.1f}s")

print()
print("=" * 90)
print("TIMING SUMMARY")
print("=" * 90)
total = sum(t for _,_,t in timings)
for label, desc, t in timings:
    print(f"  {label:<12} {desc:<45} {t:>8.1f}s")
print(f"  {'TOTAL':<12} {'':45} {total:>8.1f}s")
print()
print("Experiment suite complete.")
