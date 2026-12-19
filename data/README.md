# Data availability — CA-HBRE / GLC

Everything needed to check the numbers in the paper is in this folder or regenerable from the scripts in this
repository with fixed seeds. A human-readable summary of **all** results, with a pointer to the file behind every
number, is in [`../results.txt`](../results.txt).

| Folder | Contents | Produced by |
|---|---|---|
| `results/security/` | KDF timing, wrong-key rejection, AEAD tamper tests, linkage, attempt-id search (exp15, exp22) | `experiments/exp15_*.py`, `exp22_*.py` |
| `results/robustness/` | attacks on the standard tier, robust-tier end-to-end, real BC7/BC1 (DirectXTex), geometry, raw-BER comparison (exp14, 21, 21b, 23, 30b, 33, 35) | `experiments/exp14..35_*.py` |
| `results/steganalysis/` | feature / SRM-style / CNN detectors, matched-payload baselines, real-asset and generator-mismatch controls (exp13, 17, 18, 25, 28–32, 36); `exp32_scores.npz` holds the per-image detector scores | `experiments/exp13..36_*.py` |
| `results/capacity_reliability/` | capacity per size and basis, payload types, first-attempt failures, noise families (exp11, 12, 16, 26, 30a, 34) | `experiments/exp11..34_*.py` |
| `results/ablations_theory/` | ablations, capacity vs. mutual-information bound, min-max hosts (exp19, 20, 24, 27) | `experiments/exp19..27_*.py` |
| `results/generator_presets/` | EXPERIMENTAL generator presets of the desktop app (exp38): per-octave calibration, end-to-end validation and a quick undetectability check; not part of the paper's claims | `experiments/exp38_generator_presets.py` |
| `logs/` | console logs of the long runs (CNN training, N=300 detectors, robustness) | the runs themselves |
| `samples/app_textures/` | textures made with the app, one per basis / size / tier, plus a file payload and a message split over several textures — each with `key.txt` so they can be revealed | `tools/make_samples.py` |
| `samples/robustness/` | a robust-tier and a standard-tier texture after BC7, BC1, JPEG q75/q50, noise, resize, rotation, mip-downsize, and `outcome.json` (OK / REJECT, never wrong data) | `tools/make_samples.py` |
| `samples/cnn_datasets/` | the first 5 cover / GLC / LSB-control images of each CNN steganalysis dataset (gradient128, value128, gradient256, value512) | `experiments/exp17_gen_data.py` via `tools/make_samples.py` |
| `datasets/` | verification of the stored 3,000-image CNN dataset, and how to download or regenerate it | see `datasets/README.md` |
| `benchmarks/` | desktop-app reveal timing, old vs. new decoder | `experiments/bench_app_reveal.py` |
| `tests/` | unit-test report (30 tests) and the full in-app test suite run (Tests menu, default settings) | `python -m unittest tests.test_desktop_app tests.test_app_tests -v`; `python app_tests.py --json …` |
| `environment/` | `pip_freeze.txt` and `system.json` (Python, OS, CPU, GPU, torch/CUDA) | `tools/build_data_package.py` |
| `MANIFEST.csv` | SHA-256, size, producing script and canonical source of every file in `data/` | `tools/build_data_package.py` |

## Source of truth

The experiment scripts write to `experiments/results_glc/` and `experiments/logs/`. `data/results/` and `data/logs/`
are grouped copies made by `tools/build_data_package.py`; `MANIFEST.csv` records the canonical source of each copy.
Do not edit files here by hand — re-run the experiment, then:

```bash
python tools/build_data_package.py     # refresh data/results, data/logs, MANIFEST.csv, environment, ../results.txt
python tools/make_samples.py           # refresh data/samples and the dataset verification (~10 min)
```

## Reproducing the experiments

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt                       # + torch for the CNN experiment (exp17)
python experiments/run_all_experiments.py --fast      # CA-HBRE experiments exp01-09, reduced size
python experiments/exp26_capacity_reliability_v3.py   # any single GLC experiment writes experiments/results_glc/<name>.json
```

CNN steganalysis (exp17, the longest run):

```bash
set GLC_TMP=D:\scratch                                 # where the datasets are cached
python experiments/exp17_gen_data.py 512 value 1000    # ~22 min on 20 CPU cores -> ds_value512.npz (rename to ds_value512n1000.npz)
set SEED=42& set BATCH=16& set GLC_ONLY=1
python experiments/exp17_cnn_steganalysis.py value512n1000     # ~76 min per seed on CPU; uses CUDA automatically if available
```

Set `OUT_TAG=_gpu` (or any suffix) to keep a re-run from overwriting the result files used in the paper.

### What "reproducible" means here

* **Seeds.** Every image and payload is a function of a fixed seed (dataset index `i` uses seeds `9000+i`, `19000+i`, `29000+i`).
  Detector splits and network initialisation use `SEED`.
* **Covers and LSB controls are bit-for-bit reproducible.**
* **GLC stego images are reproducible up to the AES-GCM nonce.** The codec draws a fresh 96-bit nonce from the OS for
  every encryption — required for security, so the stego pixels change between runs. `datasets/value512n1000_verification.json`
  shows the stored images decrypt (authenticated) to exactly the seeded payload under the seeded key and attempt id, which
  ties every stored image to this code.
* **CNN training** on GPU uses cuDNN kernels that are not bit-deterministic; re-runs agree statistically (see the
  `*_gpu.json` rows in `results.txt`), not bit-for-bit. The paper's CNN numbers were produced on CPU (`"device": "cpu"`).
* **Simulated compressors.** BC1/BC7 in most experiments are simulators (`orm_hbre/compress.py`); exp35 checks the robust
  tier against the real DirectXTex encoder (30/30 decoded under both BC7 and BC1).

## Licence and citation

Code and data are released with the repository. If you use them, please cite the paper (see the repository README)
and the prior HBRE paper, Sci. Reports, DOI 10.1038/s41598-026-69716-8.
