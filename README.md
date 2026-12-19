# CA-HBRE — Channel-Adaptive Half-Bin Relabeling for ORM Texture Steganography

> **Project status:** see docs/TODO.md. exp32 (baseline comparison) results in this zip are an N=20 smoke test, pending the full run.

Working model, experiment suite and GUI for the follow-up to the published HBRE
normal-map steganography paper (Sci. Reports, DOI 10.1038/s41598-026-69716-8).
CA-HBRE generalises half-bin relabeling from the circular angular domain of normal maps
to the bounded, non-circular, often bimodal scalar channels of packed PBR **ORM** textures
(R = Occlusion, G = Roughness, B = Metallic).

> Status: research prototype. All numbers come from procedurally generated ORM textures and
> *simulated* block compressors (not real BC7 encoders). See `docs/PROGRESS.md` for
> measured results, honest caveats and the open steganalysis target.

## Desktop app (Windows) — no Python needed
Download **`ORMStego-<version>-windows-x64.zip`** (unzip, double-click `ORMStego.exe`) or the single-file
**`ORMStego-<version>-windows-x64.exe`** from the [Releases page](https://github.com/Peppo250/ORM/releases).
Hide a message or any file, enter (or generate) a key, and the app generates the ORM texture; its size is picked from
the payload. Reveal with the PNG and the key. The app is not code-signed, so Windows SmartScreen may ask you to
confirm ("More info" -> "Run anyway"); checksums are in `SHA256SUMS.txt` on the release.
Sample textures to try, with their keys: [`data/samples/app_textures/`](data/samples/app_textures/).

**Generator controls.** Noise basis; generator preset (Standard = the paper's generator; Smooth / Detailed are EXPERIMENTAL variants with their own calibrated capacity, see `results.txt` section 9); robust tier; metallic layer styling (coverage, edges, octaves, scale, persistence, strength, seed: the metallic channel carries no message, so any style decodes); *New variation* for a different-looking texture with the same message and key; preview by channel and zoom. Reveal detects the preset automatically.

**Tests menu.** *Tests → Test suite…* (Ctrl+T) runs a configurable test suite inside the app: round-trip, capacity,
cover scaling, payload types, wrong-key rejection, tamper detection, key derivation, robustness to BC7 / BC1 / JPEG /
noise / resize / rotation / mip, and a cover-vs-stego statistics check with an LSB positive control and a permutation
test. Pick tests individually, run the selected ones or all of them, change each test's settings (basis, size, tier,
trials, attacks, …), and export a text or JSON report. The same suite runs from the command line:
`python app_tests.py [--quick] [test ids] [--json report.json]`.

Run from source: `pip install -r requirements.txt` then `python desktop_app.py`. Build the release files yourself:
`pip install pyinstaller` then `python tools/build_app.py`.

## Send one PNG + a key (command line)
```bash
python glc_cli.py hide   -k "my key" -m "secret text" -o texture.png     # or -f file
python glc_cli.py reveal -k "my key" -i texture.png                      # receiver needs only these two
```

## Data availability
All results with a pointer to their source file: [`results.txt`](results.txt). Result files grouped by topic, logs,
samples, dataset verification, environment and a SHA-256 manifest: [`data/`](data/) (see [`data/README.md`](data/README.md)
for how to reproduce every experiment). Regenerate both with `python tools/build_data_package.py`.
Cover size is chosen automatically from the payload (128/256/512 px; ~1.6 / 5.3 / 14.8 kB with Perlin-style gradient noise); larger
payloads are split across several PNGs. Works for text, images, audio, any file. Lossless PNG only (JPEG/resizing destroys the
message; the receiver then rejects it, never returns wrong data). Wrong keys are rejected in <1 s. Full numbers: `docs/GLC_RESULTS.md`.

## Quick start (CA-HBRE pixel-modification scheme)
```bash
pip install -r requirements.txt
python experiments/run_all_experiments.py --fast   # all experiments, reduced size
python experiments/exp01_statistical_preservation.py   # or a single experiment
python -m unittest tests.test_desktop_app -v        # app / codec tests
```
Minimal API use:
```python
from orm_hbre.procedural import generate_orm
from orm_hbre.pipeline import encode, decode, capacity_report
tex = generate_orm((512, 512), seed=42)
print(capacity_report(tex))                      # bits / max plaintext per compressor
res = encode(tex, b"secret", "password", compressor="BC7")
out = decode(res.stego_rgb, tex, "password", compressor="BC7")   # out.plaintext == b"secret"
```
A wrong password raises `cryptography.exceptions.InvalidTag`.
Note: `decode` needs the cover texture's statistics (`tex`) to rebuild the eligibility map.

## Layout
| Path | Purpose |
|---|---|
| `orm_hbre/procedural.py` | fBm procedural ORM generator |
| `orm_hbre/channel_stats.py` | bin-balance + Sarle bimodality analysis |
| `orm_hbre/relabel.py` | non-circular half-bin relabeling, eligibility gates, keyed permutation |
| `orm_hbre/block_margins.py` | compression-aware per-block empirical eligibility |
| `orm_hbre/compress.py` | BC1, BC7-approx, BC4 (per-channel) simulators |
| `orm_hbre/crypto.py` | AES-256-GCM + PBKDF2-SHA256 (200k it.), keyed seeds |
| `orm_hbre/ecc.py` | Reed-Solomon RS(255,223) fixed-length coding |
| `orm_hbre/pipeline.py` | full encode/decode with block reservation (v5) |
| `orm_hbre/latent.py`, `orm_hbre/glc.py` | Generative Latent Coding: lattice estimator + end-to-end PNG+key pipeline |
| `orm_hbre/seccore.py` | GLC v3 security core: scrypt KDF, HMAC-SHA256 PRF, AES-CTR PRG, AES-256-GCM |
| `desktop_app.py` | Windows/macOS/Linux desktop app (tkinter) for GLC; packaged by `tools/build_app.py` |
| `glc_cli.py` | command-line hide / reveal |
| `experiments/` | Exp 01-36, `run_all_experiments.py`, `bench_app_reveal.py`; results in `experiments/results_glc/`, logs in `experiments/logs/` |
| `experiments/early/` | early standalone CA-HBRE experiment scripts |
| `tests/` | unit tests for the app and decode helpers |
| `tools/` | `build_data_package.py` (data/ + results.txt), `make_samples.py` (samples, dataset check), `build_app.py` (release build) |
| `data/`, `results.txt` | data-availability package and the summary of all results |
| `paper/` | IEEE Access manuscript (`main.tex`), figures (`make_figures.py`) |
| `docs/PROGRESS.md` | CA-HBRE results, findings, limitations, open items |
| `docs/GLC_RESULTS.md` | all GLC experiments: noise families, scaling, ML resistance, security, attacks |
| `orm_hbre/noise_bases.py`, `orm_hbre/grf.py` | Gabor / Worley / warped / Gaussian-random-field hosts |
| `docs/project_notes.md` | project scope / contributions / methodology notes |
| `docs/original_discussion_attachment.txt` | the initial paper + extension discussion |

## Method in one paragraph
Each channel is split into 32 bins, each bin into lower/upper halves; a bit is the half a value
sits in, and a flip is a ±W/2 translation (offset-preserving). A pixel is eligible only if
(1) its bin is balanced (|lower−upper|/total ≤ 0.08), (2) it has margin from the half-bin edge,
and (3) the modification empirically survives block compression. Because BC1/BC7 quantise RGB
jointly per 4×4 block, each block is reserved to at most one channel
(roughness → occlusion → metallic), which gives BER = 0. Payload = AES-256-GCM → RS(255,223)
→ keyed permutation, filling all eligible positions (PRNG padding) so payload length is hidden.

## Headline results (512², BC7-approx, seed 42)
Capacity 15,928 bits (roughness 13,918 / occlusion 1,198 / metallic 812); RS-aligned 14,280 bits;
max plaintext 1,282 B (BC4 per-channel: 3,066 B). BER = 0, PSNR ≈ 42 dB, ΔE* < 1,
KS p > 0.94. Mip level ≥ 1 destroys the payload (BER 0.5, by design — file-level scheme).
Steganalysis (GBM, corrected AUC, spatial/lossless-style test): CA-HBRE ≈ 0.80-0.88 vs
LSB 0.95, QIM 0.94. **The <0.40 AUC target is NOT achieved** — see `docs/PROGRESS.md`.
