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

## Send one PNG + a key (GLC — recommended)
```bash
python3 glc_cli.py hide   -k "my key" -m "secret text" -o texture.png     # or -f file
python3 glc_cli.py reveal -k "my key" -i texture.png                      # receiver needs only these two
./run.sh   # then open http://localhost:8765/glc  (Hide / Reveal page)
```
Cover size is chosen automatically from the payload (128/256/512 px; ~1.6 / 5.3 / 14.8 kB with Perlin-style gradient noise); larger
payloads are split across several PNGs. Works for text, images, audio, any file. Lossless PNG only (JPEG/resizing destroys the
message; the receiver then rejects it, never returns wrong data). Wrong keys are rejected in <1 s. Full numbers: `docs/GLC_RESULTS.md`.

## Quick start (CA-HBRE pixel-modification scheme)
```bash
pip install -r requirements.txt
./run.sh                  # GUI + API at http://localhost:8765
python3 experiments/run_all_experiments.py --fast   # all experiments, reduced size
python3 experiments/exp01_statistical_preservation.py   # or a single experiment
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
| `glc_cli.py`, `glc.html` | command-line and web UI for GLC |
| `server.py`, `gui.html` | Flask API + three-panel GUI |
| `experiments/` | Exp 01-09 + `run_all_experiments.py` |
| `run_experiment_01/02_*.py` | early standalone experiment scripts |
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
