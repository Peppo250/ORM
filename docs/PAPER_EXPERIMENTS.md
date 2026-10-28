# Paper experiments (Exp 17–21) — results as measured
All numbers come from experiments/results_glc/*.json (seeds fixed in scripts). Raw BER = bit errors before RS decoding.

## Exp 17 — CNN steganalysis (SRNet-style, fixed KV front end, 128px, 840 train / 421 test, 25 epochs)
| Dataset | LSB-replace (pos. control) | GLC seed 42 | GLC seed 1 |
|---|---|---|---|
| gradient128 | AUC 1.000 | 0.505 | 0.509 |
| value128 | AUC 1.000 | 0.502 | 0.502 |
Seed 2 (different split and init): gradient128 0.522, value128 0.516. Across three seeds GLC stays 0.502–0.522.
Corrected AUC = max(AUC,1-AUC), so bootstrap CI lower bound is pinned at ≥0.5. Selection-max val AUC (0.60–0.67) on 126 val images is noise.

## Exp 18 — matched-payload baselines, same GBM/RF features (256px, 150+150, bits = GLC full-capacity payload)
| Cover | Method | load 100% GBM/RF | load 10% GBM/RF |
|---|---|---|---|
| gradient256 (42,608 bits) | LSB-replace | 0.678 / 0.692 | 0.509 / 0.500 |
| gradient256 | LSB-matching | 0.698 / 0.721 | 0.512 / 0.509 |
| value256 (12,800 bits) | LSB-replace | 0.623 / 0.643 | 0.505 / 0.502 |
| value256 | LSB-matching | 0.622 / 0.644 | 0.502 / 0.505 |
GLC under the same features: 0.529/0.538 (gradient256), 0.528/0.589 (value256). NOTE: the hand-crafted features are a weak detector for LSB (CNN reaches 1.000 on the same embedding); do not claim the feature detector as the comparison of record.

## Exp 19 / 19b — ablations (gradient128, N=24 keys, single attempt, full-capacity payload)
- full pipeline 24/24; no keyed interleave 22/24; RS nsym 16: 12/24 (1,852 B), 32: 22/24 (1,724 B), 48: 24/24 (1,596 B), 64: 24/24 (1,468 B).
- bit loading −1: 24/24 but only 975 B; +1: 0/24 (2,010 B) → calibration is necessary.
- **Carrier octaves do NOT raise capacity** (correction to earlier design claim): at equal raw BER ≈0.2% no-carrier uniform loading gives gradient128 k=3: 13,674 bits (shipped 17,944 at 0.3%, no-carrier k=4 18,232 bits at 0.85%); gradient256 no-carrier k=3 53,040 bits at 0.20% vs shipped 52,980 at 0.21%; value256 no-carrier k=2 17,680 bits at 0.47% vs shipped 17,807 at 0.33%. Carriers remain useful for fast wrong-key rejection (Exp 15) but not for capacity.
- Whitening/dither ablations: Exp 13 controls (corrected AUC 0.995–1.0 without them).

## Exp 20 / 20b — min-max-normalised generator (affine estimated from carriers)
Raw BER of roughness: fixed 0.2–0.25%; min-max 1-pass/2-pass: gradient128 6.4%/6.0%, gradient256 1.6%/1.5%, value256 1.4%/1.4%. One extra pilot octave: gradient128 2.8%/2.3%, gradient256 0.93%. **Unresolved:** min-max hosts need lower bit loading (capacity loss) or more pilots; the affine estimate from ~72 known nodes is the bottleneck. Fixed normalisation (generator contract) remains a stated assumption.
Capacity theory (loaded bits / Gaussian per-node sum / total MI bound 0.5·log2 det): gradient128 rough 17,944 / 22,090 / 25,738; gradient256 rough 52,980 / 66,153 / 83,957; value256 rough 17,807 / 28,939 / 43,976. Shipped loading reaches 63–70% of the MI bound for gradient, 40% for value. Occlusion: 54–69%/33%.

## Exp 21 / 21b — robustness (roughness channel; 3 seeds @128, 2 @256 for the curve; 1 seed for the tier sweep)
Shipped fine-octave payload: raw BER 28–37% under BC7/BC1/JPEG75/resize → not robust (as known). Coarse-octave tier (octave 1, 242 nodes ×2 values, all other octaves key-derived): raw BER 0.0% under JPEG q75, BC7, BC1, σ=2 noise at 128 and 256 for k=2 (484 bits); resize-0.5: 0.2% @128. Octaves 1–2, k=2 @256 (2,248 bits): BC7 0.09%, BC1 0.27%, JPEG75 0%, resize 0.85%, gauss2 0.13%. @128 octs 1–2 k=1 (1,124 bits): BC7 1.4%, resize 6.6%. → robust tier ≈2.2 kbit raw at 256² (≈170 B after RS+AES), ≈0.5 kbit at 128². Node-level only: NOT integrated into the shipped codec; no end-to-end RS recovery test yet.

## Update (2026-10-18): v3 results — see docs/SECURITY_V3.md
Exp 22 security v3, Exp 23 robust tier end-to-end, Exp 24/24b/24c min-max, Exp 25 steganalysis v3, Exp 26 exact-capacity reliability. Capacities in the tables above refer to v2; v3 numbers are in SECURITY_V3.md.

See docs/SECURITY_V3.md (second-pass update) for: min-max tier end-to-end (exp27), 256 px CNN (std 0.532, robust 0.524, LSB control 1.000), CA-HBRE under the same detector (GBM 0.832, RF 0.702), and generator-mismatch (AUC 1.0).

## Update (2026-10-28): Exp 32-34 and remaining CNN runs (Windows 11, 20 cores, Python 3.14, CPU torch)
Raw numbers: `experiments/results_glc/exp32*.json`, `exp33_robustness_comparison.json`, `exp34_signbit_baseline.json`, `exp17_cnn_*`.
Logs: `experiments/logs/`.  Scripts were made portable (no `resource` on Windows, scratch dir = `tempfile.gettempdir()` or `GLC_TMP`,
`NPROC` pool size, `TORCH_THREADS`, optional CUDA).  Exp 32 per-image RNG seeds now use CRC32 instead of Python's salted `hash()`,
so the run is reproducible (the old N=20 smoke test was not).

### Exp 32 — matched-payload comparison, N=300 per class, 256 px gradient, 5-fold CV, corrected AUC [bootstrap 95% CI]
Payload = fraction of GLC std full capacity (44,424 bits = 0.339 bits per pixel-channel over R,G). Features: hand-crafted(74)+SPAM(686) per channel.
| Method | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| LSB-replace (GBM/RF/LR) | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| LSB-matching | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| S-UNIWARD (simulator) | 1.00 / 1.00 / 1.00 | 0.998 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| **GLC std** | 0.509 / 0.510 / 0.547 | 0.531 / 0.507 / 0.512 | 0.501 / 0.539 / 0.511 | 0.504 / 0.503 / 0.531 |
GLC CIs all have lower bound ~0.50; permutation p >= 0.11 in 11 of 12 cells. The one exception (LR at 10%, p=0.046) is one of 12
tests and is not significant after any multiple-comparison correction (Bonferroni threshold 0.0042); report it, do not hide it.
Pairwise baseline-minus-GLC AUC: +0.45 to +0.48, every 95% CI excludes 0 (one-sided bootstrap p < 0.001) for all 3 baselines x 4 loads x 3 detectors.
Note: the N=20 smoke test had S-UNIWARD at 0.66-0.95 for 10% load; at N=300 it is 1.00 — the smoke value was small-sample noise.

### Exp 32b — S-UNIWARD simulator sanity check (N=150, L2-logistic)
| Host, load | change rate (S-UNIWARD / LSB-M) | mean |residual| at changed px / all px | AUC S-UNIWARD | AUC non-adaptive +-1, same rate |
|---|---|---|---|---|
| clean, 10% | 0.34% / 1.69% | 0.60 / 0.46 | 0.996 | 1.00 |
| clean, 25% | 1.00% / 4.24% | 0.59 / 0.46 | 1.00 | 1.00 |
| noisy (+N(0,2^2)), 10% | 0.33% / 1.70% | 2.62 / 2.45 | 0.976 | 0.971 |
| noisy, 25% | 0.95% / 4.23% | 2.60 / 2.45 | 0.954 | 0.934 |
Verdict: **cover simplicity, not a simulator flaw.** The simulator behaves as expected (4-5x fewer changes than LSB-matching at the same
payload, changes concentrated on higher-residual pixels, detectability <= the non-adaptive control at equal change rate on noisy hosts).
The procedural ORM covers are nearly noise-free (13% of horizontal neighbour differences are exactly 0), so even ~450 +-1 changes per
image are visible to SPAM. Adding a camera-like noise floor lowers detection only slightly. Claim for the paper: on smooth procedural hosts
every modification-based scheme (including content-adaptive) is detectable; GLC avoids this because it does not modify a cover.

### Exp 33 — robustness comparison, raw BER (no ECC), 256 px gradient, N=6 images (0.5 = no information)
| Attack | LSB-replace | LSB-match | GLC std | GLC robust (node) | GLC robust end-to-end (Exp 23, 8 trials) |
|---|---|---|---|---|---|
| none | 0 | 0 | 0.0017 | 0 | 8 OK |
| BC7 (sim) | 0.496 | 0.499 | 0.293 | 0.0004 | 8 OK |
| BC1 (sim) | 0.501 | 0.499 | 0.296 | 0.0005 | 8 OK |
| JPEG q95 | 0.499 | 0.500 | 0.202 | 0 | 8 OK |
| JPEG q90 | 0.501 | 0.501 | 0.260 | 0 | 8 OK |
| JPEG q75 | 0.499 | 0.498 | 0.336 | 0.0001 | 8 OK |
| JPEG q50 | 0.499 | 0.498 | 0.386 | 0.0020 | 7 OK / 1 REJECT |
| Gaussian s=1 | 0.496 | 0.496 | 0.089 | 0.0004 | 8 OK |
| Gaussian s=2 | 0.501 | 0.501 | 0.176 | 0.0006 | 7 OK / 1 REJECT |
| Gaussian s=4 | 0.499 | 0.499 | 0.276 | 0.0018 | 7 OK / 1 REJECT |
| resize 0.5x and back | 0.499 | 0.499 | 0.388 | 0.0095 | 8 OK |
| resize 0.75x and back | 0.462 | 0.463 | 0.294 | 0.0001 | 8 OK |
| LSB flip 10% | 0.100 | 0.100 | 0.010 | 0 | 8 OK |
Loaded bits: LSB 44,424; GLC std 55,596 raw; GLC robust 2,248 raw (153 B payload end-to-end). LSB embedding is destroyed by every
lossy operation; GLC std degrades gracefully but is lossless-only in practice; the robust tier trades ~25x capacity for survival.

### Exp 34 — latent sign-bit baseline vs calibrated bit loading (4 seeds; BSC capacity = bits x (1 - h2(BER)))
| Host | Layout | Bits | Lossless BER | Lossless BSC cap | BC7 BER | BC7 BSC cap |
|---|---|---|---|---|---|---|
| gradient 128 | GLC calibrated | 18,434 | 0.0030 | 17,895 | 0.346 | 1,276 |
| | sign-bit, payload octaves (carriers kept) | 4,584 | 0 | 4,584 | 0.160 | 1,680 |
| | sign-bit, all nodes | 4,688 | 0 | 4,688 | 0.152 | 1,810 |
| gradient 256 | GLC calibrated | 55,596 | 0.0020 | 54,427 | 0.286 | 7,591 |
| | sign-bit, payload octaves | 17,802 | 0.0007 | 17,653 | 0.141 | 7,378 |
| | sign-bit, all nodes | 18,148 | 0.0002 | 18,100 | 0.135 | 7,788 |
| value 256 | GLC calibrated | 18,461 | 0.0019 | 18,094 | 0.201 | 5,102 |
| | sign-bit, payload octaves | 8,901 | 0.0012 | 8,781 | 0.122 | 4,131 |
| | sign-bit, all nodes | 9,074 | 0.0003 | 9,038 | 0.135 | 3,901 |
Lossless (the std tier's operating point): calibrated loading gives 2.0x (value 256), 3.0x (gradient 256) and 3.8x (gradient 128) the
reliable bits of the sign-bit baseline. Under BC7 the advantage disappears: sign-bit is 32-42% ahead at gradient 128, within 3% at
gradient 256, and 23-31% behind at value 256; all are a small fraction of lossless capacity — consistent with the robust tier's design,
which uses k=2 on coarse octaves only. Carriers barely matter for sign-bit loading (all-node vs payload-octave rows are within 3%).

### Exp 17 — remaining CNN runs (SRNet-style, 25 epochs, CPU)
| Dataset | Seed | Kind | n train / test | corrected AUC [95% CI] |
|---|---|---|---|---|
| gradient 256 | 2 | GLC | 720 / 360 | 0.510 [0.501, 0.571] |
| value 512 | 42 | LSB-replace control | 360 / 180 | 1.00 [1.00, 1.00] |
| value 512 | 42 | GLC | 360 / 180 | 0.567 [0.504, 0.645] |
Gradient 256 over three seeds (42 / 1 / 2): 0.532 / 0.535 / 0.510 — chance level.
Value 512 is the highest single CNN AUC measured on GLC. With only 180 test images and the upward bias of corrected AUC near 0.5,
it is inconclusive, but it should not be reported as "chance": re-run at larger N (e.g. 1000 per class) and more seeds before submission.
(Test accuracy < 0.5 with AUC 1.0 for the control is a threshold-calibration artefact of the 0.5 softmax cut, also seen in earlier runs.)
