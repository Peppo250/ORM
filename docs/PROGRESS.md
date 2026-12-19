# CA-HBRE — Progress, Results and Open Items

> Note (2026-12-19): the Flask server and browser GUI mentioned below (`server.py`, `gui.html`, `glc.html`, `run.sh`)
> were removed and replaced by the desktop app `desktop_app.py`. This file is kept as a dated history.

Snapshot date: 2026-10-10. Work done across the build sessions; this export was rebuilt from the
session transcript after the working container was reset (files were re-materialised verbatim from
the recorded writes/edits, then smoke-tested).

## 1. What was built
1. Non-circular half-bin relabeling theory + three eligibility gates (bin balance, margin, compression-safe).
2. BC1 / BC7-approx / BC4 compression simulators (vectorised).
3. Compression-coupling analysis -> **block reservation** (one channel per 4x4 block) -> BER = 0.
4. Security stack: AES-256-GCM, PBKDF2-SHA256 (200k), RS(255,223), keyed pixel permutation, full-capacity PRNG padding.
5. Flask server + 3-panel GUI (generate / embed / decode).
6. Experiments 01-09 (statistics, compression survival, capacity, quality, steganalysis, render fidelity,
   parameters, security, mip + keyed security).

## 2. Measured results (512x512, BC7-approx, seed 42)
| Item | Value |
|---|---|
| Capacity R / O / M / total | 13,918 / 1,198 / 812 / 15,928 bits |
| RS-aligned bits, max plaintext | 14,280 bits, 1,282 B |
| BC4 per-channel capacity / plaintext | 31,238 bits / 3,066 B (2.4x, +6.4 dB) |
| BER under BC1/BC7/BC4 | 0 |
| PSNR / dE* | ~42 dB / <1 |
| KS p-value (cover vs stego) | >0.94, all channels (LSB: ~0) |
| Mip level 1 | BER 0.50 (expected: file-level scheme, not mip-robust) |
| n_bins | 32 optimal under BC7 (adaptive per-channel bins tried, reverted) |
| Wrong password / texture | InvalidTag |

Re-verified after the rebuild: capacity numbers above, encode->decode round trip, wrong-password rejection,
server end-to-end (generate/embed/decode), Exp 01, 03, 04 reproduce. Exp 02, 05, 06, 07/08, 09 were run
in the original session but not re-run during this export (they are slow); their scripts are included.

## 3. Strongest results
- Zero BER under joint block compression with a principled explanation (block reservation).
- Distribution preservation (KS) and render fidelity (Cook-Torrance, dE* < 1).
- PSNR independent of payload size.
- Best steganalysis resistance among the *practical modification-based schemes tested*
  (GBM corrected AUC ~0.80-0.88 vs LSB 0.95, QIM 0.94).
- End-to-end authenticated pipeline with robust wrong-key rejection.

## 4. Weaknesses / limitations (be upfront in the paper)
- **Steganalysis AUC target (<0.40) is NOT met.** CA-HBRE sits at ~0.80-0.88; HBRE on normal maps was 0.27.
  The gap is structural (ORM channel variance vs normal-map tangent magnitude), but it is a limitation, not a win.
- Corrected AUC = max(AUC, 1-AUC); an AUC near 0.5 is the floor, "<0.40" is only reachable with the
  uncorrected metric. A target of <0.40 corrected is impossible by definition; the sensible goal is
  "close to 0.5". Worth settling before submission.
- Capacity is modest (~1.3 kB at 512^2 under BC7); metallic is bimodal and contributes little.
- Compressors are simulators, not real BC7/ASTC encoders (needs validation with e.g. ispc_texcomp / bc7enc).
- Not mip-robust (BER 0.5 at mip 1).
- Decoder requires the cover texture's statistics (eligibility is derived from the cover); the receiver
  must have the cover or an equivalent regeneration seed — a practical deployment constraint to state clearly.
- Procedural textures only; no real-world asset (photo-scan / authored) evaluation yet.

## 5. Findings from the steganalysis effort
- AUC is driven by modification magnitude (W/2) and modification density plus moment / spatial-difference features.
- Texture-gradient gate and histogram-boundary gate made AUC worse, not better.
- Keyed permutation did not lower whole-image AUC (0.865 vs 0.883); its value is payload-length hiding
  and per-pixel-targeting resistance.
- Lossless experiments modify ~65% of pixels; the BC7 production regime modifies ~5%. The right
  test is in the production regime; a run of that was interrupted by a (now fixed) `texture_ok` bug and
  has not been completed.
- Untried directions: embedding at a lower rate (payload-only, no full-capacity padding), minimum-distortion
  / syndrome-trellis (STC / WOW-style) selection, matching modification magnitude to channel noise level.

## 6. Code-state notes
- Fixed during export: `EligibilityMap.texture_ok` now defaults to all-True (previously raised TypeError in
  `block_margins.py` / `pipeline.py`); `server.py` updated to the v5 API (arg order, `channel_caps`).
- `experiments/exp05_steganalysis.py` and the early `run_experiment_0x` scripts were written against
  earlier module versions; if one fails, check argument order of `_compute_channel_eligs(tex, comp_fn, config)`.
- The ad-hoc diagnostic one-liners used for the AUC investigation lived only in the shell and are not included.

## 7. Suggested next steps
1. Decide the steganalysis metric/target honestly (see section 4), then run it in the BC7 production regime.
2. Try lower-rate embedding and adaptive minimum-distortion selection.
3. Validate with a real BC7 encoder and at least one engine import (Unity/Unreal) for the interoperability contribution.
4. Add real authored ORM textures.
5. Draft the threat model section first (HBRE reviewers flagged threat-model mismatch).

## 8. NEW (2026-10-15): Generative Latent Coding (GLC) — feasibility spike
Module `orm_hbre/latent.py`, experiments `exp10a/b/c`. Idea: the payload *is* the generator's randomness.
Lattice values v_j = Phi^-1((m_j + u_j)/2^k_j) (m = whitened payload symbol, u = keyed dither) are exactly N(0,1)
marginally, so the texture is a genuine generator sample; the receiver inverts the monotone shaping and solves
a sparse ridge-LS problem for the lattice. Coarse octaves are key-derived "carrier" nodes known to the receiver
(they remove the cross-octave ambiguity); payload lives in the finer octaves. Fixed (not min-max) normalisation.
Measured, 512^2, roughness + occlusion (metallic unused):
- Lossless 8-bit: 42,405 + 3,372 = 45.8k raw bits, BER 0.07% / 0 (vs CA-HBRE 15.9k).
- BC7-sim: ~8-10k raw bits at BER <= 0.7% (below CA-HBRE under BC7; fine octave is lost to block quantisation).
- Mip 1 and 2 (mip-aware decoder): BER unchanged (CA-HBRE: 0.50 at mip 1).
- Steganalysis, 200+200 samples vs genuine random-seed covers: corrected AUC 0.51-0.54 (chance), GBM and RF.
- Decoder needs only key + generator spec (no cover texture).
Caveats: generation-time only; metallic not usable (rank/threshold mapping); PRNG is numpy (production: AES-CTR);
BC7 is simulated; min-max-normalised generators need pilot nodes (untested); no RS/AES integration yet.

## 9. GLC end-to-end (2026-10-15): one PNG + one key
`orm_hbre/glc.py`, `glc_cli.py`, `glc.html` (+ `/glc` routes in `server.py`). Receiver needs only the PNG and the key.
Pipeline: AES-256-GCM -> RS(255,207) -> AES-CTR whitening -> keyed bit interleave -> lattice symbols -> ORM PNG.
- Capacity (lossless profile, 512^2): 44,934 raw bits; max message 4,291 B.
- Sender self-verifies and re-rolls a public attempt counter (0-7) when its own decode fails (some keys give badly
  conditioned textures); receiver tries counters 0-7, the AES-GCM tag identifies the right one.
- Test: 8/8 keys at full capacity round-trip; encode ~3.5 s, decode ~3.3 s; wrong key rejected after ~24 s.
- Limits: lossless PNG only; same key reused gives the same carrier octaves across images (cross-image linkage:
  use a fresh key or add a shared image id); decode time for wrong keys is 8 attempts.
