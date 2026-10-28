# Generative Latent Coding (GLC) — full results (2026-10-15)

Scripts: `experiments/exp11*.py` … `exp16*.py`, raw numbers in `experiments/results_glc/*.json`.
All figures are from this prototype (procedural textures, lossless PNG storage, numpy/scipy on 2 CPU cores).

## 1. What is encrypted and encoded
Text, image, audio or any file -> bytes -> container (flag byte, file name, optional zlib) -> AES-256-GCM
(PBKDF2-SHA256 200k, random salt+nonce, 44 B overhead) -> Reed-Solomon RS(255, 207) over fixed-length blocks
-> XOR with keyed AES-CTR whitening -> keyed bit interleave -> k-bit symbols per lattice node
-> `v = Phi^-1((m+u)/2^k)` (u = keyed dither) -> noise field -> ORM PNG. Only bytes matter; the payload type is irrelevant.

## 2. Noise family (256x256 roughness channel, 3 finest of 5 octaves carry payload; exp11, 11b)
| Basis | Unknowns | Solve | Gaussian capacity | Practical bits at raw BER <= 0.3% |
|---|---|---|---|---|
| Value noise | 8.8k | 0.6 s | 28 kbit | 17.4k |
| **Perlin-style gradient noise** | 17.7k | 2.8 s | 72 kbit | **52.1k** |
| Gabor noise (cos+sin kernels) | 17.1k | 5.3 s | 64 kbit | 33.6k |
| Worley cell-value (Voronoi mosaic) | 8.5k | 0.2 s | 32 kbit | 16.8k |
| Gaussian random field (DCT, power-law) | 65.5k | 0.02 s | 77 kbit | 18-21k (needs finer bit loading / soft ECC) |
| Domain-warped value / gradient, warp 4% of size | | | 18 / 36 kbit | 0 / 0 |
Warp sweep (exp11b): capacity falls monotonically with warp strength (gradient: 72 -> 71 -> 59 -> 47 -> 36 kbit at
0 / 0.5 / 1 / 2 / 4 % of size). It never improves capacity; a very mild keyed warp (<= 0.5%) is free and would hide the basis
geometry from a warden. Classic Worley F1 distance is non-linear in the feature points, so only the linear cell-value form was tested.
Conclusion: gradient (Perlin-style) noise is the best lattice host; GRF is the best *fast* host and has the same Gaussian capacity
as gradient noise but needs soft-decision coding to realise it.

## 3. Scaling: cover size follows the payload (exp12, 16)
Cover = smallest of 128/256/512 (gradient) or 128-1024 (value) that fits; bigger payloads split over several covers.
| Basis, size | Max payload | bits/pixel | PNG size | Encode / decode* | Peak RAM |
|---|---|---|---|---|---|
| gradient 128 | 1.6 kB | 0.78 | 24 kB | 1.2 / 1.0 s | <0.5 GB |
| gradient 256 | 5.3 kB | 0.65 | 79 kB | 12.9 / 11.8 s | <0.5 GB |
| gradient 512 | 14.8 kB | 0.45 | 254 kB | 45 / 47 s | 1.7 GB |
| value 256 | 1.6 kB | 0.20 | 67 kB | 1.3 / 1.2 s | 0.15 GB |
| value 512 | 4.3 kB | 0.13 | 213 kB | 14 / 11 s | 0.5 GB |
| value 1024 | 14.0 kB | 0.11 | 674 kB | 46 / 51 s | 1.7 GB |
(*both jobs ran concurrently on 2 cores; solo is faster.)  Storage expansion is ~15-17x (PNG bytes per payload byte at full load)
because a noise texture is incompressible.  Compared with CA-HBRE (BC7-safe pixel modification): 3,988 raw bits / 0 B at 256,
15,928 bits / 1,282 B at 512 (1024 ran out of memory here).  GLC gradient is 11.6x CA-HBRE at 512, but only for lossless storage.
Reliability: 76 full-capacity round trips, 76 exact recoveries; 75 needed no re-roll (1 needed the second counter). At 50% load 12/12.
Real payloads (exp16): 7.3 kB text -> 128 px (compresses); 8 kB PNG image and 8 kB WAV audio -> 512 px; 1 kB / 22 B -> 128 px;
12 kB binary -> 512 px; 45 kB binary -> 4 covers (512,512,512,128), decoded from the covers in reverse order.

## 4. ML resistance (exp13; corrected AUC = max(AUC, 1-AUC), 0.5 = chance)
| Test | GBM | RF |
|---|---|---|
| value 256, full load (150+150) | 0.528 | 0.589 |
| gradient 256, full load (150+150) | 0.529 | 0.538 |
| gradient 256, load 10% / 50% (100+100) | 0.501 / 0.552 | 0.513 / 0.519 |
| gradient 512 (200+200) | 0.512 | 0.501 |
| value 512 (200+200) | 0.539 | 0.527 |
| PNG file size alone (256 value / 256 gradient / 512 gradient) | 0.522 / 0.506 / 0.504 | |
| generator-aware lattice-estimation attack (value 256 / gradient 128) | 0.518 / 0.507 | |
| negative control: all-zero payload, no whitening | 1.00 | 1.00 |
| negative control: ASCII payload, no whitening | 0.995 | 1.00 |
| negative control: whitened but no dither | 1.00 | 1.00 |
Covers are textures from the same generator with i.i.d. Gaussian lattice values. The stego is statistically a sample of the cover
distribution by construction, so chance-level AUC is the expected result, not a tuned one; the controls show the detector is
sensitive and that whitening and dither are essential. An early run at 512 gradient with only 80+80 samples gave 0.65-0.69;
with 200+200 it is 0.50-0.51 (small-sample noise).  Not tested: deep CNN steganalysers, and warden knowledge of the key.
For reference, CA-HBRE measured 0.80-0.88 and LSB/QIM 0.94-0.95 (exp05).

## 5. Security (exp15)
- Key derivation: PBKDF2-SHA256 200k = 37 ms per guess per core here. A guess must also run a carrier pre-check (+~1 ms).
  Throughput of a dedicated attacker is hardware-dependent; at an ASSUMED 1e4-1e5 guesses/s per GPU, a random 8-char lowercase key (2e11)
  falls in hours with a few GPUs, a random 12-char alphanumeric key (3e21) is out of reach. Key strength is the password's entropy.
- Carrier pre-check (wrong-key early reject): right key correlation >= 0.926; 4,000 random wrong keys: max 0.319, 0 above the 0.5 threshold.
  Wrong key rejected in 0.17 s. Final authentication is the AES-GCM tag (forgery 2^-128); 52/52 single-bit tampers rejected.
- Cross-image linkage: two images made with the SAME key share their coarse carrier structure (correlation 0.978; different keys 0.05;
  `key|image-id` 0.09). An adversary holding several images from one key could notice this -> use a fresh key or key+image id per image.
- Size side channel: cover size (128/256/512) reveals the payload bucket, not the content.
- Malicious modification (exp14, 23 transformations x 2 bases, 46 decodes): 0 WRONG outputs - the receiver either recovers exactly or
  rejects. Survived (value 256): none, Gaussian noise s=0.3, 1% random LSB flips, +1 brightness, gamma 0.98, 16x16 overwrite.
  Survived (gradient 256): none, 1% LSB flips, 16x16 overwrite.  Rejected: JPEG q=98/90/75, noise s>=0.5, salt&pepper, 10%/50% LSB flips,
  7-bit requantisation, resize, 1 px shift, transpose, channel swap, BC7, BC1.  GLC is steganography, not a watermark: any lossy
  channel destroys the message (safely).  Mip-aware decoding survived mip 1-2 in the earlier prototype (exp10c) but is not in the shipped decoder.

## 6. Open items
Lossless only (no BC7 profile); gradient 1024 too heavy (split into covers); key-reuse linkage; no deep-learning steganalysis;
GRF host with soft-decision ECC is the most promising way to raise capacity and speed; real BC7 encoder and engine validation pending.
