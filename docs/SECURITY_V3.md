# GLC v3 — security design and evaluation (all numbers from experiments/results_glc/exp22*, exp23*, exp25*, exp26*)

## Weaknesses found in v2 and what v3 does about them
| v2 weakness | v3 fix |
|---|---|
| PBKDF2-SHA256 with a PUBLIC salt: precomputable, GPU-friendly (46 ms/guess, no memory cost) | scrypt N=2^16, r=8, p=1 (64 MiB, ~0.15–0.19 s/guess/core), one KDF call per operation (v2 ran two) |
| Same key ⇒ identical key-derived carriers in every image: cross-image linkage correlation 0.978 | 16-bit public random attempt id mixed into every stream; receiver finds it with a vectorised search over all 65,536 ids. Same-key linkage: mean |corr| 0.113, max 0.220 (10 images) |
| Ad-hoc SHA256(master‖label) key separation; GCM used its own second KDF + 16 B salt | HMAC-SHA256 PRF with labelled subkeys (+AES-256-CTR PRG); AEAD key = PRF("enc/<id>"); overhead 44 B → 28 B |
| GCM had no associated data: ciphertext not bound to format/size/basis/tier/id | AAD = (format, size, basis, tier, id); wrong AAD / id / key and all 84 single-bit flips rejected |
| Multi-cover splice: covers from two messages under one key could be mixed | per-message random 8-byte id in every chunk; mixed covers rejected (ValueError) |
| Capacity wasted one RS block (helper from CA-HBRE) | exact capacity: gradient 128/256/512 = 1,827 / 5,553 / 15,075 B; value 128/256/512/1024 = 378 / 1,827 / 4,518 / 14,247 B (v2: 1,600/5,326/14,848 and 151/1,600/4,291/14,020) |

## Measured
* Attempt-id search: right id ranked first in 30/30 (gradient128), 30/30 (value128), 12/12, 12/12 (256 px); 0.09–0.6 s per image.
* Wrong keys: 0 AEAD accepts in 84 trials. The carrier pre-check leaves a candidate for 3/30 wrong keys on value-128 (31 ms-scale cost, then rejected by the tag); 0 elsewhere. The pre-check is a performance filter, NOT a security boundary.
* Id collisions among same-key images (birthday): 10 images 0.07%, 100 images 7.3%, 300 images 49.6%. `seccore.ID_BITS` is the knob (cost grows linearly with 2^bits).
* Full-capacity round trips through the public API (v3 capacity): gradient128 16/16, value128 16/16, gradient256 8/8, value256 8/8, value512 4/4, gradient512 3/3. Gradient-512 enc/dec 22.6/24.0 s, RSS 1.26 GB.
* Feature steganalysis (GBM/RF, N=100+100, 256 px): gradient std 0.550/0.559, value std 0.540/0.526, gradient robust 0.518/0.557 (≈ chance for this N).

## Security argument (informal, to be stated as a theorem in the paper)
Lattice nodes are v = Φ⁻¹((m+u)/2^k) with m from whitened bits and u a keyed dither. If the keyed streams are PRF outputs (HMAC-SHA256 / AES-CTR), the lattice is computationally indistinguishable from i.i.d. N(0,1), i.e. from an honest generator sample; the rendered image is a deterministic function of the lattice. Advantage ≤ ε_PRF + Pr[first attempt fails verification] (the closed-loop re-roll conditions the output on a keyed event; measured first-attempt failure ≈ 1/76 in v2). Offline key search costs one scrypt per guess plus the id search; confidentiality/integrity rest on AES-256-GCM.
Not claimed: security against a warden who knows the key, against a generator-mismatch warden (real assets vs our synthetic noise), or against a stronger learned detector than the ones tested.

## Robust tier (exp23, end-to-end, 0 WRONG outputs)
Payload only in coarse roughness octaves (k=2/node), RS nsym=64, every other octave key-derived. Capacity 153 B @256 px, 726 B @512 px.
256 px (N=8): BC7, BC1, JPEG q95/q90/q75, Gaussian σ=1, resize 0.5×/0.75×-and-back, 10 % LSB flips: 8/8; JPEG q50 7/8; Gaussian σ=2 7/8, σ=4 7/8; transpose 0/8 (rejected).
512 px (N=3): all of the above 3/3 except JPEG q50 0/3 and transpose 0/3.
Limits: tiny payload; geometric transforms (shift/transpose/crop) and size-changing resize are not handled.

## Min-max-normalised generators (exp20/20b/24/24b/24c)
The affine map can be recovered from the key-derived carriers (estimated a, b match truth to <1 %), and variance matching adds nothing. The residual loss is intrinsic: min-max stretches the field and raises node noise ~12 %. Oracle (a,b) still gives ~1 % raw BER at the fixed-contract bit loading. Re-calibrated loading restores BER ≤0.5 % at: gradient128 9,266 bits (50 % of 18,434), gradient256 33,114 bits (60 % of 55,596), value256 10,001 bits (54 % of 18,461); value128 found no config within the search. Not wired into the codec (our own generator uses the fixed contract).

## Corrections to earlier claims
* Key-derived carrier octaves do NOT increase capacity (exp19b). They remain useful for the id search and wrong-key rejection.
* "Carrier check false accepts 0/4,000" (exp15) was for 8 ids; with a 2^16 id search the check alone passes by chance (hence the second-channel check and the AEAD as the real boundary).

## Update 2026-10-18 (second pass)
### Min-max tier now in the codec (tier "mm"; exp27)
Host generators that min-max-normalise each channel are supported for gradient 128/256 and value 256. The affine map is recovered from the key-derived carriers inside `LatentChannel.estimate`; bit loading is the std table minus the calibrated reductions (exp24b/24c). Full-capacity round trips through the public API: gradient128 12/12 (790 B payload vs 1,825 B std), value256 8/8 (790 B vs 1,825 B), gradient256 6/6 (3,274 B vs 5,551 B). Cost: 43–59 % of standard capacity. Decoder tries tiers robust -> std -> mm.
### CNN steganalysis at 256 px (exp17, SRNet-style, 720 train / 360 test, seed 42, N=600 per class before splitting)
LSB-replace positive control: corrected AUC 1.000. GLC standard tier: 0.532 (bootstrap CI 0.502–0.596). GLC robust tier: 0.524 (CI 0.502–0.584). Together with 128 px (0.502–0.522 over 3 seeds) the detector never separates GLC from honest covers beyond ~0.03 of chance; the CI lower bound is pinned at 0.5 by the max(AUC,1−AUC) convention. One seed only at 256 px; not run at 512 px for the CNN.
### CA-HBRE under the same feature detector (exp28; 512 px, BC7, 1,200 B payload, N=50+50)
GBM 0.832, RF 0.702 (GLC gradient-512 with the same features and N=200+200: 0.512 / 0.501).
### Generator-mismatch limit (exp29; 256 px, N=100+100) — a real limitation
GLC covers vs textures from the CA-HBRE procedural generator: 1.000 / 1.000; GLC stego vs the same: 1.000 / 1.000; gradient-noise covers vs value-noise covers: 1.000 / 1.000. GLC is only undetectable relative to a warden whose notion of "honest" is the SAME generator. It does not hide among arbitrary real-world ORM maps; testing against real/artist assets was not possible here.

### Third pass (2026-10-18/19)
* **Failure rate (exp30a, first attempt, full capacity)**: gradient128 0/300, value128 3/300 (1.0 %), value256 1/120 (0.8 %), gradient256 0/60 -- feeds the p_fail term of the security theorem (docs/SECURITY_THEOREM.md).
* **Robust tier geometry (exp30b, 256 px, N=5, 0 WRONG)**: transpose, rotate 90/180, mirror, mip level 128, size 192, upscale to 512, 128-px + transpose, 1-px wrap shift, (3,-5) px and (7,7)+transpose zero-fill shifts: 5/5 each; crop 8 px + rescale 0/5 (not handled). Wrong-key cost with the geometry search is ~10-30 s (`geometry=False` disables it).
* **Real assets (exp31; WaterBottle, FlightHelmet x5, BoomBox ORM maps, 315 crops of 256 px)**: real vs GLC covers GBM/RF 0.998/1.000; real asset vs real asset 0.999 (mean of 21 pairs, min 0.988); real vs marginal-matched generator 0.997/1.000. The realism gap is large and a marginal-matched shaping does not close it.
* **CNN seed 1 at 256 px (exp17)**: GLC standard 0.535 (CI 0.502-0.598); seed 42 was 0.532.
