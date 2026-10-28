# GLC — security statement (draft for the paper)

## Objects
* Generator `Gen`: deterministic map from a lattice `v ∈ R^n` (per channel) to an 8-bit ORM image (fixed shaping, fixed rendering; the metallic channel comes from a 32-bit seed).
  Honest sampler `H`: `v ~ N(0, I_n)` i.i.d., metallic seed uniform.
* `Enc_K(m)`: container → AEAD (key PRF(master,"enc/id"), 96-bit nonce, AAD binds format/size/basis/tier/id) → RS → `⊕` whitening stream → keyed bit permutation → k-bit Gray symbols `m_j` → `v_j = Φ⁻¹((m_j+u_j)/2^{k_j})` with keyed dither `u_j`; k=0 (key-derived carrier) nodes use `v_j = Φ⁻¹(u_j)`. `master = scrypt(K)`; every stream is `AES-256-CTR` under `HMAC-SHA256(master, label‖id)`; `id` is a fresh 16-bit public value. The sender re-draws `id` (≤ 8 times) until its own decode verifies.
* Game `IND-CHA` (indistinguishability under chosen-hiddentext attack): the adversary adaptively submits messages `m_1..m_q` (within capacity) and receives either `Enc_K(m_i)` (real) or independent honest samples from `H` (ideal). It does not know `K`. `Adv(A) = |Pr[A^real = 1] − Pr[A^ideal = 1]|`.

## Theorem 1 (distribution preservation)
For any distinguisher `A` making `q` queries and running in time `t`:

  `Adv(A) ≤ Adv_PRF(t′, q·σ) + q(q−1)/2^(b+1) + q·p_fail`

where `b = 16` is the attempt-id width, `σ` the stream length per image, `Adv_PRF` the combined PRF/PRP advantage against HMAC-SHA256 and AES-256 (negligible), and `p_fail = max_m Pr[first attempt fails verification]`.
**Proof sketch.**
1. *PRF replacement.* Replace every keyed stream (whitening, pad, permutation, dither, carrier, metallic seed) with truly uniform strings; cost `Adv_PRF`. (The master key is treated as uniform here: see Remark 1.)
2. *Exactness of the lattice.* With uniform whitening, the transmitted symbol string is uniform whatever the RS codeword / AEAD ciphertext / pad are (a one-time pad); the keyed permutation and Gray labelling are bijections, so each `m_j` is uniform on `{0..2^k−1}` and independent of the others. With `u_j` uniform on `[0,1)` independent of `m_j`, `(m_j+u_j)/2^k` is uniform on `[0,1)`, hence `v_j ~ N(0,1)` exactly; k=0 nodes are `Φ⁻¹(uniform)`. So the ideal-world lattice is distributed as `H`, and the image is the same deterministic function of it. (53-bit uniform discretisation error ≤ 2^-53 per node, negligible.)
3. *Stream reuse.* Pad/dither/whitening are fresh per (K, id). Two of the q images share an id with probability ≤ `q(q−1)/2^(b+1)`; on a collision the two images are linkable (same dither/whitening) — this term is the linkability bound, not a confidentiality loss (the AEAD key is also per-id and its nonce is random).
4. *Closed-loop conditioning.* The output is the first verified attempt, i.e. an honest sample conditioned on the event `V` (verification success). For any event `E`: `|Pr[E|V] − Pr[E]| ≤ Pr[¬V]`; per query this is ≤ `p_fail`, giving the last term. ∎

**Measured p_fail** (full-capacity random payload, single attempt, random id; exp30a): gradient 128: 0/300 (95 % CI upper 1.2 %), value 128: 3/300 (1.0 %, CI 0.2–2.9 %), value 256: 1/120 (0.8 %, CI ≤ 4.6 %), gradient 256: 0/60 (CI upper 6.0 %). Taking `p_fail ≤ 1 %` as the working value, one image costs ≤ 1 % advantage; at partial load `p_fail` is smaller. For deployments needing a tighter bound: lower the payload fraction or raise RS parity, which drives `p_fail` towards 0.

## Remark 1 (key entropy)
`K` is a password. The stego image is an offline verification oracle (carrier pre-check, then the AEAD tag, false-accept 2^-128), so an adversary that finds `K` wins. Success probability after spending `T` scrypt evaluations is ≤ `T / 2^H` for a key of min-entropy `H` bits. Per-guess cost measured: scrypt(2^16, 8, 1) ≈ 0.15–0.19 s and 64 MiB per core, plus the id search 0.09–0.6 s. The theorem is therefore "computational indistinguishability for keys that the adversary cannot guess"; no claim is made for low-entropy passwords.

## Theorem 2 (confidentiality / integrity)
Under the key, the payload is protected by AES-256-GCM with a per-(K,id) key, random 96-bit nonce and 128-bit tag: IND-CCA and ciphertext integrity (INT-CTXT) with AAD binding (format, size, basis, tier, id). Tamper tests: 84/84 single-bit flips rejected; mixed-message covers rejected.

## What is not claimed
1. *Warden with the key.* Not covered.
2. *Generator mismatch.* Security is relative to the warden's reference distribution being `Gen`. If the warden's reference is different (another generator, or real artist textures), cover and stego alike are separable (exp29: AUC 1.000; exp31: real crops vs GLC covers 0.998/1.000; **real asset vs real asset 0.999 mean over 21 pairs**, so non-membership in a known asset's distribution is not by itself evidence of steganography).
3. *Channel changes.* Lossless storage is assumed for the standard tier. The robust tier tolerates BC7/BC1/JPEG q≥75 (q50 at 256 px mostly)/noise/resize/mip/flip/rotate/transpose/translation (≤24 px) but not crop+rescale.
4. *Finite-precision effects.* The theorem treats rendering as an exact function of the lattice; a warden that exploits the 8-bit quantisation sees the same quantisation in honest samples.
5. *Learned detectors.* Theorem 1 bounds all distinguishers (information-theoretic up to PRF); the empirical CNN/GBM results are consistency checks, not a substitute.
