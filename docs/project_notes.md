# Project notes (from the "Audio to Normal Map" Claude Project memory)

Researcher: Peppo, VIT Chennai (SCOPE). Prior paper: HBRE for normal-map steganography
(Sci. Reports, Sept 2026; co-authors Naman Jain, Mary Shamala L; earlier Porchezhian R).
Follow-up: CA-HBRE for ORM packed PBR textures, intended to stand on its own.

## Nine scoped contributions
1. Non-circular relabeling theory and eligibility criteria
2. The CA-HBRE framework
3. Compression-coupling-aware safety margins (BC7/ASTC vs BC5)
4. Joint vs independent channel embedding comparison
5. Render-level fidelity evaluation
6. Asymmetric capacity characterisation across O/R/M
7. Reproducibility-first empirical methodology
8. Cross-engine interoperability validation (not yet done)
9. Integrated security layer (AES-256-GCM / PBKDF2-SHA256 / Reed-Solomon)

## Methodology lessons carried from the HBRE revision
- Deterministic metrics first (GBM AUC varies across sklearn versions; seeds fixed here, sklearn 1.8.0, random_state=42).
- State the threat model explicitly up front (raw textures vs rendered outputs).
- Statistical-safety arguments must match the domain (circular vs bounded/bimodal).
- Treat compression coupling as first-class.
- Avoid undefined acronyms, verify cross-references and percentages, distinguish steganography from watermarking.
