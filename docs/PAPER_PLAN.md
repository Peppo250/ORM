# GLC paper — plan and status (2026-10-15)

## Related work found so far (verify before citing)
- Chen, Zhou, Zhao, Chen, Zhang, Yu — "Distribution-Preserving Steganography Based on Text-to-Speech Generative Models" (arXiv 1811.03732).
  Maps encrypted message bits to Gaussian latent codes of a flow model (WaveGlow) and inverts them to recover the message. This is the closest
  prior art to the GLC principle; novelty must be positioned as: procedural PBR/ORM textures, closed-form linear lattice inversion,
  key-derived carrier octaves, octave bit-loading and per-size calibration, no neural generator.
- Pang, Bai — "Provable Secure Steganography Based on Adaptive Dynamic Sampling" (arXiv 2504.12579, 2025): seed-only model API, provably secure sampling.
- Kaptchuk et al. — "Meteor: Cryptographically Secure Steganography for Realistic Distributions" (CCS 2021, ePrint 2021/686).
- Boroumand, Chen, Fridrich — SRNet (IEEE TIFS 2019). Hopper/Langford/von Ahn 2002; Cachin 1998; Wu & Wang, reversible texture synthesis (IEEE TIP 2015).
- Still to fetch/confirm: SparSamp (2503.19499), Diffusion-Stego (2305.18726), arXiv 2504.19454 and 2603.10314, Yedroudj-Net, Xu-Net, S-UNIWARD/WOW, coverless steganography.

## Experiments still to run
1. Deep steganalysis (CNN) on GLC vs LSB / QIM / CA-HBRE at matched payload, with positive controls and bootstrap CIs.
2. Robust tier (coarse-octave payload + strong ECC) and mip-aware decoder; BC7/ASTC-sim capacity-robustness curve.
3. Ablations: carriers, dither, interleave, RS strength, bit-loading z; generator-mismatch test.
4. Min-max-normalised generator (affine estimation from carriers); second generator family.
5. Capacity theory check: log-det bound vs per-node sum vs achieved.
6. Linkage fix (image-id) built into the API and evaluated.
7. Figures + IEEE-style LaTeX paper compiled to PDF (pdflatex available; IEEEtran.cls is not installed, so use a two-column article layout).

## Status log (2026-10-16)
Related work confirmed by fetch: SparSamp (Wang et al., arXiv 2503.19499, 2025); Diffusion-Stego (arXiv 2305.18726; reported detection error ~0.31-0.43 on FFHQ, full title/authors NOT confirmed); PRoADS (Yan, Li, Xiao, Ren, arXiv 2603.10314, 2026); Meteor (Kaptchuk, Jois, Green, Rubin, CCS 2021, ePrint 2021/686); Deep Steganalysis (Wang, Dong, Qian, Tan, arXiv 1806.10443, 2018). arXiv 2504.19454 is an EC-encoding public-key stego paper (title/authors not shown) - do not cite until confirmed.
Exp17 (done): SRNet-style CNN (fixed KV high-pass front end, 840 train / 421 test, seed 42, 25 epochs, best-val checkpoint), 128px, 2 channels.
  gradient128: LSB-replace positive control corrected AUC 1.000; GLC 0.505 (bootstrap CI [0.501,0.564], upper-biased by max(AUC,1-AUC)).
  value128:    LSB-replace 1.000; GLC 0.502 (CI [0.501,0.561]).
  Caveats: small N, 128px only, CNN trained from scratch; best_val_auc 0.60 is max over epochs on 126 samples (selection noise), test AUC is the honest number.
Still outstanding: robust tier, ablations, min-max generator, log-det capacity check, linkage fix, figures, LaTeX paper.
