# GLC / CA-HBRE follow-up — project status and TODO (snapshot 2026-10-28)

## Done (results in experiments/results_glc/*.json)
- GLC codec v3: scrypt KDF, HMAC-PRF, AES-CTR PRG, AES-GCM AEAD with AAD, 16-bit attempt id with closed-loop verify, multi-cover with message id.
- Tiers: std, robust (survives BC7/BC1/JPEG q>=75/blur/resize; geometry fallback for dihedral, translation, rescale), mm (min-max normalised host).
- Security: docs/SECURITY_THEOREM.md, SECURITY_V3.md; exp22 (id search, wrong-key, tamper, linkage).
- Steganalysis: GBM/RF feature detectors (exp25), SRNet-style CNN (exp17; 128px 3 seeds, 256px seeds 42 and 1), CA-HBRE same-detector comparison (exp28).
- Ablations (exp19), capacity vs theory, capacity/reliability (exp26), robust and mm end-to-end (exp23, exp27), generator mismatch (exp29), geometry/failure modes (exp30), real assets (exp31).

## Done 2026-10-28 (see docs/PAPER_EXPERIMENTS.md, "Update (2026-10-28)")
- [x] exp32 matched-payload comparison at N=300/class: LSB-replace, LSB-matching, S-UNIWARD all AUC ~1.00 at every load; GLC 0.50-0.55, all pairwise differences significant.
- [x] exp32b S-UNIWARD sanity check: simulator behaves correctly; full detection is due to near-noise-free procedural covers.
- [x] exp33 robustness comparison table (LSB / LSB-M / GLC std / GLC robust raw BER under BC7/BC1/JPEG/noise/resize).
- [x] exp34 latent sign-bit baseline vs calibrated loading (2.0-3.8x more reliable bits lossless; no advantage under BC7).
- [x] CNN gradient256 seed 2 (0.510) and value512 (GLC 0.567 [0.504, 0.645], LSB control 1.00).

## Remaining / optional
- [ ] CNN value512 at larger N and more seeds (current result inconclusive, n_test=180).
- [ ] Optional: SRM-style rich-model detector (SPAM is covered by exp32 at N=300).

## Paper
- [ ] Write the paper (two-column article, pdflatex; IEEEtran not installed). Sections: intro, related work, threat model, GLC method, security theorem, experiments, limitations.
- [ ] Figures from result JSONs only; every number traceable; verification checklist (cross-refs, percentages, undefined acronyms).
- [ ] Related work to cite: SparSamp 2503.19499, PRoADS 2603.10314, Meteor ePrint 2021/686, Deep Steganalysis 1806.10443, Chen et al. 1811.03732, Pang & Bai 2504.12579, Diffusion-Stego 2305.18726 (verify title/authors). Do NOT cite 2504.19454 as an image method.
- Limitations to state honestly: security holds only relative to the warden's reference generator (real-asset and generator-mismatch AUC ~1.0); fixed normalisation; small robust payloads (153/726 B); crop+rescale unsupported; small CNN samples; corrected AUC floor is 0.5.

## Housekeeping
- Scratch datasets (real assets, CNN datasets) live in GLC_TMP / the system temp dir and are not in the repo; regenerate with exp17_gen_data.py / exp31 download steps.
- Prior paper: HBRE, Sci. Reports, DOI 10.1038/s41598-026-69716-8.
