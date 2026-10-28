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

## Done 2026-10-28 (second pass)
- [x] exp23 robust end-to-end at N=30 per size (0 WRONG in 840 decodes); exp33 robustness table at N=30.
- [x] exp36 SRM-style detector at N=300: GLC 0.514-0.540, baselines 1.000.
- [x] Paper draft in `paper/` (IEEE Access template, `main.tex`, `refs.bib`, `make_figures.py`); references verified via Crossref/arXiv.

## Remaining
- [ ] CNN value512 at 1000/class: LSB control and GLC seed 42 DONE (GLC 0.536 [0.502, 0.580], 4580 s). Seed 1 was stopped by hand at ~40 min (no mid-seed checkpoint); seeds 1 and 2 still to run, ~76 min each. Relaunch with `SEED=1`/`SEED=2` using the env from `experiments/run_cnn_value512_n1000.sh` (loop over `1 2` only), then fill Table `tab:cnn`. Original note: runs on CPU via `experiments/run_cnn_value512_n1000.sh` (logs in `experiments/logs/`, results `exp17_cnn_value512n1000*.json`). GPU torch download from download.pytorch.org kept stalling, so CPU only.
- [x] Real BC7/BC1 encoder validation (DirectXTex texconv): robust tier 30/30 under both; see docs/PAPER_EXPERIMENTS.md, Exp 35. ASTC / engine import still untested.
- [ ] Fill the red TODO markers in `paper/main.tex` after the two items above; add co-authors, affiliation, biography, funding, code URL, AI-assistance disclosure if the publisher requires it.

## Paper
- [ ] Write the paper (two-column article, pdflatex; IEEEtran not installed). Sections: intro, related work, threat model, GLC method, security theorem, experiments, limitations.
- [ ] Figures from result JSONs only; every number traceable; verification checklist (cross-refs, percentages, undefined acronyms).
- [ ] Related work to cite: SparSamp 2503.19499, PRoADS 2603.10314, Meteor ePrint 2021/686, Deep Steganalysis 1806.10443, Chen et al. 1811.03732, Pang & Bai 2504.12579, Diffusion-Stego 2305.18726 (verify title/authors). Do NOT cite 2504.19454 as an image method.
- Limitations to state honestly: security holds only relative to the warden's reference generator (real-asset and generator-mismatch AUC ~1.0); fixed normalisation; small robust payloads (153/726 B); crop+rescale unsupported; small CNN samples; corrected AUC floor is 0.5.

## Housekeeping
- Scratch datasets (real assets, CNN datasets) live in GLC_TMP / the system temp dir and are not in the repo; regenerate with exp17_gen_data.py / exp31 download steps.
- Prior paper: HBRE, Sci. Reports, DOI 10.1038/s41598-026-69716-8.
