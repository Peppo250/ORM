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
- [x] CNN value512 at 1000/class, CPU: LSB control 1.000; GLC seeds 42 / 1 / 2 = 0.536 [0.502, 0.580] / 0.541 [0.503, 0.590] / 0.505 [0.501, 0.554] (mean 0.527). Filled in Table `tab:cnn` (2026-12-19). GPU re-run of seed 42 on an RTX 4050 (torch 2.14.1+cu130): `exp17_cnn_value512n1000_gpu.json` — a cross-hardware reproduction, not used in the paper tables.
- [x] Data availability (2026-12-19): `data/` (grouped results, logs, samples, dataset verification, environment, SHA-256 manifest), `results.txt` generated from the JSONs, availability paragraph and repository URL in `paper/main.tex`.
- [x] Desktop app (2026-12-19): `desktop_app.py` (tkinter) replaces the Flask web UI; Windows builds on the GitHub release; tests in `tests/`.
- [x] Paper/data sync (2026-12-20): `tools/paper_claims.py` checks every number in `paper/main.tex` against the result files (102 claims; `tests/test_paper_sync.py`); fixed p .63 -> .62 (Table glcauc), sign-bit "23-31%" -> "19-24%" (same base as the other hosts), scrypt timing tied to exp22; added exp37 (JPEG 4:2:0 vs 4:4:4) and the GPU CNN re-run.
- [x] Generator controls (2026-12-20): metallic-layer styling (`orm_hbre/metallic.py`, carries no payload), New variation, preview views; EXPERIMENTAL presets Smooth/Detailed (`glc.PRESETS`, calibrated by exp38 with per-octave raw BER <= 0.3 %, all 12 configurations validated). Not part of the paper's claims.
- [ ] Optional, for the paper: an equivalence test (TOST) on the GLC detection AUCs to show "within +/-0.05 of chance" rather than only "not significant"; larger-N CNN runs now that the GPU works (6 min per model).
- [ ] Optional: steganalysis of the presets at N >= 300 with the paper's detectors before any claim about them.
- [x] Real BC7/BC1 encoder validation (DirectXTex texconv): robust tier 30/30 under both; see docs/PAPER_EXPERIMENTS.md, Exp 35. ASTC / engine import still untested.
- [ ] Remaining red TODO markers in `paper/main.tex` (data markers and code URL are done): add co-authors, affiliation, biography, funding, AI-assistance disclosure if the publisher requires it.

## Paper
- [ ] Write the paper (two-column article, pdflatex; IEEEtran not installed). Sections: intro, related work, threat model, GLC method, security theorem, experiments, limitations.
- [ ] Figures from result JSONs only; every number traceable; verification checklist (cross-refs, percentages, undefined acronyms).
- [ ] Related work to cite: SparSamp 2503.19499, PRoADS 2603.10314, Meteor ePrint 2021/686, Deep Steganalysis 1806.10443, Chen et al. 1811.03732, Pang & Bai 2504.12579, Diffusion-Stego 2305.18726 (verify title/authors). Do NOT cite 2504.19454 as an image method.
- Limitations to state honestly: security holds only relative to the warden's reference generator (real-asset and generator-mismatch AUC ~1.0); fixed normalisation; small robust payloads (153/726 B); crop+rescale unsupported; small CNN samples; corrected AUC floor is 0.5.

## Housekeeping
- Scratch datasets (real assets, CNN datasets) live in GLC_TMP / the system temp dir and are not in the repo; regenerate with exp17_gen_data.py / exp31 download steps.
- Prior paper: HBRE, Sci. Reports, DOI 10.1038/s41598-026-69716-8.
