# CNN steganalysis datasets

The image datasets used to train and test the SRNet-style CNN (Exp 17) are too large for git.

| File | Size | SHA-256 | Used for |
|---|---|---|---|
| `ds_value512n1000.npz` | 682,515,260 B (651 MB) | `df0df0b4240b66ddc7825d47636e9f44d5c47bed1e9340cea1833509b71095d2` | Table *tab:cnn*, value 512, N = 1000/class (seeds 42, 1, 2 and the GPU re-run) |

**Download:** attached to the GitHub release
[`data-2026-12`](https://github.com/Peppo250/ORM/releases/tag/data-2026-12). Put it in the folder named by the
`GLC_TMP` environment variable (or the system temp folder) before running `experiments/exp17_cnn_steganalysis.py value512n1000`.

**Layout:** `X` uint8 `(3000, 2, 512, 512)` — channels R = occlusion, G = roughness; `T` = 0 cover, 1 GLC stego,
2 LSB-replacement control; `Y` = 0 cover, 1 stego. Row `3i` is cover *i*, `3i+1` GLC stego *i*, `3i+2` LSB control *i*.

**Regenerate** (≈22 min on 20 CPU cores):

```bash
set GLC_TMP=D:\scratch
python experiments/exp17_gen_data.py 512 value 1000      # writes ds_value512.npz; rename to ds_value512n1000.npz
```

The smaller datasets (gradient128, value128 with N = 700/class; gradient256, gradient256 robust with N = 600/class;
value512 with N = 300/class) were regenerated on demand and not kept; the same command with the matching size, basis and
N recreates them (`TIER=robust` for the robust set). Their first five images are in `../samples/cnn_datasets/`.

**Verification:** [`value512n1000_verification.json`](value512n1000_verification.json) — 20 indices (including the first
and last) regenerated with `experiments/exp17_gen_data.triplet`:

* covers and LSB controls: **byte-identical** to the stored file (20/20);
* GLC stego images: **decrypt with authentication to exactly the seeded payload** under the seeded key and attempt id
  (20/20). They are not byte-identical on regeneration because the codec draws a fresh AES-GCM nonce for every
  encryption, which the security of the scheme requires.

Re-run the check with `python tools/make_samples.py` (it finds the file via `GLC_TMP`, this folder, or the temp folder).
