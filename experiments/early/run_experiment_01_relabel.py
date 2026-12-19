"""
Experiment 1: does generalized (non-circular) half-bin relabeling hold up
per channel?

For each of AO / Roughness / Metallic, on a synthetic procedural ORM
texture, we:

  1. Compute deterministic capacity metrics: eligible-pixel fraction and
     raw bit capacity (contribution 6: asymmetric capacity across
     physically meaningful channels).
  2. Embed a full-capacity random payload and verify bit-perfect
     extraction (correctness of the core mechanism).
  3. Compare the cover vs. stego channel histograms with a two-sample
     Kolmogorov-Smirnov test (contribution 1: does distribution-preserving
     relabeling actually hold without angular topology?).
  4. Report Sarle's bimodality coefficient per channel as context for why
     metallic behaves differently from roughness/AO.

Everything reported here is deterministic (no ML classifier), matching
the reproducibility-first design principle carried over from the
normal-map paper's revision.
"""

from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # repo root

import numpy as np
from scipy import stats

from orm_hbre.procedural import generate_orm
from orm_hbre.channel_stats import bimodality_coefficient
from orm_hbre.relabel import RelabelConfig, compute_eligibility, embed, extract


def run_for_seed(seed: int, config: RelabelConfig, shape=(512, 512)):
    tex = generate_orm(shape=shape, seed=seed)
    channels = {
        "occlusion": tex.occlusion,
        "roughness": tex.roughness,
        "metallic": tex.metallic,
    }

    rows = []
    for name, channel in channels.items():
        elig = compute_eligibility(channel, config)
        capacity_bits = elig.capacity_bits()
        eligible_frac = elig.eligible_fraction()

        rng = np.random.default_rng(seed * 1000 + hash(name) % 1000)
        payload = rng.integers(0, 2, size=capacity_bits, dtype=np.uint8)

        stego, elig_used = embed(channel, payload, config, elig=elig)
        recovered = extract(stego, config, elig_used)
        bit_perfect = bool(np.array_equal(payload, recovered))

        ks_stat, ks_pvalue = stats.ks_2samp(channel.ravel(), stego.ravel())

        bc_cover = bimodality_coefficient(channel)
        bc_stego = bimodality_coefficient(stego)

        rows.append(dict(
            seed=seed,
            channel=name,
            n_pixels=channel.size,
            eligible_fraction=eligible_frac,
            capacity_bits=capacity_bits,
            bits_per_eligible_pixel=1.0 if capacity_bits > 0 else 0.0,
            bit_perfect_roundtrip=bit_perfect,
            ks_statistic=ks_stat,
            ks_pvalue=ks_pvalue,
            bimodality_cover=bc_cover,
            bimodality_stego=bc_stego,
            safe_bin_fraction=elig.balance_report.safe_bin_fraction(),
        ))
    return rows


def main():
    config = RelabelConfig(n_bins=32, imbalance_tolerance=0.08, margin_fraction=0.15)
    all_rows = []
    for seed in range(5):
        all_rows.extend(run_for_seed(seed, config))

    header = ["channel", "seed", "eligible_frac", "capacity_bits", "safe_bin_frac",
              "bit_perfect", "KS_stat", "KS_pvalue", "bimodality(cover)"]
    print("  ".join(f"{h:>16s}" for h in header))
    for r in all_rows:
        print("  ".join([
            f"{r['channel']:>16s}",
            f"{r['seed']:>16d}",
            f"{r['eligible_fraction']:>16.4f}",
            f"{r['capacity_bits']:>16d}",
            f"{r['safe_bin_fraction']:>16.4f}",
            f"{str(r['bit_perfect_roundtrip']):>16s}",
            f"{r['ks_statistic']:>16.6f}",
            f"{r['ks_pvalue']:>16.4f}",
            f"{r['bimodality_cover']:>16.4f}",
        ]))

    print()
    print("=== Aggregate summary (mean over 5 seeds, 512x512) ===")
    for channel in ["occlusion", "roughness", "metallic"]:
        rows = [r for r in all_rows if r["channel"] == channel]
        elig = np.mean([r["eligible_fraction"] for r in rows])
        cap = np.mean([r["capacity_bits"] for r in rows])
        ks = np.mean([r["ks_statistic"] for r in rows])
        ksp = np.mean([r["ks_pvalue"] for r in rows])
        bc = np.mean([r["bimodality_cover"] for r in rows])
        all_bp = all(r["bit_perfect_roundtrip"] for r in rows)
        print(f"{channel:10s}  eligible%={elig*100:6.2f}  capacity(bits)={cap:9.0f}  "
              f"KS_stat={ks:.6f}  KS_pvalue={ksp:.4f}  bimodality={bc:.3f}  "
              f"bit_perfect={all_bp}")


if __name__ == "__main__":
    main()
