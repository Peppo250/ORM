"""
channel_stats.py
=================
Per-channel statistical diagnostics that feed the eligibility policy in
relabel.py.

The central empirical question this module supports:

    HBRE's angular half-bin relabeling is statistically safe because the
    two half-bins of any angular bin have (very close to) EQUAL population
    density -- an isotropy property of phase on a circle for the kind of
    procedural normal maps used in the original paper. On a bounded linear
    channel (roughness, metallic, AO) there is no such guarantee: a bin
    can have wildly unequal density between its lower and upper half
    (e.g. the thin transition band of a bimodal metallic channel).

    So instead of assuming every bin is safe, we MEASURE bin-balance
    per channel and only permit relabeling in bins where the two halves
    are close enough in population that swapping membership doesn't
    perturb the marginal histogram beyond a tolerance.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


@dataclass
class BinBalanceReport:
    n_bins: int
    bin_edges: np.ndarray          # (n_bins + 1,)
    lower_counts: np.ndarray       # (n_bins,) population in each bin's lower half
    upper_counts: np.ndarray       # (n_bins,) population in each bin's upper half
    imbalance: np.ndarray          # (n_bins,) |lower - upper| / (lower + upper), in [0, 1]; NaN if empty
    safe_bins: np.ndarray          # (n_bins,) bool -- imbalance below tolerance

    def safe_bin_fraction(self) -> float:
        return float(self.safe_bins.mean())


def analyze_bin_balance(channel: np.ndarray, n_bins: int, imbalance_tolerance: float) -> BinBalanceReport:
    """Measure, per bin, how population-balanced the lower vs. upper half is.

    channel: float array in [0, 1], any shape (will be flattened).
    n_bins: number of coarse bins partitioning [0, 1].
    imbalance_tolerance: a bin is "safe" for relabeling if
        |lower - upper| / (lower + upper) <= imbalance_tolerance.
    """
    flat = channel.ravel()
    width = 1.0 / n_bins
    # Sub-bin edges at half-bin resolution let us get lower/upper counts
    # for every bin in one histogram call.
    sub_edges = np.linspace(0.0, 1.0, 2 * n_bins + 1)
    sub_counts, _ = np.histogram(flat, bins=sub_edges)
    lower_counts = sub_counts[0::2]
    upper_counts = sub_counts[1::2]

    total = lower_counts + upper_counts
    with np.errstate(invalid="ignore", divide="ignore"):
        imbalance = np.abs(lower_counts.astype(float) - upper_counts.astype(float)) / total
    imbalance = np.nan_to_num(imbalance, nan=1.0)  # empty bins treated as maximally unsafe (no data to justify safety)

    safe_bins = imbalance <= imbalance_tolerance
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    return BinBalanceReport(
        n_bins=n_bins,
        bin_edges=bin_edges,
        lower_counts=lower_counts,
        upper_counts=upper_counts,
        imbalance=imbalance,
        safe_bins=safe_bins,
    )


def bimodality_coefficient(channel: np.ndarray) -> float:
    """Sarle's bimodality coefficient. > 0.555 is the common rule-of-thumb
    threshold for "likely bimodal" (uniform distribution scores 0.555).
    Used only for reporting/diagnostics, not as an eligibility gate.
    """
    x = channel.ravel().astype(np.float64)
    n = x.size
    mean = x.mean()
    std = x.std(ddof=1)
    if std < 1e-12:
        return 0.0
    skew = np.mean(((x - mean) / std) ** 3)
    kurt = np.mean(((x - mean) / std) ** 4) - 3.0  # excess kurtosis
    denom = 3 * ((n - 2) ** 2) / ((n - 1) * (n - 3)) if n > 3 else 1.0
    bc = (skew ** 2 + 1) / (kurt + 3 + denom)
    return float(bc)
