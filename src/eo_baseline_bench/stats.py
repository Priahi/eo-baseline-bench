"""Paired tests, percentile bootstrap intervals, and Benjamini-Hochberg FDR.

The signed-rank statistic is W+, the sum of midranks of the positive
differences after zero differences are dropped (Wilcoxon, 1945). For
``n <= 16`` the p-value is the exact tail over the ``2^n`` sign assignments.
Larger ``n`` uses a normal approximation with the tie correction and a
continuity correction of 1/2.

The paired permutation test is the sign-flip randomization of the same
differences. ``n <= 16`` enumerates every assignment. Larger ``n`` uses a
Monte Carlo sample that includes the observed assignment in the tail, so
the p-value cannot be zero.

``bootstrap_mean_ci`` is the percentile interval of the sample mean
(Efron, 1979).

Adjusted p-values follow Benjamini and Hochberg (1995): after sorting the
finite p-values, ``q_(k) = min_{j >= k} (m / j) p_(j)``, clipped to 1.
The runner applies that adjustment to the Wilcoxon family only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EXACT_MAX_N = 16


@dataclass(frozen=True)
class WilcoxonResult:
    """Result of one paired signed-rank test.

    ``p_greater`` is the one-sided tail for a positive shift (arm above
    baseline). ``p_two_sided`` is the probability of a statistic at least as
    far from the null mean. Both are ``None`` when every difference is zero.
    """

    statistic: float
    p_greater: float | None
    p_two_sided: float | None
    n: int
    method: str
    degenerate: bool


def paired_wilcoxon(arm: np.ndarray, baseline: np.ndarray) -> WilcoxonResult:
    """Paired test of ``arm - baseline`` on matched seeds (or other pairs)."""

    left = np.asarray(arm, dtype=np.float64).ravel()
    right = np.asarray(baseline, dtype=np.float64).ravel()
    if left.shape != right.shape:
        raise ValueError("paired samples must have the same length")
    if left.size == 0:
        raise ValueError("paired sample is empty")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("paired samples must be finite")
    return wilcoxon_differences(left - right)


def wilcoxon_differences(differences: np.ndarray) -> WilcoxonResult:
    """Signed-rank test from already paired differences."""

    diffs = np.asarray(differences, dtype=np.float64).ravel()
    if diffs.size == 0:
        raise ValueError("differences are empty")
    if not np.isfinite(diffs).all():
        raise ValueError("differences must be finite")
    kept = diffs[diffs != 0.0]
    if kept.size == 0:
        return WilcoxonResult(0.0, None, None, 0, "none", True)

    ranks = _average_ranks(np.abs(kept))
    positive = kept > 0.0
    statistic = float(np.sum(ranks[positive]))
    if kept.size <= _EXACT_MAX_N:
        greater, two_sided = _exact_tails(ranks, statistic)
        method = "exact"
    else:
        greater, two_sided = _normal_tails(ranks, statistic)
        method = "normal"
    return WilcoxonResult(statistic, greater, two_sided, int(kept.size), method, False)


@dataclass(frozen=True)
class PermutationResult:
    """Sign-flip test of paired differences.

    ``statistic`` is the mean of the non-zero differences. ``p_greater`` is
    the share of sign assignments whose mean is at least that large. Both
    the statistic and the p-value are degenerate when every difference is 0.
    """

    statistic: float
    p_greater: float | None
    n: int
    n_perm: int
    method: str
    degenerate: bool


@dataclass(frozen=True)
class BootstrapCI:
    """Percentile interval for a sample mean."""

    mean: float
    low: float
    high: float
    n_boot: int
    alpha: float


def paired_permutation(
    arm: np.ndarray,
    baseline: np.ndarray,
    *,
    n_perm: int = 9999,
    seed: int = 0,
) -> PermutationResult:
    """Sign-flip test of ``arm - baseline`` on matched seeds (or other pairs)."""

    left = np.asarray(arm, dtype=np.float64).ravel()
    right = np.asarray(baseline, dtype=np.float64).ravel()
    if left.shape != right.shape:
        raise ValueError("paired samples must have the same length")
    if left.size == 0:
        raise ValueError("paired sample is empty")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("paired samples must be finite")
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    return signflip_differences(left - right, n_perm=n_perm, seed=seed)


def signflip_differences(
    differences: np.ndarray,
    *,
    n_perm: int = 9999,
    seed: int = 0,
) -> PermutationResult:
    """Sign-flip test from already paired differences."""

    diffs = np.asarray(differences, dtype=np.float64).ravel()
    if diffs.size == 0:
        raise ValueError("differences are empty")
    if not np.isfinite(diffs).all():
        raise ValueError("differences must be finite")
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    kept = diffs[diffs != 0.0]
    if kept.size == 0:
        return PermutationResult(0.0, None, 0, 0, "none", True)
    observed = float(kept.mean())
    if kept.size <= _EXACT_MAX_N:
        p_greater = _exact_signflip(kept, observed)
        return PermutationResult(observed, p_greater, int(kept.size), 1 << int(kept.size), "exact", False)
    p_greater = _monte_carlo_signflip(kept, observed, n_perm=n_perm, seed=seed)
    return PermutationResult(observed, p_greater, int(kept.size), n_perm, "monte-carlo", False)


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapCI:
    """Percentile bootstrap confidence interval for the mean of ``values``."""

    sample = np.asarray(values, dtype=np.float64).ravel()
    if sample.size == 0:
        raise ValueError("bootstrap sample is empty")
    if not np.isfinite(sample).all():
        raise ValueError("bootstrap sample must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    mean = float(sample.mean())
    if sample.size == 1:
        return BootstrapCI(mean, mean, mean, n_boot, alpha)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sample.size, size=(n_boot, sample.size))
    means = sample[draws].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return BootstrapCI(mean, low, high, n_boot, alpha)


def benjamini_hochberg(
    p_values: list[float | None],
    alpha: float = 0.05,
) -> tuple[list[bool], list[float | None]]:
    """Return ``(reject, adjusted_p)`` in the input order.

    ``None`` and non-finite p-values stay out of the family and come back as
    ``(False, None)``. ``adjusted_p <= alpha`` is the reject bit.
    """

    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    raw = np.array(
        [np.nan if value is None else float(value) for value in p_values],
        dtype=np.float64,
    )
    reject = [False] * len(p_values)
    adjusted: list[float | None] = [None] * len(p_values)
    member = np.isfinite(raw)
    if not member.any():
        return reject, adjusted

    index = np.flatnonzero(member)
    family = raw[index]
    order = np.argsort(family, kind="mergesort")
    ranked = family[order]
    count = int(ranked.size)
    running = 1.0
    q_ranked = np.empty(count, dtype=np.float64)
    for position in range(count - 1, -1, -1):
        candidate = float(ranked[position] * count / (position + 1))
        if candidate < running:
            running = candidate
        q_ranked[position] = min(running, 1.0)
    q_family = np.empty(count, dtype=np.float64)
    q_family[order] = q_ranked
    for slot, q_value in zip(index, q_family, strict=True):
        adjusted[int(slot)] = float(q_value)
        reject[int(slot)] = bool(q_value <= alpha)
    return reject, adjusted


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.shape[0], dtype=np.float64)
    start = 0
    size = int(values.shape[0])
    while start < size:
        stop = start + 1
        while stop < size and ordered[stop] == ordered[start]:
            stop += 1
        # Ranks are 1-based. A tie takes the mean of the covered ranks.
        average = (start + 1 + stop) / 2.0
        ranks[order[start:stop]] = average
        start = stop
    return ranks


def _exact_tails(ranks: np.ndarray, statistic: float) -> tuple[float, float]:
    size = int(ranks.shape[0])
    masks = np.arange(1 << size, dtype=np.uint32)
    bits = ((masks[:, None] >> np.arange(size, dtype=np.uint32)) & 1).astype(np.float64)
    null = bits @ ranks
    greater = float(np.count_nonzero(null >= statistic - 1e-8) / null.size)
    center = size * (size + 1) / 4.0
    distance = abs(statistic - center)
    two_sided = float(np.count_nonzero(np.abs(null - center) >= distance - 1e-8) / null.size)
    return min(greater, 1.0), min(two_sided, 1.0)


def _normal_tails(ranks: np.ndarray, statistic: float) -> tuple[float, float]:
    size = int(ranks.shape[0])
    _values, counts = np.unique(ranks, return_counts=True)
    tie_term = float(np.sum(counts.astype(np.float64) ** 3 - counts) / 48.0)
    variance = size * (size + 1) * (2 * size + 1) / 24.0 - tie_term
    if variance <= 0.0:
        return 1.0, 1.0
    sigma = math.sqrt(variance)
    mean = size * (size + 1) / 4.0
    greater_z = (statistic - mean - 0.5) / sigma
    two_z = (abs(statistic - mean) - 0.5) / sigma
    if two_z < 0.0:
        two_z = 0.0
    greater = _normal_sf(greater_z)
    two_sided = min(1.0, 2.0 * _normal_sf(two_z))
    return greater, two_sided


def _normal_sf(z: float) -> float:
    """Upper tail of the standard normal."""

    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _exact_signflip(diffs: np.ndarray, observed: float) -> float:
    size = int(diffs.shape[0])
    masks = np.arange(1 << size, dtype=np.uint32)
    bits = ((masks[:, None] >> np.arange(size, dtype=np.uint32)) & 1).astype(np.float64)
    signs = 1.0 - 2.0 * bits
    stats = (signs * diffs[None, :]).mean(axis=1)
    return float(np.count_nonzero(stats >= observed - 1e-12) / stats.size)


def _monte_carlo_signflip(diffs: np.ndarray, observed: float, *, n_perm: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, diffs.shape[0]))
    stats = (signs * diffs).mean(axis=1)
    count = float(np.count_nonzero(stats >= observed - 1e-12))
    return (count + 1.0) / (float(n_perm) + 1.0)
