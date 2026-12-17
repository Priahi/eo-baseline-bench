"""Paired Wilcoxon signed-rank tests and Benjamini-Hochberg FDR.

The signed-rank statistic is W+, the sum of midranks of the positive
differences after zero differences are dropped (Wilcoxon, 1945). For
``n <= 16`` the p-value is the exact tail over the ``2^n`` sign assignments.
Larger ``n`` uses a normal approximation with the tie correction and a
continuity correction of 1/2.

Adjusted p-values follow Benjamini and Hochberg (1995): after sorting the
finite p-values, ``q_(k) = min_{j >= k} (m / j) p_(j)``, clipped to 1.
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
