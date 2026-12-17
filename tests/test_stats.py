"""Signed-rank tails and Benjamini-Hochberg adjusted p-values."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.stats import (
    benjamini_hochberg,
    bootstrap_mean_ci,
    paired_permutation,
    paired_wilcoxon,
    signflip_differences,
    wilcoxon_differences,
)


def test_equal_positive_differences_have_exact_one_sided_tail():
    result = wilcoxon_differences(np.ones(5))
    assert result.method == "exact"
    assert result.n == 5
    assert result.statistic == pytest.approx(15.0)
    assert result.p_greater == pytest.approx(1 / 32)
    assert result.p_two_sided == pytest.approx(2 / 32)
    assert result.degenerate is False


def test_hand_ranked_mixed_signs():
    # Absolute values 1, 2, 3 get ranks 1, 2, 3. Positive ranks are 1 and 3.
    result = wilcoxon_differences(np.array([1.0, -2.0, 3.0]))
    assert result.statistic == pytest.approx(4.0)
    assert result.p_greater == pytest.approx(3 / 8)


def test_tied_absolute_values_use_midranks():
    # Absolutes 1, 1, 2 -> midranks 1.5, 1.5, 3. Positive ranks sum to 4.5.
    result = wilcoxon_differences(np.array([1.0, -1.0, 2.0]))
    assert result.statistic == pytest.approx(4.5)
    assert result.p_greater == pytest.approx(3 / 8)
    assert result.p_two_sided == pytest.approx(6 / 8)


def test_zeros_are_dropped_and_all_zeros_are_degenerate():
    dropped = wilcoxon_differences(np.array([0.0, 1.0, 2.0]))
    reference = wilcoxon_differences(np.array([1.0, 2.0]))
    assert dropped.n == 2
    assert dropped.statistic == pytest.approx(reference.statistic)
    assert dropped.p_greater == pytest.approx(reference.p_greater)
    flat = wilcoxon_differences(np.zeros(4))
    assert flat.degenerate is True
    assert flat.p_greater is None
    assert flat.n == 0


def test_paired_input_checks():
    with pytest.raises(ValueError):
        paired_wilcoxon(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        wilcoxon_differences(np.array([np.nan]))


def test_normal_approximation_used_above_sixteen_pairs():
    result = wilcoxon_differences(np.ones(17))
    assert result.method == "normal"
    assert result.p_greater is not None
    assert 0.0 < result.p_greater < 0.01


def test_benjamini_hochberg_step_up():
    # Sorted 0.01, 0.03, 0.04, 0.20 against alpha 0.05.
    # Only the first clears k/m * alpha. Adjusted p-values are monotone.
    reject, adjusted = benjamini_hochberg([0.04, 0.01, 0.20, 0.03], alpha=0.05)
    assert reject == [False, True, False, False]
    assert adjusted[1] == pytest.approx(0.04)
    assert adjusted[3] == pytest.approx(0.04 * 4 / 3) or adjusted[3] <= adjusted[2]
    assert adjusted[2] == pytest.approx(0.20)
    finite = [value for value in adjusted if value is not None]
    assert finite == sorted(finite) or _sorted_in_rank_order(adjusted)


def _sorted_in_rank_order(adjusted):
    paired = sorted(
        ((p, q) for p, q in zip([0.04, 0.01, 0.20, 0.03], adjusted, strict=True)),
        key=lambda item: item[0],
    )
    qs = [item[1] for item in paired]
    return all(left <= right + 1e-12 for left, right in zip(qs, qs[1:], strict=False))


def test_benjamini_hochberg_skips_missing_p_values():
    reject, adjusted = benjamini_hochberg([None, 0.01], alpha=0.05)
    assert reject == [False, True]
    assert adjusted[0] is None
    assert adjusted[1] == pytest.approx(0.01)


def test_signflip_of_five_positive_pairs_is_one_in_thirty_two():
    result = signflip_differences(np.ones(5))
    assert result.method == "exact"
    assert result.n == 5
    assert result.n_perm == 32
    assert result.p_greater == pytest.approx(1 / 32)
    paired = paired_permutation(np.ones(5), np.zeros(5))
    assert paired.p_greater == pytest.approx(1 / 32)


def test_signflip_counts_the_assignments_by_hand():
    diffs = np.array([1.0, -2.0, 3.0])
    result = signflip_differences(diffs)
    size = diffs.size
    masks = np.arange(1 << size)
    bits = ((masks[:, None] >> np.arange(size)) & 1).astype(np.float64)
    signs = 1.0 - 2.0 * bits
    stats = (signs * diffs).mean(axis=1)
    expected = float(np.count_nonzero(stats >= diffs.mean() - 1e-12) / stats.size)
    assert result.p_greater == pytest.approx(expected)


def test_all_zero_differences_make_the_permutation_test_degenerate():
    result = signflip_differences(np.zeros(4))
    assert result.degenerate is True
    assert result.p_greater is None


def test_bootstrap_interval_collapses_on_a_constant_sample():
    interval = bootstrap_mean_ci(np.full(6, 0.25), n_boot=40, seed=1)
    assert interval.mean == pytest.approx(0.25)
    assert interval.low == pytest.approx(0.25)
    assert interval.high == pytest.approx(0.25)


def test_bootstrap_interval_covers_the_sample_mean():
    sample = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    interval = bootstrap_mean_ci(sample, n_boot=500, seed=3)
    assert interval.low <= interval.mean <= interval.high
    assert interval.mean == pytest.approx(float(sample.mean()))


def test_monte_carlo_signflip_is_deterministic_and_small_for_a_one_sided_shift():
    first = signflip_differences(np.ones(20), n_perm=400, seed=9)
    second = signflip_differences(np.ones(20), n_perm=400, seed=9)
    assert first.method == "monte-carlo"
    assert first.p_greater == pytest.approx(second.p_greater)
    assert first.p_greater is not None
    assert first.p_greater < 0.02


def test_scipy_exact_tail_matches_when_installed():
    scipy = pytest.importorskip("scipy")
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.zeros(5)
    ours = paired_wilcoxon(x, y)
    theirs = scipy.stats.wilcoxon(x, y, alternative="greater", method="exact", zero_method="wilcox")
    assert ours.p_greater == pytest.approx(float(theirs.pvalue), abs=1e-10)
    adjusted = scipy.stats.false_discovery_control([0.04, 0.01, 0.20, 0.03], method="bh")
    _reject, ours_q = benjamini_hochberg([0.04, 0.01, 0.20, 0.03], alpha=0.05)
    assert ours_q == pytest.approx(list(adjusted), abs=1e-10)
