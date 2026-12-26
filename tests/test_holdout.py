import numpy as np
import pytest

from prometheus_gap.chemistry import describe
from prometheus_gap.holdout import intervals, partitions


def test_group_partition_integrity():
    groups = np.repeat(np.arange(25), np.arange(1, 26))
    visits = np.zeros(len(groups), dtype=int)
    for fit, cal, test in partitions(groups, 42):
        assert sorted(np.concatenate([fit, cal, test])) == list(range(len(groups)))
        assert not set(groups[fit]) & set(groups[cal])
        assert not set(groups[test]) & set(groups[np.r_[fit, cal]])
        visits[test] += 1
    assert (visits == 1).all()


def test_scores_cannot_use_outer_labels():
    materials = [describe(f"Al{i}O") for i in range(1, 41)]
    x = np.asarray([m.features for m in materials])
    y = np.arange(len(x), dtype=float)
    split = (np.arange(20), np.arange(20, 32), np.arange(32, 40))

    def run():
        return list(intervals(materials, x, y, split, 42, ("median",), (0.1,)))

    original = run()
    assert len(original) == 2
    for _, tags, lo, hi in original:
        assert set(tags) == {"in_system"}
        # Rank ceil(13 * .9) = 12, residual 31 - median(0..19).
        np.testing.assert_allclose(lo, -12.0)
        np.testing.assert_allclose(hi, 31.0)
    y[split[2]] = np.nan
    for before, after in zip(original, run(), strict=True):
        for left, right in zip(before[1:], after[1:], strict=True):
            np.testing.assert_array_equal(left, right)
    y[split[1]] += 10
    assert run()[0][-1][0] == pytest.approx(41.0)
