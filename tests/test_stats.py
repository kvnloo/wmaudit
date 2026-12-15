import numpy as np
import pytest

from wmaudit import stats


def test_wilson_matches_published_values():
    # Newcombe (1998), Statistics in Medicine 17:857-872, table I, method 3.
    assert stats.wilson(81, 263) == pytest.approx((0.2553, 0.3662), abs=1e-4)
    assert stats.wilson(15, 148) == pytest.approx((0.0624, 0.1605), abs=1e-4)
    assert stats.wilson(0, 20) == pytest.approx((0, 0.1611), abs=1e-4)
    assert stats.wilson(1, 29) == pytest.approx((0.0061, 0.1718), abs=1e-4)


@pytest.mark.parametrize("tasks", [50, 200])
def test_detectable_gap_is_found_four_times_in_five(tasks):
    gap = stats.detectable_gap(tasks)
    rng = np.random.default_rng(0)
    a, b = rng.binomial(tasks, 0.5 - gap / 2, 200_000) / tasks, rng.binomial(tasks, 0.5 + gap / 2, 200_000) / tasks
    pooled = (a + b) / 2
    found = np.abs(a - b) > 1.96 * np.sqrt(2 * pooled * (1 - pooled) / tasks)
    assert found.mean() == pytest.approx(0.8, abs=0.04)  # Outcomes are discrete, so the power moves in jumps.


def test_tasks_needed_inverts_detectable_gap():
    for gap in (0.05, 0.1, 0.25):
        tasks = stats.tasks_needed(gap)
        assert stats.detectable_gap(tasks) <= gap < stats.detectable_gap(tasks - 1)
    assert stats.detectable_gap(1) == 1.0


def test_fisher_by_hand():
    assert stats.fisher(3, 3, 0, 3) == pytest.approx(2 / 20)  # 1 of 20 ways to place 3 successes, and its mirror image.
    assert stats.fisher(1, 2, 1, 2) == 1
    assert stats.fisher(0, 5, 0, 9) == stats.fisher(5, 5, 9, 9) == 1


def test_fisher_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(200):
        tasks = rng.integers(1, 1200, 2)
        solved = rng.integers(0, tasks + 1)
        expected = scipy_stats.fisher_exact([solved, tasks - solved]).pvalue
        assert stats.fisher(*map(int, (solved[0], tasks[0], solved[1], tasks[1]))) == pytest.approx(expected, abs=1e-9)


def test_mcnemar_by_hand():
    assert stats.mcnemar([1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0]) == pytest.approx(2 / 32)  # All 5 split one way.
    assert stats.mcnemar([1, 1, 0], [1, 1, 0]) == 1  # Nothing splits them.
    assert stats.mcnemar([1, 0], [0, 1]) == 1
    with pytest.raises(ValueError, match="same tasks"):
        stats.mcnemar([1, 0], [1])


def test_mcnemar_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(200):
        tasks = int(rng.integers(1, 400))
        a, b = rng.random(tasks) < rng.random(), rng.random(tasks) < rng.random()
        only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
        expected = scipy_stats.binomtest(only_a, only_a + only_b).pvalue if only_a + only_b else 1.0
        assert stats.mcnemar(a.tolist(), b.tolist()) == pytest.approx(expected, abs=1e-9)


def test_holm_by_hand():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == [1.0, 1.0]
