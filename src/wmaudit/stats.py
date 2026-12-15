"""Statistics for success rates measured on a few dozen tasks."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil, comb, sqrt
from statistics import NormalDist


def wilson(solved: int, tasks: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of the success rate `solved / tasks`."""
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p, scale = solved / tasks, 1 + z * z / tasks
    mid = (p + z * z / (2 * tasks)) / scale
    half = z * sqrt(p * (1 - p) / tasks + z * z / (4 * tasks * tasks)) / scale
    return max(0.0, mid - half), min(1.0, mid + half)


def _tasks(gap: float, alpha: float, power: float) -> float:
    """Tasks per model (a real number) at which a true `gap` around 50% is found with this power."""
    z_alpha, z_power = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    return ((z_alpha * sqrt(0.5) + z_power * sqrt(0.5 - gap * gap / 2)) / gap) ** 2


def tasks_needed(gap: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Tasks per model needed to tell apart two success rates that truly differ by `gap`.

    Two-sided test of two independent rates, normal approximation, rates centred on 50% (the worst case).
    """
    return ceil(_tasks(gap, alpha, power))


def detectable_gap(tasks: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true gap between two models that this many tasks each reveal (inverse of `tasks_needed`)."""
    low, high = 1e-6, 1.0
    if _tasks(high, alpha, power) > tasks:
        return 1.0  # Too few tasks to separate even 0% from 100%.
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if _tasks(mid, alpha, power) > tasks else (low, mid)
    return high


def fisher(solved_a: int, tasks_a: int, solved_b: int, tasks_b: int) -> float:
    """Exact two-sided p-value of "A and B are equally good", when each was scored on its own draw of tasks."""
    solved = solved_a + solved_b
    counts = range(max(0, solved - tasks_b), min(solved, tasks_a) + 1)  # What A can have solved, given the total.
    ways = [comb(tasks_a, k) * comb(tasks_b, solved - k) for k in counts]
    observed = comb(tasks_a, solved_a) * comb(tasks_b, solved_b)
    return sum(way for way in ways if way <= observed) / comb(tasks_a + tasks_b, solved)


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Exact two-sided p-value of "A and B are equally good", when both were scored on the same tasks.

    Only the tasks that one solves and the other does not tell them apart. If both are equally good, each of those is
    as likely to go one way as the other.
    """
    if len(a) != len(b):
        raise ValueError(f"{len(a)} outcomes against {len(b)}: both must be scored on the same tasks")
    only_a = sum(bool(x) and not y for x, y in zip(a, b))
    only_b = sum(bool(y) and not x for x, y in zip(a, b))
    split = only_a + only_b
    return min(1.0, 2 * sum(comb(split, k) for k in range(min(only_a, only_b) + 1)) / 2**split)


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values: comparing them with 0.05 keeps the chance of any false alarm below 5%."""
    adjusted, worst = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        worst = max(worst, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = worst
    return adjusted
