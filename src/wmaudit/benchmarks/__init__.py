"""Benchmarks that can be audited by name: name -> function that builds the benchmark from a seed."""

from __future__ import annotations

import importlib
import re
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from wmaudit.benchmark import Benchmark

GRID9 = ("l0", "l1", "l2", "l3", "l4", "l5")
GRID9_FAR = ("l0", "l1", "l2", "l4")  # Where CleanJepa defines distant goals (`eval_plan.py --far`).
GOALS = r"(-(?P<offset>\d+)-(?P<budget>\d+))?"
CLEAR = r"(-(?P<protocol>moderate|strict|clear-id|clear-standard|clear-hard))?"  # CLEAR-LeWM's protocols.
NAMES = (
    "tworoom, cube, cube-from-10, pusht, reacher, tworoom-strict, pusht-moderate, reacher-clear-hard and the like, "
    "grid9, grid9-l0 to grid9-l5, grid9-far, grid9-l0-far, grid9-multimaze-l1, grid9-multimaze-l2, "
    "grid9-multimaze-l1-seen, grid9-multimaze-l2-seen, locks or module:function"
)


def find(name: str) -> dict[str, Callable[[int], Benchmark]]:
    """Look up a benchmark by name.

    Names are `tworoom`, `cube`, `pusht` and `reacher`, `tworoom-50-100` and the like (goals 50 steps ahead, a budget
    of 100 steps; any numbers will do), `cube-from-10` and `cube-50-100-from-10` (every task starts at frame 10 of its
    episode), `tworoom-strict`, `pusht-moderate`, `reacher-50-100-clear-hard` and the like (CLEAR-LeWM's protocols:
    `moderate` and `strict` on all four worlds, and `clear-id`, `clear-standard` and `clear-hard` on Cube, Push-T and
    Reacher), `grid9-l0` to `grid9-l5`, `grid9` for all six, `grid9-l0-far` and the like (CleanJepa's distant goals, on
    L0, L1, L2 and L4), `grid9-far` for those four, `grid9-multimaze-l1`, `grid9-multimaze-l2`,
    `grid9-multimaze-l1-seen`, `grid9-multimaze-l2-seen` (and `grid9-multimaze` / `grid9-multimaze-seen`),
    `locks`, and `module:function` for your own.
    """
    if name == "locks":
        from wmaudit.benchmarks.locks import Locks

        return {name: Locks}
    if match := re.fullmatch(rf"tworoom{GOALS}(-(?P<protocol>moderate|strict))?", name):
        from wmaudit.benchmarks.tworoom import TwoRoom

        return {name: partial(TwoRoom, protocol=match["protocol"], **numbers(match))}
    if match := re.fullmatch(rf"cube{GOALS}(-from-(?P<frame>\d+))?", name):
        with packages("cube"):
            from wmaudit.benchmarks.cube import Cube

        return {name: partial(Cube, **numbers(match))}
    if match := re.fullmatch(rf"cube{GOALS}{CLEAR}", name):
        with packages("cube"):
            from wmaudit.benchmarks.cube import Cube

        return {name: partial(Cube, protocol=match["protocol"], **numbers(match))}
    if match := re.fullmatch(rf"pusht{GOALS}{CLEAR}", name):
        with packages("pusht"):
            from wmaudit.benchmarks.pusht import PushT

        return {name: partial(PushT, protocol=match["protocol"], **numbers(match))}
    if match := re.fullmatch(rf"reacher{GOALS}{CLEAR}", name):
        with packages("reacher"):
            from wmaudit.benchmarks.reacher import Reacher

        return {name: partial(Reacher, protocol=match["protocol"], **numbers(match))}
    if match := re.fullmatch(r"grid9-multimaze(-(?P<level>l[12]))?(?P<seen>-seen)?", name):
        from wmaudit.benchmarks.grid9_multimaze import MULTIMAZE_LEVELS, Grid9MultiMazeOOD

        split = "seen" if match["seen"] else "unseen"
        levels = [match["level"]] if match["level"] else MULTIMAZE_LEVELS
        suffix = "-seen" if split == "seen" else ""
        return {f"grid9-multimaze-{level}{suffix}": partial(Grid9MultiMazeOOD, level, split) for level in levels}
    if match := re.fullmatch(r"grid9(-(?P<level>l[0-5]))?(?P<far>-far)?", name):
        far, allowed = bool(match["far"]), GRID9_FAR if match["far"] else GRID9
        if match["level"] not in (None, *allowed):
            raise ValueError(f"CleanJepa defines distant goals on {', '.join(GRID9_FAR)} only, not on {match['level']}")
        with packages("grid9"):
            from wmaudit.benchmarks.grid9 import Grid9

        levels = [match["level"]] if match["level"] else allowed
        return {f"grid9-{level}{match['far'] or ''}": partial(Grid9, level, far=far) for level in levels}
    if ":" in name:
        module, function = name.split(":", 1)
        if (here := str(Path.cwd())) not in sys.path:
            sys.path.insert(0, here)  # An installed command does not look in the current folder by itself.
        return {name: getattr(importlib.import_module(module), function)}
    raise ValueError(f"unknown benchmark {name!r}: use {NAMES}")


def numbers(match: re.Match[str]) -> dict[str, int]:
    """The numbers that a name gives, by what they mean."""
    return {key: int(value) for key, value in match.groupdict().items() if value and value.isdigit()}


@contextmanager
def packages(extra: str) -> Iterator[None]:
    """If an import in here fails, say how to install what the benchmark needs."""
    try:
        yield
    except ImportError as error:
        install = f'pip install "wmaudit[{extra}] @ git+https://github.com/plouis01/wmaudit"'
        raise ImportError(f"{error}. This benchmark needs more packages: {install}") from error
