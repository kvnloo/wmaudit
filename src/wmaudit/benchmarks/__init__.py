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
GOALS = r"(-(?P<offset>\d+)-(?P<budget>\d+))?"
NAMES = (
    "tworoom, cube, cube-from-10, pusht, reacher, reacher-strict, grid9, grid9-l0 to grid9-l5, locks or module:function"
)


def find(name: str) -> dict[str, Callable[[int], Benchmark]]:
    """Look up a benchmark by name.

    Names are `tworoom`, `cube`, `pusht` and `reacher`, `tworoom-50-100` and the like (goals 50 steps ahead, a budget
    of 100 steps; any numbers will do), `cube-from-10` and `cube-50-100-from-10` (every task starts at frame 10 of its
    episode), `reacher-strict` and `reacher-50-100-strict` (CLEAR-LeWM's strict protocol), `grid9-l0` to `grid9-l5`,
    `grid9` for all six, `locks`, and `module:function` for your own.
    """
    if name == "locks":
        from wmaudit.benchmarks.locks import Locks

        return {name: Locks}
    if match := re.fullmatch(rf"tworoom{GOALS}", name):
        from wmaudit.benchmarks.tworoom import TwoRoom

        return {name: partial(TwoRoom, **numbers(match))}
    if match := re.fullmatch(rf"cube{GOALS}(-from-(?P<frame>\d+))?", name):
        with packages("cube"):
            from wmaudit.benchmarks.cube import Cube

        return {name: partial(Cube, **numbers(match))}
    if match := re.fullmatch(rf"pusht{GOALS}", name):
        with packages("pusht"):
            from wmaudit.benchmarks.pusht import PushT

        return {name: partial(PushT, **numbers(match))}
    if match := re.fullmatch(rf"reacher{GOALS}(?P<strict>-strict)?", name):
        with packages("reacher"):
            from wmaudit.benchmarks.reacher import Reacher

        return {name: partial(Reacher, strict=bool(match["strict"]), **numbers(match))}
    levels = GRID9 if name == "grid9" else [lv for lv in GRID9 if name == f"grid9-{lv}"]
    if levels:
        with packages("grid9"):
            from wmaudit.benchmarks.grid9 import Grid9

        return {f"grid9-{level}": partial(Grid9, level) for level in levels}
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
