"""Combination locks: a benchmark whose audit is known in advance, so it can test the auditor itself.

Every task is a lock with its own secret code. The next right digit moves the lock one notch; a wrong digit jams it
for good. Codes are independent, so a recording of one lock says nothing about another: a lookup opens exactly the
locks it has seen, plus lucky guesses. Each flaw that the auditor looks for is an argument here.
"""

from __future__ import annotations

import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View

REST = -1  # The action that enters nothing.


class Locks(Benchmark):
    """Locks with codes of `notches` digits, each out of `digits`.

    Args:
        seed: Draws the codes and which locks have which flaw.
        tasks: Number of locks to open.
        leaked: Share of tasks cut from a training episode, which is the only recording of that lock.
        recorded: Share of tasks that some other training episode solves.
        open: Share of tasks that start solved.
        broken: Share of tasks that no code can solve.
        plain: Share of tasks whose code is all zeros. If there are any, entering zeros is this world's straight line.
        heldout: Share of tasks cut from an episode that is held out of training, the only recording of that lock.
        copied: Share of tasks cut from an episode that is held out of training, but has a copy in training.
    """

    def __init__(
        self,
        seed: int = 0,
        tasks: int = 100,
        notches: int = 3,
        digits: int = 10,
        leaked: float = 0.0,
        recorded: float = 0.0,
        open: float = 0.0,
        broken: float = 0.0,
        plain: float = 0.0,
        heldout: float = 0.0,
        copied: float = 0.0,
    ):
        rng = np.random.default_rng(seed)
        self.name, self.budget, self.digits = "locks", notches, digits
        names = ["leaked", "recorded", "open", "broken", "plain", "heldout", "copied"]
        counts = [round(share * tasks) for share in (leaked, recorded, open, broken, plain, heldout, copied)]
        if sum(counts) > tasks:
            raise ValueError(f"the shares of {', '.join(names)} locks add up to more than 1")
        kinds = np.repeat(names, counts)
        self.kind = rng.permutation(np.append(kinds, np.full(tasks - len(kinds), "clean")))
        self.codes = rng.integers(0, digits, (tasks, notches))
        self.codes[self.kind == "broken"] = digits  # A digit that no policy can enter.
        self.codes[self.kind == "plain"] = 0

        # The recording opens the leaked, recorded and held-out locks, and as many locks that are not in the tasks. Then
        # come the copies of the copied locks.
        seen = np.flatnonzero(np.isin(self.kind, ["leaked", "recorded", "heldout", "copied"]))
        others, twice = np.arange(tasks, 2 * tasks), np.flatnonzero(self.kind[seen] == "copied")
        locks = np.concatenate([seen, others, seen[twice]])
        codes = np.concatenate([self.codes[seen], rng.integers(0, digits, (tasks, notches)), self.codes[seen[twice]]])
        frames = np.stack([features(locks, np.full(len(locks), t)) for t in range(notches + 1)], 1)
        actions = np.append(codes, np.full((len(locks), 1), REST), 1)[..., None]
        copies = heldout = None
        if np.isin(self.kind, ["heldout", "copied"]).any():
            heldout = np.isin(np.append(self.kind[seen], np.full(len(locks) - len(seen), "")), ["heldout", "copied"])
            copies = np.append(np.arange(len(seen) + tasks), twice)
        lengths, views = np.full(len(locks), notches + 1), {"state": View(frames, frames)}
        self.recording = Recording(actions, lengths, views, copies, heldout)
        self.source = np.full(tasks, -1)
        self.source[seen] = np.where(self.kind[seen] == "recorded", -1, np.arange(len(seen)))

    def reset(self) -> None:
        self.notch = np.where(self.kind == "open", self.budget, 0)
        self.jammed = np.zeros(len(self.kind), bool)

    def state(self, view: str) -> np.ndarray:
        return features(np.arange(len(self.kind)), self.notch)

    def goal(self, view: str) -> np.ndarray:
        return features(np.arange(len(self.kind)), np.full(len(self.kind), self.budget))

    def success(self) -> np.ndarray:
        return self.notch == self.budget

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        entered = active & ~self.jammed & (actions[:, 0] != REST) & (self.notch < self.budget)
        right = actions[:, 0] == self.codes[np.arange(len(self.kind)), np.minimum(self.notch, self.budget - 1)]
        self.notch = self.notch + (entered & right)
        self.jammed = self.jammed | (entered & ~right)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.integers(0, self.digits, (len(self.kind), 1))

    def rest_actions(self) -> np.ndarray:
        return np.full((len(self.kind), 1), REST)

    def straight_actions(self) -> np.ndarray | None:
        return np.zeros((len(self.kind), 1), int) if (self.kind == "plain").any() else None

    def best_actions(self, steps_left: int) -> np.ndarray:
        code = self.codes[np.arange(len(self.kind)), np.minimum(self.notch, self.budget - 1)]
        return np.where(code < self.digits, code, 0)[:, None]


def features(lock: np.ndarray, notch: np.ndarray) -> np.ndarray:
    """(B, 2): different locks are at least 10 tolerances apart, neighbouring notches 2."""
    return np.stack([10.0 * lock, 2.0 * notch], -1)
