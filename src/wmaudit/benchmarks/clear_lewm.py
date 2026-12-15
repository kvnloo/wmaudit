"""How CLEAR-LeWM (https://github.com/DavidSunok/CLEAR-LeWM) draws the tasks of its protocols, and which episodes it
holds out of training.

Its specification and its published results cover `moderate` and `strict`. It keeps three older protocols: `clear-id`,
and `clear-standard` and `clear-hard`, which cut their tasks from a fifth of the episodes held out of training. All five
leave out the tasks that start solved, and cut each task from another episode.
"""

from __future__ import annotations

import hashlib

import numpy as np

CURRENT = ("moderate", "strict")  # Those of its specification and its published results.
PROTOCOLS = (*CURRENT, "clear-id", "clear-standard", "clear-hard")
HELD_OUT = ("clear-standard", "clear-hard")
TASKS = 100  # In each of its lists of tasks.
FRACTION = 0.2  # Of the episodes, held out of training.


def check(protocol: str | None, known: tuple[str, ...] = PROTOCOLS) -> None:
    """Raise an error unless `protocol` is one of the `known` ones, or None for LeWM's own tasks."""
    if protocol not in (None, *known):
        raise ValueError(f"unknown protocol {protocol!r}: use one of {', '.join(known)}")


def sample(
    allowed: np.ndarray, protocol: str, seed: int, tasks: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Draw the tasks of a protocol like CLEAR-LeWM. Returns the episode that each task is cut from, the frame that it
    starts at, and the (E,) episodes held out of training, or None if the protocol holds none out.

    Args:
        allowed: (E, F) bool, the frames of each episode that the protocol lets a task start at.
        protocol: One of `PROTOCOLS`.
        seed: Draws the tasks, and decides which episodes are held out.
        tasks: Number of tasks, by default 100.
    """
    held = held_out(len(allowed), seed) if protocol in HELD_OUT else None
    if held is not None:
        allowed = allowed & held[:, None]
    return (*draw(allowed, seed, tasks or TASKS), held)


def draw(allowed: np.ndarray, seed: int, tasks: int) -> tuple[np.ndarray, np.ndarray]:
    """The episode that each task is cut from and the frame that it starts at, like CLEAR-LeWM's `sample_rows` for its
    episode-balanced protocols: as many episodes as tasks, at random among those with an allowed start, then one of
    those starts in each.

    Args:
        allowed: (E, F) bool, the frames of each episode that a task may start at.
        seed: Draws the tasks. Seeds 0, 1 and 42 give CLEAR-LeWM's published lists.
        tasks: Number of tasks, at most one per episode.
    """
    episodes = np.flatnonzero(allowed.any(1))
    if tasks > len(episodes):
        raise ValueError(f"{tasks} tasks from different episodes, but only {len(episodes)} episodes have any")
    rng = np.random.default_rng(seed)
    source = episodes[rng.choice(len(episodes), tasks, replace=False)]
    frame = np.array([rng.choice(np.flatnonzero(allowed[episode])) for episode in source])
    order = np.argsort(source)  # CLEAR-LeWM lists the tasks in the order of the data.
    return source[order], frame[order]


def held_out(episodes: int, seed: int) -> np.ndarray:
    """(E,) bool, the episodes that CLEAR-LeWM's `split_episode_ids` holds out of training: the fifth with the smallest
    hash of the seed and their number. It holds them out one by one, so copies of an episode can stay in training."""
    hashes = [hashlib.sha256(f"clear-lewm:{seed}:{episode}".encode()).digest()[:8] for episode in range(episodes)]
    order = np.argsort(np.array([int.from_bytes(h, "big") for h in hashes], np.uint64), kind="stable")
    held = np.zeros(episodes, bool)
    held[order[: max(1, round(episodes * FRACTION))]] = True
    return held


def last(goals: np.ndarray, hold: int) -> np.ndarray:
    """(E, T, G) features of the recorded frames -> (E, T, hold * G): those of each frame and of the `hold - 1` frames
    before it, for a test of success that has to pass `hold` steps in a row. A frame less than 1 from a goal ends that
    many steps in a row at it. The first frame of an episode stands in for the ones before it."""
    first, frames = goals[:, :1], goals.shape[1]
    earlier = [np.concatenate([np.repeat(first, k, 1), goals[:, : frames - k]], 1) for k in range(hold - 1, 0, -1)]
    return np.concatenate([*earlier, goals], -1)
