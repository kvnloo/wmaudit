"""Reference policies. None of them learns anything, so each score is a line that a world model has to clear."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from wmaudit.benchmark import Benchmark, Recording


class Policy(Protocol):
    """Anything that can be scored: the reference policies below, or a wrapper around your model."""

    def start(self, bench: Benchmark) -> None:
        """Called once, after the tasks are reset."""

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        """Return (B, A) actions. Rows of tasks that are not `active` (B,) are ignored."""


class Rest:
    """Do nothing."""

    def start(self, bench: Benchmark) -> None:
        pass

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        return bench.rest_actions()


class Random(Rest):
    """Uniform random actions."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        return bench.random_actions(self.rng)


class Straight(Rest):
    """Head straight for the goal as if nothing were in the way: what can be solved without planning."""

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        return bench.straight_actions()


class Best(Rest):
    """The best policy the benchmark knows, usually computed from its exact dynamics."""

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        return bench.best_actions(steps_left)


class Lookup:
    """Copy recorded actions: what can be solved by remembering the training data.

    For every task, scan all recorded segments that fit in the steps left. Score each by the distance from its
    first frame to the current state plus the distance from its last frame to the goal, take the best one, and play
    the single action recorded at its start. Then look again from wherever that action led. Ties are broken at random.

    Args:
        view: Which features to compare. In "state" the lookup has perfect perception; in a pixel view it gets
            the same inputs as a model that plans from images.
        skip_source: Ignore the episode a task was cut from, and its copies, to see what the rest of the data gives
            away.
        seed: Breaks the ties.
    """

    STEP_COST = 0.01  # Tolerances per step: among equally good segments, prefer the short one.
    TIE = 0.002  # Tolerances: segments this close to the best are as good. Covers rounding errors in float32.
    FRAMES = 2**16  # How many frames to search first. Affects the speed, not the choice.

    def __init__(self, view: str = "state", skip_source: bool = False, seed: int = 0):
        self.view, self.skip_source, self.seed = view, skip_source, seed

    def start(self, bench: Benchmark) -> None:
        self.rng = np.random.default_rng([self.seed, 2])
        self.to_states = Distance(bench.recording.views[self.view].states, bench.recording.padding)
        to_goal = goal_distances(bench, self.view, self.skip_source)
        self.miss = to_goal[..., 1:].min(-1)  # (B, E) how close each episode gets to each goal.
        # Adding the cost of time here lets one sliding minimum handle segments of every length.
        self.time_cost = self.STEP_COST * np.arange(to_goal.shape[-1], dtype=to_goal.dtype)
        self.goal_cost = to_goal + self.time_cost

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        actions, state = bench.recording.actions, bench.state(self.view)
        chosen = np.zeros((len(active), actions.shape[-1]), actions.dtype)
        for rows in batches(np.flatnonzero(active), frames=self.goal_cost[0].size):
            for task, near in zip(rows, self.to_states(state[rows])):
                chosen[task] = actions[self.search(task, near[:, :-1], steps_left)]
        return chosen

    def search(self, task: int, near: np.ndarray, steps_left: int) -> tuple[int, int]:
        """The episode and frame where the best segment starts, given how near (E, T - 1) each first frame is.

        No segment costs less than the gaps between its episode and the current state and goal. So search the episodes
        with the smallest gaps, and add more until the gaps of the rest are too large to win or tie.
        """
        gaps = near.min(1) + self.miss[task]
        order, count = gaps.argsort(), max(1, self.FRAMES // near.shape[1])
        while True:
            episodes = np.sort(order[:count])
            ends = sliding_min(self.goal_cost[task, episodes, 1:], steps_left)  # The best last frame after each frame.
            cost = near[episodes] + ends - self.time_cost[:-1]
            limit = cost.min() + self.TIE
            if count >= len(order) or gaps[order[count]] > limit:
                break
            count *= 4
        episode, frame = np.unravel_index(self.rng.choice(np.flatnonzero(cost <= limit)), cost.shape)
        return episodes[episode], frame


class PlanningLookup:
    """Plan on the recorded moves: what can be solved by remembering the training data and planning with it.

    Frames that are identical in a view are one state. The recorded actions say where each action led from it, and how
    often. Dynamic programming turns that into the chance to reach the goal within the steps left. The policy plays the
    action with the highest chance, and among equals the one that arrives soonest. Ties are broken at random. If the
    current frame or the goal was never recorded, or no recorded moves link them in time, it acts at random.

    That takes frames that repeat exactly, so the audit runs it only on benchmarks that are `discrete`.

    Args:
        view: Which features to compare. In "state" it has perfect perception; in a pixel view it gets the same inputs
            as a model that plans from images.
        skip_source: Ignore the episode a task was cut from, and its copies, to see what the rest of the data gives
            away.
        seed: Breaks the ties, and draws the random actions.
    """

    STEP_COST = 1e-6  # Share of the chance per step: among equally good actions, prefer the one that arrives sooner.
    TIE = 1e-9  # Share of the chance: actions this close to the best are as good. Covers rounding errors.

    def __init__(self, view: str = "state", skip_source: bool = False, seed: int = 0):
        self.view, self.skip_source, self.seed = view, skip_source, seed

    def start(self, bench: Benchmark) -> None:
        # Like the random actions of an audit, so that both solve the same tasks where nothing was recorded.
        self.rng = np.random.default_rng([self.seed, 1])
        recording, view = bench.recording, bench.recording.views[self.view]
        used = recording.training[:, None] & ~recording.padding
        self.dtype = view.states.dtype
        state, self.states = number(view.states, used)  # S different states.
        goal, goals = number(view.goals, used)

        # The recording as P choices, each an action recorded in a state, and M moves, each a choice and where it led.
        steps = used[:, 1:]  # (E, T - 1) bool, the steps between two frames of `used`.
        before, after = state[:, :-1][steps], state[:, 1:][steps]
        actions, action = np.unique(recording.actions[:, :-1][steps], axis=0, return_inverse=True)
        choices, choice = np.unique(before * len(actions) + action.ravel(), return_inverse=True)
        moves, move, count = np.unique(choice * len(self.states) + after, return_inverse=True, return_counts=True)
        self.before, self.actions = choices // len(actions), actions[choices % len(actions)]
        self.choice, self.after = np.divmod(moves, len(self.states))

        self.best = []  # For each task, see `plan`.
        episode, copies = np.nonzero(steps)[0], groups(recording)
        for source, key in zip(bench.source, keys(bench.goal(self.view), view.goals.dtype)):
            arrived = np.zeros(len(self.states), bool)
            arrived[state[used & (goal == goals.get(key, -1))]] = True
            kept = count
            if self.skip_source and source >= 0:
                kept = count - np.bincount(move[copies[episode] == copies[source]], minlength=len(count))
            self.best.append(self.plan(arrived, kept, bench.budget))

    def plan(self, arrived: np.ndarray, count: np.ndarray, budget: int) -> np.ndarray:
        """(budget, P) bool, the choices that are the best in their state with 1, 2 and up to `budget` steps left.

        Args:
            arrived: (S,) bool, the states that are at the goal.
            count: (M,) how often each move was recorded.
            budget: Steps allowed per task.
        """
        best = np.zeros((budget, len(self.before)), bool)
        chance = count / np.maximum(np.bincount(self.choice, count), 1)[self.choice]
        first = np.flatnonzero(np.diff(self.before, prepend=-1))  # The first choice in each state that has any.
        value = arrived.astype(float)  # (S,) the chance to arrive from each state, at first with no step left.
        for left in range(budget if arrived.any() else 0):
            worth = np.bincount(self.choice, chance * value[self.after])  # (P,) the chance to arrive after each choice.
            top = np.zeros(len(value))
            top[self.before[first]] = np.maximum.reduceat(worth, first)
            best[left] = (worth > 0) & (worth >= (1 - self.TIE) * top[self.before])
            value = np.where(arrived, 1 + (left + 1) * self.STEP_COST, top)
        return best

    def act(self, bench: Benchmark, active: np.ndarray, steps_left: int) -> np.ndarray:
        chosen = bench.random_actions(self.rng).astype(self.actions.dtype)
        for task, key in enumerate(keys(bench.state(self.view), self.dtype)):
            if active[task] and key in self.states:
                best = np.flatnonzero(self.best[task][steps_left - 1] & (self.before == self.states[key]))
                if len(best):
                    chosen[task] = self.actions[self.rng.choice(best)]
        return chosen


class Distance:
    """Euclidean distances from query points to all recorded frames, in the precision of the frames.

    Distances to padding mean nothing, but they are finite even where the padding is not.
    """

    def __init__(self, frames: np.ndarray, padding: np.ndarray):
        self.shape = frames.shape[:2]
        points = frames.reshape(-1, frames.shape[-1]).astype(np.result_type(frames, np.float32))
        points[padding.ravel()] = points[padding.argmin()]  # A frame that is not padding.
        self.centre = points.mean(0)  # Distances do not change, but their rounding error shrinks.
        points -= self.centre
        self.points, self.squares = points, np.einsum("ij,ij->i", points, points)
        # Anything closer than this (squared) counts as identical. It is rounding error, capped at 1% of the tolerance.
        self.noise = min(points.shape[1] * np.finfo(points.dtype).eps * self.squares.max(), 0.01**2)

    def __call__(self, queries: np.ndarray) -> np.ndarray:
        """(B, D) -> (B, E, T)"""
        queries = queries.astype(self.points.dtype) - self.centre
        squared = queries @ self.points.T  # The rest happens in place, because these arrays can be large.
        squared *= -2
        squared += self.squares
        squared += (queries**2).sum(1)[:, None]
        squared[squared < self.noise] = 0
        return np.sqrt(squared, out=squared).reshape(-1, *self.shape)


def goal_distances(bench: Benchmark, view: str, skip_source: bool = False) -> np.ndarray:
    """(B, E, T) distance from every recorded frame to every goal, infinite where the frame may not be used: in padding,
    in episodes held out of training, and with `skip_source` in the episode that a task was cut from and its copies."""
    recording = bench.recording
    distance = Distance(recording.views[view].goals, recording.padding)(bench.goal(view))
    distance[:, recording.padding] = np.inf
    distance[:, ~recording.training] = np.inf
    if skip_source:
        copies = groups(recording)
        cut = bench.source >= 0
        distance[cut[:, None] & (copies[bench.source][:, None] == copies)] = np.inf  # The own episode and its copies.
    return distance


def groups(recording: Recording) -> np.ndarray:
    """(E,) a number for each episode, shared by the episodes that are copies of one another."""
    return np.arange(len(recording.lengths)) if recording.copies is None else recording.copies


def number(frames: np.ndarray, used: np.ndarray) -> tuple[np.ndarray, dict[bytes, int]]:
    """Number the different frames of a recording.

    Args:
        frames: (E, T, D) features of the recorded frames.
        used: (E, T) bool, the frames to number.

    Returns:
        (E, T) the number of each frame, shared by identical frames, and -1 for frames not in `used`. And the numbers by
        the key of their frame (see `keys`).
    """
    numbers: dict[bytes, int] = {}
    result = np.full(used.shape, -1)
    result[used] = [numbers.setdefault(key, len(numbers)) for key in keys(frames[used], frames.dtype)]
    return result, numbers


def keys(frames: np.ndarray, dtype: np.dtype) -> list[bytes]:
    """(N, D) features -> N keys, which are the same for identical frames only. In the precision of `dtype`."""
    return [frame.tobytes() for frame in frames.astype(dtype) + 0.0]  # Adding 0 turns -0 into 0.


def exposed(bench: Benchmark) -> np.ndarray:
    """(B,) bool, tasks cut from an episode that is training data or that has copies in the training data."""
    recording, source = bench.recording, bench.source
    copies = groups(recording)
    trained = np.isin(copies, copies[recording.training])  # (E,) episodes whose group has a training episode.
    return (source >= 0) & trained[np.maximum(source, 0)]


def batches(tasks: np.ndarray, frames: int, pairs: int = 2**24) -> list[np.ndarray]:
    """Split task indices so that a batch compares at most `pairs` tasks and frames at a time, which bounds memory.

    A recording with more frames than that gets one task per batch.
    """
    size = max(1, pairs // frames)
    return [tasks[i : i + size] for i in range(0, len(tasks), size)]


def sliding_min(x: np.ndarray, width: int) -> np.ndarray:
    """Minimum of `x[..., i : i + width]` for every i.

    Combining two windows gives one up to twice as wide, so this takes few passes however wide the window is.
    """
    result, covered, n = x.copy(), 1, x.shape[-1]
    while covered < min(width, n):
        shift = min(covered, width - covered)
        result[..., : n - shift] = np.minimum(result[..., : n - shift], result[..., shift:])
        covered += shift
    return result
