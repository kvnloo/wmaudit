"""Adapter for Push-T as LeWM evaluates it (https://github.com/lucas-maes/le-wm).

A round agent pushes a T-shaped block around a table. A task is a piece of a random training episode: start at one of
its frames, and bring the agent and the block back to where they were 25 steps later. Their positions together must
come within 20 pixels of those, and the block's angle within 20 degrees. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world stable-worldmodel's `PushT`, rebuilt on the physics engine that it uses,
pymunk. The training data are replays of 185 demonstrations, each 101 times with different noise. Played from the
start of an episode, the recorded actions give back the recorded states, in 99% of episodes to within 0.001 pixels.

CLEAR-LeWM's protocols draw other tasks: none that start solved, and each from another episode. Its strict protocol
counts the block alone, which has to stay within 10 pixels and 10 degrees of its goal for three steps in a row.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
import pymunk

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks import clear_lewm
from wmaudit.benchmarks.lewm import draw

SOURCE = "hf://datasets/galilai-group/lewm-pusht/pusht_expert_train.lance"
DATA = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wmaudit" / "pusht.npz"

# Lengths are in pixels of the 512x512 table, angles in radians, times in seconds.
TOLERANCE, ANGLE = 20.0, np.pi / 9
REACH = 100  # An action of 1 sets the agent's target 100 pixels away.
GAIN, DAMPING = 100, 20  # Of the controller that pulls the agent to its target.
SUBSTEPS, DT = 10, 0.01  # Per action.


@dataclass(frozen=True)
class Test:
    """What success takes: positions within `tolerance` pixels and the block's angle within `angle` radians, for `hold`
    steps in a row. The positions are those of the agent and the block together, or with `block_only` the block's."""

    tolerance: float = TOLERANCE
    angle: float = ANGLE
    block_only: bool = False
    hold: int = 1


LEWM = Test()  # Also that of CLEAR-LeWM's other protocols.
STRICT = Test(10.0, np.pi / 18, block_only=True, hold=3)  # CLEAR-LeWM's strict protocol.


class PushT(Benchmark):
    """Push-T with tasks drawn the way LeWM draws them. `PushT(42)` has the 50 tasks of its `eval.py`, and
    `PushT(42, protocol="strict")` the 100 of CLEAR-LeWM's strict protocol with seed 42.

    Views:
        state: The positions of the agent and the block, and the block's angle. The goal is the same, or under the
            strict test the block's position and angle in a frame and in the two before.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks: 50, or 100 under CLEAR-LeWM's protocols, as in their evaluations.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        protocol: Draw the tasks and test their success like one of CLEAR-LeWM's protocols: "moderate", "strict",
            "clear-id", "clear-standard" or "clear-hard".
    """

    start_counts = False

    def __init__(
        self, seed: int = 0, tasks: int | None = None, offset: int = 25, budget: int = 50, protocol: str | None = None
    ):
        clear_lewm.check(protocol)
        self.name = "pusht" if (offset, budget) == (25, 50) else f"pusht-{offset}-{budget}"
        self.test = STRICT if protocol == "strict" else LEWM
        self.budget, self.recording = budget, training_data(self.test)
        _, states, lengths = episodes()
        if protocol is None:
            self.source, self.frame = draw(lengths, seed, tasks or 50, offset)
        else:
            self.name += f"-{protocol}"
            allowed = clear_starts(states, lengths, protocol, offset)
            self.source, self.frame, heldout = clear_lewm.sample(allowed, protocol, seed, tasks)
            if heldout is not None:
                self.recording = replace(self.recording, heldout=heldout)
        self.start = states[self.source, self.frame].astype(np.float64)
        self.target = states[self.source, self.frame + offset].astype(np.float64)

    def reset(self) -> None:
        self.tables = [Table(state) for state in self.start]
        self.held = np.zeros(len(self.source), int)  # Steps in a row that ended at the goal.

    @property
    def states(self) -> np.ndarray:
        """(B, 7) where the agent is, where the block is and how it is turned, and how fast the agent moves."""
        return np.stack([table.state() for table in self.tables])

    def state(self, view: str) -> np.ndarray:
        return features(self.states, self.test)

    def goal(self, view: str) -> np.ndarray:
        if self.test == LEWM:
            return features(self.target)
        return np.tile(features(self.target, self.test, agent=False), self.test.hold)

    def success(self) -> np.ndarray:
        if self.test.hold == 1:
            return reached(self.states, self.target, self.test)
        return self.held >= self.test.hold

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        for task in np.flatnonzero(active):
            self.tables[task].step(actions[task])
        if self.test.hold > 1:
            near = reached(self.states, self.target, self.test)
            self.held = np.where(active, np.where(near, self.held + 1, 0), self.held)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 2)).astype(np.float32)

    def rest_actions(self) -> np.ndarray:
        """Keep the agent's target where the agent is. It still slows down from the speed it had."""
        return np.zeros((len(self.source), 2), np.float32)

    def straight_actions(self) -> np.ndarray:
        """Send the agent straight to where it has to be, as if the block were not there."""
        way = (self.target[:, :2] - self.states[:, :2]) / REACH
        return way / np.maximum(np.abs(way).max(1, keepdims=True), 1)

    def best_actions(self, steps_left: int) -> np.ndarray | None:
        """The recorded actions of the episode that a task was cut from.

        They miss a few goals, because a task starts 10 ms after its recorded frame (see `Table`): 0.2% of those 25
        steps ahead, and 3% of those 75 steps ahead. Nor need they stay at the goal, so under the strict test there is
        no best policy.
        """
        if self.test.hold > 1:
            return None
        frame = self.frame + self.budget - steps_left
        return self.recording.actions[self.source, np.minimum(frame, self.recording.actions.shape[1] - 1)]


class Table:
    """The world of one task, built like stable-worldmodel's `PushT` and set to a state like its `_set_state`."""

    def __init__(self, state: np.ndarray):
        self.space = pymunk.Space()
        self.space.gravity, self.space.damping = (0, 0), 0  # The block stops as soon as nothing pushes it.
        walls = [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]
        self.space.add(*(pymunk.Segment(self.space.static_body, a, b, 2) for a, b in walls))
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)  # Moved by its controller only, even through walls.
        self.space.add(self.agent, pymunk.Circle(self.agent, 15))
        bar, stem = [(-60, 30), (60, 30), (60, 0), (-60, 0)], [(-15, 30), (-15, 120), (15, 120), (15, 30)]
        self.block = pymunk.Body(1, 2 * pymunk.moment_for_poly(1, bar))  # The original counts the bar twice.
        shapes = [pymunk.Poly(self.block, bar), pymunk.Poly(self.block, stem)]
        self.block.center_of_gravity = (shapes[0].center_of_gravity + shapes[1].center_of_gravity) / 2
        self.space.add(self.block, *shapes)
        self.agent.velocity, self.agent.position = state[5:7].tolist(), state[:2].tolist()
        self.block.angle, self.block.position = float(state[4]), state[2:4].tolist()
        self.space.step(DT)  # The original does this too, so the agent moves on for 10 ms at its recorded speed.

    def step(self, action: np.ndarray) -> None:
        """Like `PushT.step`: set the agent's target once, then let the controller pull the agent there.

        In float64, as when the training data were recorded. LeWM's evaluation passes float32 actions, and then numpy 2
        rounds the controller's sums to float32.
        """
        target = self.agent.position + np.asarray(action, np.float64) * REACH
        for _ in range(SUBSTEPS):
            pull = GAIN * (target - self.agent.position) + DAMPING * (pymunk.Vec2d(0, 0) - self.agent.velocity)
            self.agent.velocity += pull * DT
            self.space.step(DT)

    def state(self) -> np.ndarray:
        """(7,) as stable-worldmodel records it."""
        agent, block = self.agent, self.block
        return np.array([*agent.position, *block.position, block.angle % (2 * np.pi), *agent.velocity])


def reached(states: np.ndarray, goals: np.ndarray, test: Test = LEWM) -> np.ndarray:
    """(B, 7) states, (B, 7) goals -> (B,) bool, like `PushT.eval_state`.

    The positions of the agent and the block together must be within 20 pixels of the goal's, so the agent counts as
    much as the block. The block's angle must be within 20 degrees. Other tests change the numbers, or count the block
    alone.
    """
    where = slice(2, 4) if test.block_only else slice(0, 4)
    near = np.linalg.norm(goals[:, where] - states[:, where], axis=1) < test.tolerance
    turn = np.abs(goals[:, 4] - states[:, 4])
    return near & (np.minimum(turn, 2 * np.pi - turn) < test.angle)


def clear_starts(states: np.ndarray, lengths: np.ndarray, protocol: str, offset: int) -> np.ndarray:
    """(E, T - offset) bool, the frames that CLEAR-LeWM lets a task start at: those with a goal `offset` steps later in
    the same episode, that do not start solved, and under `clear-hard` start at least 50 pixels from it.

    In float32, as CLEAR-LeWM measures them, so that the few starts at a threshold fall on the same side.
    """
    if not 0 < offset < states.shape[1]:
        raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {states.shape[1]} frames")
    starts, goals = states[:, :-offset], states[:, offset:]
    distance = np.linalg.norm(goals[..., :4] - starts[..., :4], axis=-1)
    turn = np.abs(goals[..., 4] - starts[..., 4])
    turn = np.minimum(turn, 2.0 * np.pi - turn)
    if protocol == "strict":
        solved = (np.linalg.norm(goals[..., 2:4] - starts[..., 2:4], axis=-1) < 10.0) & (np.degrees(turn) < 10.0)
    elif protocol == "moderate":
        solved = (distance < 20.0) & (np.degrees(turn) < 20.0)
    else:
        solved = (distance < TOLERANCE) & (turn < ANGLE)
    allowed = (np.arange(states.shape[1] - offset) < lengths[:, None] - offset) & ~solved
    return allowed & (distance >= 50.0) if protocol == "clear-hard" else allowed


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training data, padded with zeros: (E, T, 2) actions, (E, T, 7) states, and (E,) lengths."""
    if not DATA.exists():
        download()
    with np.load(DATA) as data:
        actions, states, lengths = data["action"], data["state"], data["lengths"]
    padding = np.arange(lengths.max()) >= lengths[:, None]
    padded = [np.zeros((*padding.shape, x.shape[-1]), x.dtype) for x in (actions, states)]
    for x, rows in zip(padded, (actions, states)):
        x[~padding] = rows
    return *padded, lengths


def download() -> None:
    """Read four columns of the training data from Hugging Face, and keep them in `DATA`."""
    import lance  # Only needed here.

    print(f"Reading the training data of Push-T from Hugging Face: 100 MB, kept in {DATA}", file=sys.stderr, flush=True)
    table = lance.dataset(SOURCE, version=1).to_table(columns=["episode_idx", "step_idx", "action", "state"])
    episode, step = (table[name].to_numpy() for name in ("episode_idx", "step_idx"))
    lengths = np.bincount(episode)
    if (np.diff(episode) < 0).any() or (step != np.concatenate([np.arange(n) for n in lengths])).any():
        raise ValueError(f"{SOURCE} does not list the frames of each episode in order")
    rows = {name: table[name].combine_chunks() for name in ("action", "state")}
    arrays = {name: np.asarray(x.flatten()).reshape(len(x), x.type.list_size) for name, x in rows.items()}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    unfinished = DATA.with_name("unfinished-" + DATA.name)
    np.savez(unfinished, lengths=lengths, **arrays)
    unfinished.replace(DATA)


@cache
def training_data(test: Test = LEWM) -> Recording:
    actions, states, lengths = episodes()
    # Half the memory, and precise enough: the table is 51 tolerances wide or less.
    view = features(states, test).astype(np.float32)
    goals = view
    if test != LEWM:
        goals = clear_lewm.last(features(states, test, agent=False).astype(np.float32), test.hold)
    _, copies = np.unique(states[:, 0], axis=0, return_inverse=True)  # Replays of a demonstration start alike.
    return Recording(actions, lengths, {"state": View(view, goals)}, copies.ravel())


def features(states: np.ndarray, test: Test = LEWM, agent: bool = True) -> np.ndarray:
    """(..., 7) states -> (..., 6) the positions of the agent and the block and the block's angle, in tolerances of a
    test. Without the `agent`, (..., 4).

    Positions within 20 pixels together are less than 1 apart, and so are angles within 20 degrees, as points on a
    circle. So two states less than 1 apart pass both tests of success.
    """
    angle = states[..., 4].astype(np.float64)
    turn = np.stack([np.cos(angle), np.sin(angle)], -1) / (2 * np.sin(test.angle / 2))
    return np.concatenate([states[..., 0 if agent else 2 : 4] / test.tolerance, turn], -1)
