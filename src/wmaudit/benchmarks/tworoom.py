"""Adapter for Two-Room as LeWM evaluates it (https://github.com/lucas-maes/le-wm), and as the moderate and strict
protocols of CLEAR-LeWM do (https://github.com/DavidSunok/CLEAR-LeWM).

An agent walks around two rooms joined by a door. A task is a piece of a random training episode: start at one of its
frames, and get within 16 pixels of where the agent was 25 steps later. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the rules and images stable-worldmodel's `TwoRoomEnv`, all rewritten in numpy. The
published data confirms them: they give back all its 920,809 positions exactly, and its images to within rounding.

CLEAR-LeWM's protocols draw other tasks: every goal is in the other room, none starts solved, and each is cut from
another episode. They also build another wall. LeWM's lets the agent through wherever its centre is level with the door,
even if its edge passes through the wall. With CLEAR-LeWM's, the whole agent has to fit. Where its edge touches the
wall, it slides along it. The strict test wants the agent within 8 pixels of the goal, and in the goal's room.

The training data stays the one recorded with LeWM's wall. Of its pieces of 25 steps that lead into the other room,
CLEAR-LeWM's wall allows only 5%, and the tasks are cut from those. For the reference policies, that means:

- `best_actions`, the recorded actions of a task's own episode, still solve every task. But the two walls stop the agent
  at slightly different places, so they end up to 2 pixels from the goal, not exactly at it.
- The lookups copy recorded actions as they are, also those that run into the new wall. There the agent slides along it
  or stops, and the lookup looks again from where it is. So they show what memory can do at least.
- `recorded_solutions` compares only where recorded pieces start and end, so it also finds pieces that the new wall
  blocks. Replayed to their end, 15% of those that it finds in other episodes miss the goal, and 36% under the strict
  test. But each of the 600 tasks on CLEAR-LeWM's lists has some that reach it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks import clear_lewm
from wmaudit.benchmarks.lewm import draw

SIZE = 224  # Width and height of the image. Positions are (x, y) in its pixels.
PATCH = 14  # The patch size of LeWM's encoder.
RADIUS = 7.0  # Of the agent.
SPEED = 5.0  # Pixels per step along each axis.
RED = 85.0  # Brightness of the agent: the mean of (255, 0, 0).

# CLEAR-LeWM's wall has two parts, given by their top left and bottom right corners. The door between them has four.
WALL = ((107, 0), (117, 35)), ((107, 63), (117, 224))
DOOR = (107, 35), (117, 35), (107, 63), (117, 63)
CONTACTS = 4  # How often the agent may touch the wall in one step.
GAP = 1e-4  # Pixels that it keeps away from it then.
EPS = 1e-7  # Slack for rounding, in pixels and in shares of a step.


@dataclass(frozen=True)
class Test:
    """What success takes: the agent within `tolerance` pixels of the goal, and with `same_room`, in the goal's room.

    `contrast` is how much the thumbnails of two agents that far apart differ on open floor.
    """

    tolerance: float = 16.0
    contrast: float = 145.0
    same_room: bool = False


LEWM = Test()  # Also that of CLEAR-LeWM's moderate protocol.
STRICT = Test(8.0, 85.0, same_room=True)  # CLEAR-LeWM's strict protocol.


class TwoRoom(Benchmark):
    """Two-Room with tasks drawn the way LeWM draws them. `TwoRoom(42)` has the 50 tasks of its `eval.py`, and
    `TwoRoom(42, protocol="strict")` the 100 of CLEAR-LeWM's strict protocol with seed 42.

    Views:
        state: The agent's position. Under the strict test, the goal also has the room that it is in.
        pixels: The image, as the mean brightness of each patch of 14x14 pixels.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks: 50, or 100 under CLEAR-LeWM's protocols, as in their evaluations.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        protocol: Draw the tasks, build the wall and test success like CLEAR-LeWM's "moderate" or "strict" protocol.
    """

    start_counts = False

    def __init__(
        self, seed: int = 0, tasks: int | None = None, offset: int = 25, budget: int = 50, protocol: str | None = None
    ):
        clear_lewm.check(protocol, clear_lewm.CURRENT)
        self.name = "tworoom" if (offset, budget) == (25, 50) else f"tworoom-{offset}-{budget}"
        self.protocol = protocol
        self.test = STRICT if protocol == "strict" else LEWM
        self.budget, self.recording = budget, training_data(self.test)
        positions, _, lengths = episodes()
        if protocol is None:
            self.source, self.frame = draw(lengths, seed, tasks or 50, offset)
        else:
            self.name += f"-{protocol}"
            self.source, self.frame, _ = clear_lewm.sample(clear_starts(self.test, offset), protocol, seed, tasks)
        self.start, self.target = positions[self.source, self.frame], positions[self.source, self.frame + offset]

    def reset(self) -> None:
        self.position = self.start.copy()

    def state(self, view: str) -> np.ndarray:
        return features(self.position, view, self.test)

    def goal(self, view: str) -> np.ndarray:
        return goal_features(self.target, view, self.test)

    def success(self) -> np.ndarray:
        """CLEAR-LeWM's strict protocol also wants a legal way through the door. Its wall leaves no other way into the
        goal's room."""
        near = np.linalg.norm(self.position - self.target, axis=1) < self.test.tolerance
        return near & (room(self.position) == room(self.target)) if self.test.same_room else near

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        after = move(self.position, actions) if self.protocol is None else slide(self.position, actions)
        self.position = np.where(active[:, None], after, self.position)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, self.start.shape).astype(np.float32)

    def rest_actions(self) -> np.ndarray:
        return np.zeros_like(self.start)

    def straight_actions(self) -> np.ndarray:
        """Full speed along the line to the goal, as if there were no wall. The agent slides along either wall."""
        way = (self.target - self.position) / SPEED
        return way / np.maximum(np.abs(way).max(1, keepdims=True), 1)

    def best_actions(self, steps_left: int) -> np.ndarray:
        """The recorded actions of the episode that a task was cut from. They end exactly at its goal, or with
        CLEAR-LeWM's wall within 2 pixels of it."""
        frame = self.frame + self.budget - steps_left
        return self.recording.actions[self.source, np.minimum(frame, self.recording.actions.shape[1] - 1)]


def move(positions: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """(N, 2) positions after one step, in float32 like the original.

    Only the new position decides whether the wall is in the way: an agent that would touch it, and is not level with
    the door, ends up next to it, on the side that it came from.
    """
    step = np.clip(np.asarray(actions, np.float32), -1, 1) * np.float32(SPEED)
    new = np.clip(positions + step, np.float32(21), np.float32(203))
    x, y, from_left = new[:, 0], new[:, 1], positions[:, 0] < 112
    blocked = (y < 33.25) | (y > 64.75)
    x[blocked & from_left & (x > 100)] = 99.5
    x[blocked & ~from_left & (x < 124)] = 124.5
    return new


def slide(positions: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """(N, 2) positions after one step with CLEAR-LeWM's wall, like its `resolve_motion`.

    The agent stops where its edge touches the wall, and spends the rest of the step sliding along it. In float64 like
    the original, between positions in float32.
    """
    step = np.clip(np.asarray(actions, np.float32), -1, 1) * np.float32(SPEED)
    here, target = (np.clip(x.astype(np.float64), 21, 203) for x in (positions, positions + step))
    way = target - here
    for _ in range(CONTACTS):
        time, push = first_contact(here, way)
        hit, length = np.isfinite(time), np.linalg.norm(way, axis=1, keepdims=True)
        here += np.where(hit, np.maximum(time - GAP / np.maximum(length, EPS), 0), 1) * way + GAP * push
        way = np.where(hit, 1 - time, 0) * way
        way -= np.minimum((way * push).sum(1, keepdims=True), 0) * push
    return np.clip(here, 21, 203).astype(np.float32)


def first_contact(here: np.ndarray, way: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """When the edge of the agent first touches CLEAR-LeWM's wall on a straight way, like its `first_wall_hit`.

    That is when the agent's centre enters the wall grown by the agent's radius. Each part of it grows into a wider box,
    a taller box and a disk around each corner.

    Args:
        here: (N, 2) where the centre is.
        way: (N, 2) how far it goes.

    Returns:
        (N, 1) the share of the way until then, or infinity, and (N, 2) the direction that the wall pushes the agent in,
        or zeros.
    """
    boxes = [(low - grow, high + grow) for low, high in np.array(WALL, float) for grow in RADIUS * np.eye(2)]
    contacts = [enter_box(here, way, *box) for box in boxes] + [enter_disk(here, way, corner) for corner in DOOR]
    time, push = np.full((len(here), 1), np.inf), np.zeros_like(here)
    for when, out in contacts:
        time, push = np.where(when < time, when, time), np.where(when < time, out, push)
    return time, push


def enter_box(here: np.ndarray, way: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """When a point enters a box, and the direction out of the side where it does. Shapes as in `first_contact`."""
    still, inside = np.abs(way) <= EPS, (low <= here) & (here <= high)
    a, b = (low - here) / np.where(still, 1, way), (high - here) / np.where(still, 1, way)
    enter = np.where(still, np.where(inside, -np.inf, np.inf), np.minimum(a, b))
    leave = np.where(still, np.inf, np.maximum(a, b)).min(1, keepdims=True)
    time = enter.max(1, keepdims=True)
    hit = (time > -np.inf) & (time <= leave) & (leave >= -EPS) & (time <= 1 + EPS)
    side = enter.argmax(1)[:, None] == np.arange(2)
    return np.where(hit, np.maximum(time, 0), np.inf), np.where(side, -np.sign(way), 0)


def enter_disk(here: np.ndarray, way: np.ndarray, centre: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """When a point enters a disk with the agent's radius, and the direction out of it there."""
    offset = here - centre
    a, b, c = ((x * y).sum(1, keepdims=True) for x, y in ((way, way), (offset, way), (offset, offset)))
    square = b * b - a * (c - RADIUS**2)
    time = (-b - np.sqrt(np.maximum(square, 0))) / np.maximum(a, EPS)
    hit = (square >= 0) & (a > EPS) & (b < 0) & (time >= -EPS) & (time <= 1 + EPS)
    time = np.where(hit, np.maximum(time, 0), 0)
    return np.where(hit, time, np.inf), (offset + time * way) / RADIUS


def legal(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """(N, 2), (N, 2) -> (N,) bool, whether CLEAR-LeWM's wall lets an agent go straight from one position to another,
    like its `check_route_segment`: the agent is clear of the wall at both, and does not touch it between them."""
    time, _ = first_contact(before.astype(np.float64), after.astype(np.float64) - before)
    return clear(before) & clear(after) & (time[:, 0] >= 1 - 1e-6)


def clear(positions: np.ndarray) -> np.ndarray:
    """(N, 2) -> (N,) bool, whether the whole agent is inside the border, where some recorded episodes do not start, and
    outside CLEAR-LeWM's wall."""
    centres = positions.astype(np.float64)
    inside = ((centres >= 21 - EPS) & (centres <= 203 + EPS)).all(1)
    gaps = [np.linalg.norm(centres - np.clip(centres, *corners), axis=1) for corners in WALL]
    return inside & (np.min(gaps, 0) >= RADIUS - 1e-6)


def room(positions: np.ndarray) -> np.ndarray:
    """(..., 2) -> (...) -1 for the left room, 1 for the right one, and 0 for the line between them."""
    return np.sign(positions[..., 0] - 112)


def clear_starts(test: Test, offset: int) -> np.ndarray:
    """(E, T - offset) bool, the frames that CLEAR-LeWM lets a task start at: those with a goal `offset` steps later in
    the same episode, in the other room, that do not start solved, and from which every recorded step up to the goal is
    legal with its wall."""
    positions, _, lengths = episodes()
    frames = positions.shape[1]
    if not 0 < offset < frames:
        raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {frames} frames")
    starts, goals, illegal = positions[:, :-offset], positions[:, offset:], illegal_steps()
    allowed = np.arange(frames - offset) < lengths[:, None] - offset
    allowed &= (room(starts) * room(goals) < 0) & (np.linalg.norm(goals - starts, axis=-1) >= test.tolerance)
    return allowed & (illegal[:, offset:] == illegal[:, :-offset])


@cache
def illegal_steps() -> np.ndarray:
    """(E, T) how many recorded steps before each frame of an episode are not legal with CLEAR-LeWM's wall."""
    positions, _, _ = episodes()
    steps = legal(positions[:, :-1].reshape(-1, 2), positions[:, 1:].reshape(-1, 2)).reshape(len(positions), -1)
    return np.cumsum(np.pad(~steps, ((0, 0), (1, 0))), 1)


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training episodes: (E, T, 2) positions, (E, T, 2) actions and (E,) lengths."""
    with np.load(Path(__file__).parent / "lewm_tworoom" / "recording.npz") as data:
        starts, recorded, lengths = data["starts"], data["actions"], data["lengths"].astype(int)
    frames = lengths.max()
    actions = np.zeros((len(lengths), frames, 2), np.float32)
    actions[np.arange(frames) < lengths[:, None] - 1] = recorded  # No action follows the last frame of an episode.
    positions = np.empty_like(actions)
    positions[:, 0] = starts
    for t in range(1, frames):
        positions[:, t] = move(positions[:, t - 1], actions[:, t - 1])
    return positions, actions, lengths


@cache
def training_data(test: Test = LEWM) -> Recording:
    """The training data, with views for a test of success."""
    positions, actions, lengths = episodes()
    states, goals = features(positions, "state", test), goal_features(positions, "state", test)
    pixels = np.empty((*actions.shape[:2], (SIZE // PATCH) ** 2), np.float32)
    for t in range(actions.shape[1]):
        pixels[:, t] = features(positions[:, t], "pixels", test)
    return Recording(actions, lengths, {"state": View(states, goals), "pixels": View(pixels, pixels)})


def features(positions: np.ndarray, view: str, test: Test = LEWM) -> np.ndarray:
    """Positions as a view describes them, in tolerances of a test. On open floor, images of agents one tolerance apart
    are about 1 apart, like the agents themselves. Images of agents more than 30 pixels apart are all equally different.
    """
    if view == "pixels":
        return thumbnails(positions) / test.contrast
    return positions.astype(np.float64) / test.tolerance


def goal_features(positions: np.ndarray, view: str, test: Test = LEWM) -> np.ndarray:
    """The same for goals. If the goal's room counts, the state view has it too, so that positions in the other room or
    between the two are never less than 1 from a goal."""
    described = features(positions, view, test)
    if view == "state" and test.same_room:
        return np.concatenate([described, room(positions)[..., None]], -1)
    return described


def thumbnails(positions: np.ndarray) -> np.ndarray:
    """(N, 2) positions -> (N, 256) mean brightness of each patch of the image, without the rounding to whole numbers.

    There are too many training images to render them all. But the agent's opacity is a product of a row and a column
    factor, and the empty rooms have only three kinds of rows: border, wall and door. So the mean of a patch is a sum
    of three products of means.
    """
    rooms, (down, across) = empty_rooms(), opacity(positions)
    mean = patches(patches(rooms).T).T[None]
    for row in np.unique(rooms, axis=0):
        same = (rooms == row).all(1)
        mean = mean + patches(down * same)[:, :, None] * patches(across * (RED - row))[:, None]
    return mean.reshape(len(positions), -1)


def patches(x: np.ndarray) -> np.ndarray:
    """(N, 224) -> (N, 16) means over each run of 14."""
    return x.reshape(len(x), -1, PATCH).mean(-1)


def render(positions: np.ndarray) -> np.ndarray:
    """(N, 2) positions -> (N, 224, 224, 3) uint8 images, as a world model gets them."""
    down, across = opacity(positions)
    agent = down[:, :, None] * across[:, None]
    rooms = empty_rooms() * (1 - agent)
    return np.stack([rooms + 255 * agent, rooms, rooms], -1).astype(np.uint8)


def opacity(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The agent is a red blob. Its opacity at row y and column x of the image is `down[:, y] * across[:, x]`."""
    offset = np.arange(SIZE, dtype=np.float32) - positions[..., None].astype(np.float32)
    factor = np.exp(-(offset**2) / (2 * RADIUS**2))
    factor /= factor.max(-1, keepdims=True)
    return factor[:, 1], factor[:, 0]


@cache
def empty_rooms() -> np.ndarray:
    """(224, 224) the image without the agent: white floor (255), black border and wall (0)."""
    y, x = np.indices((SIZE, SIZE))
    wall = (abs(x - 112) <= 5) & (abs(y - 49) > 14)
    border = np.isin(x, [*range(10, 14), *range(210, 214)]) | np.isin(y, [*range(10, 14), *range(210, 214)])
    return np.where(wall | border, 0, 255).astype(np.float32)
