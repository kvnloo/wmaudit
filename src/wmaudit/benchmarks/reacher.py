"""Adapter for Reacher as LeWM evaluates it (https://github.com/lucas-maes/le-wm), and as the protocols of CLEAR-LeWM
do (https://github.com/DavidSunok/CLEAR-LeWM).

A two-joint arm turns in a plane. A task is a piece of a random training episode: start at one of its frames, and bring
both joints within 0.05 radians of the angles they had 25 steps later. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world stable-worldmodel's `ReacherDMControl` with its `qpos_match` task: the arm
of the DeepMind Control Suite's Reacher, two physics steps of 20 ms per action, and success after either of them. The
target that the original Reacher is about plays no part. Played from the start of an episode, the recorded actions give
back the recorded states to within the rounding of the copy that this reads.

CLEAR-LeWM's protocols cut each task from another episode, and leave out those that start solved. Its moderate and
strict protocols test success only at the ends of actions. The moderate test measures the shoulder's angle the short way
round, because a full turn of the shoulder brings the arm back. The strict test looks at the fingertip instead: two
actions in a row have to end with it within 1 cm of where the goal angles put it.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks import clear_lewm
from wmaudit.benchmarks.lewm import draw

# A copy of LeWM's file (https://huggingface.co/datasets/quentinll/lewm-reacher, 24 GB) whose columns can be read alone.
SOURCE = "hf://datasets/fracapuano/lewm-reacher/train.lance"
DATA = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wmaudit" / "reacher.npz"
FRAMES = 201  # In every episode.

TOLERANCE = 0.05  # Radians, for each joint.
SUBSTEPS = 2  # Physics steps of 20 ms per action.
# How much the speed of a joint counts in the state view: as the angle it turns through in this many seconds. Recorded
# segments that start close to a task and end close to its goal then reach the goal when they are played from the task's
# start. Counted over one step (0.04 s), a fifth of them miss it, because the arm keeps the difference in speed.
COAST = 0.1

LINK = 0.12  # Metres from the shoulder to the wrist, and from the wrist to the fingertip.
STRICT_TOLERANCE = 0.01  # Metres between the fingertip and where the goal angles put it, under the strict test.
STRICT_HOLD = 2  # Actions in a row that have to end there.
# Under CLEAR-LeWM's tests, the arm has to be at the goal when an action ends. So the policy that heads for it uses full
# torque only while the goal angles are more than 0.1 radians away, and brakes in proportion to the speed.
GAIN, DAMPING = 10, 0.1


class Reacher(Benchmark):
    """Reacher with tasks drawn the way LeWM draws them. `Reacher(42)` has the 50 tasks of its `eval.py`, and
    `Reacher(42, protocol="strict")` the 100 of CLEAR-LeWM's strict protocol with seed 42.

    Views:
        state: The joint angles, and how far each joint turns in 0.1 s at its current speed. The goal is the joint
            angles, or under the strict test where the fingertip is in two frames in a row. Under the moderate test,
            the shoulder's angle is a point on a circle.
        pose: The joint angles alone, without the speeds, which a frame does not show. The goal is the same.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks: 50, or 100 under CLEAR-LeWM's protocols, as in their evaluations.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        protocol: Draw the tasks and test their success like one of CLEAR-LeWM's protocols: "moderate", "strict",
            "clear-id", "clear-standard" or "clear-hard". The last three keep LeWM's test.
        strict: The same as `protocol="strict"`.
    """

    start_counts = False

    def __init__(
        self,
        seed: int = 0,
        tasks: int | None = None,
        offset: int = 25,
        budget: int = 50,
        strict: bool = False,
        protocol: str | None = None,
    ):
        protocol = "strict" if strict else protocol
        clear_lewm.check(protocol)
        self.name = "reacher" if (offset, budget) == (25, 50) else f"reacher-{offset}-{budget}"
        self.test = protocol if protocol in ("moderate", "strict") else "lewm"
        self.budget, self.recording = budget, training_data(self.test)
        _, angles, speeds = episodes()
        if protocol is None:
            self.source, self.frame = draw(self.recording.lengths, seed, tasks or 50, offset)
        else:
            self.name += f"-{protocol}"
            allowed = clear_starts(angles, protocol, offset)
            self.source, self.frame, heldout = clear_lewm.sample(allowed, protocol, seed, tasks)
            if heldout is not None:
                self.recording = replace(self.recording, heldout=heldout)
        self.start = angles[self.source, self.frame].astype(np.float64)
        self.start_speed = speeds[self.source, self.frame].astype(np.float64)
        self.target = angles[self.source, self.frame + offset].astype(np.float64)
        self.worlds = [mujoco.MjData(model()) for _ in self.source]

    def reset(self) -> None:
        for world, angles, speeds in zip(self.worlds, self.start, self.start_speed):
            mujoco.mj_resetData(model(), world)
            world.qpos, world.qvel = angles, speeds
            mujoco.mj_forward(model(), world)
        self.held = np.zeros(len(self.source), int)  # Actions in a row that ended at the goal, under the strict test.

    @property
    def angles(self) -> np.ndarray:
        """(B, 2) the angles of the shoulder and the wrist now, in radians. The shoulder's are not wrapped."""
        return np.stack([world.qpos for world in self.worlds])

    @property
    def speeds(self) -> np.ndarray:
        """(B, 2) how fast the two joints turn now, in radians per second."""
        return np.stack([world.qvel for world in self.worlds])

    def state(self, view: str) -> np.ndarray:
        periodic = self.test == "moderate"
        return pose(self.angles, periodic) if view == "pose" else features(self.angles, self.speeds, periodic)

    def goal(self, view: str) -> np.ndarray:
        if self.test == "strict":
            return np.tile(fingertips(self.target), 2) / STRICT_TOLERANCE
        return pose(self.target, self.test == "moderate")

    def success(self) -> np.ndarray:
        if self.test == "strict":
            return self.held >= STRICT_HOLD
        return reached(self.angles, self.target, self.test == "moderate")

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        """Like stable-worldmodel: the action holds for two physics steps, and the task ends as soon as one reaches the
        goal. CLEAR-LeWM's tests run both. The strict test then counts the actions in a row that ended at the goal.
        MuJoCo clips actions to [-1, 1]."""
        for task in np.flatnonzero(active):
            world = self.worlds[task]
            world.ctrl = actions[task]
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model(), world)
                if self.test == "lewm" and reached(world.qpos, self.target[task]):
                    break
        if self.test == "strict":
            near = np.linalg.norm(fingertips(self.angles) - fingertips(self.target), axis=-1) <= STRICT_TOLERANCE
            self.held = np.where(active, np.where(near, self.held + 1, 0), self.held)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 2))

    def rest_actions(self) -> np.ndarray:
        """No torque: the arm coasts, and slows down a little."""
        return np.zeros((len(self.source), 2))

    def straight_actions(self) -> np.ndarray:
        """Full torque that turns each joint toward its goal angle, as if the arm could stop at once. It overshoots, but
        the goal only has to be passed through. Under CLEAR-LeWM's tests, an action has to end there, so it brakes. The
        moderate test lets the shoulder take the short way round."""
        if self.test == "lewm":
            return np.sign(self.target - self.angles)
        error = self.target - self.angles
        if self.test == "moderate":
            error[:, 0] = np.arctan2(np.sin(error[:, 0]), np.cos(error[:, 0]))
        return np.clip(GAIN * error - DAMPING * self.speeds, -1, 1)

    def best_actions(self, steps_left: int) -> np.ndarray | None:
        """The recorded actions of the episode that a task was cut from. They lead to its goal, but need not stop there,
        so under the strict test there is no best policy."""
        if self.test == "strict":
            return None
        return self.recording.actions[self.source, np.minimum(self.frame + self.budget - steps_left, FRAMES - 1)]


@cache
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "dmcontrol_reacher" / "reacher.xml"))


def reached(angles: np.ndarray, goals: np.ndarray, periodic: bool = False) -> np.ndarray:
    """(..., 2) angles, (..., 2) goals -> (...) bool, like stable-worldmodel's `ReacherQPosMatchTask`: both joints
    within the tolerance. Angles a full turn apart do not match, unless `periodic` lets the shoulder's, as CLEAR-LeWM's
    moderate test does."""
    if periodic:
        return (errors(angles, goals) < TOLERANCE).all(-1)
    return (np.abs(angles - goals) < TOLERANCE).all(-1)


def errors(angles: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(..., 2) how far each joint is from its goal angle, in float64, the shoulder's the short way round. Like
    CLEAR-LeWM's `reacher_joint_error` with `shoulder-periodic`, in the same order of operations."""
    turn = np.asarray(angles, np.float64) - np.asarray(goals, np.float64)
    error = np.abs(turn)
    error[..., 0] = np.abs(np.arctan2(np.sin(turn[..., 0]), np.cos(turn[..., 0])))
    return error


def fingertips(angles: np.ndarray) -> np.ndarray:
    """(..., 2) joint angles -> (..., 2) where the fingertip is in the plane, in metres: MuJoCo's position of the geom
    `finger`, which CLEAR-LeWM's strict test measures."""
    shoulder = angles[..., 0].astype(np.float64)
    wrist = shoulder + angles[..., 1]
    return LINK * np.stack([np.cos(shoulder) + np.cos(wrist), np.sin(shoulder) + np.sin(wrist)], -1)


def clear_starts(angles: np.ndarray, protocol: str, offset: int) -> np.ndarray:
    """(E, T - offset) bool, the frames that CLEAR-LeWM lets a task start at: those that do not start solved under the
    protocol's test, and under `clear-hard` start at least 0.25 radians from the goal at a joint. Under the strict test,
    those whose fingertip starts more than 1 cm from where it is `offset` steps later.

    Args:
        angles: (E, T, 2) the recorded joint angles.
        protocol: One of CLEAR-LeWM's protocols.
        offset: Steps from the start of a task to its goal, in the same episode.
    """
    if not 0 < offset < angles.shape[1]:
        raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {angles.shape[1]} frames")
    if protocol == "strict":
        tips = fingertips(angles)
        return np.linalg.norm(tips[:, offset:] - tips[:, :-offset], axis=-1) > STRICT_TOLERANCE
    if protocol == "moderate":
        return errors(angles[:, offset:], angles[:, :-offset]).max(-1) >= TOLERANCE
    distance = np.abs(angles[:, offset:] - angles[:, :-offset]).max(-1)  # LeWM's test, in the precision of the data.
    return (distance >= TOLERANCE) & (distance >= 0.25 if protocol == "clear-hard" else True)


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training data: (E, T, 2) actions, (E, T, 2) joint angles and (E, T, 2) joint speeds."""
    if not DATA.exists():
        download()
    with np.load(DATA) as data:
        return np.nan_to_num(data["action"]), data["qpos"], data["qvel"]  # No action follows an episode's last frame.


def download() -> None:
    """Read five columns of the training data from Hugging Face, and keep them in `DATA`."""
    import lance  # Only needed here.

    print(f"Reading the training data of Reacher from Hugging Face: 64 MB, kept in {DATA}", file=sys.stderr, flush=True)
    table = lance.dataset(SOURCE, version=42).to_table(columns=["episode_idx", "step_idx", "action", "qpos", "qvel"])
    episode, step = (table[name].to_numpy() for name in ("episode_idx", "step_idx"))
    expected = np.arange(len(episode))
    if (episode != expected // FRAMES).any() or (step != expected % FRAMES).any():
        raise ValueError(f"{SOURCE} does not list {FRAMES} frames of each episode, in order")
    columns = {name: table[name].combine_chunks() for name in ("action", "qpos", "qvel")}
    arrays = {name: np.asarray(x.flatten()).reshape(-1, FRAMES, x.type.list_size) for name, x in columns.items()}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    unfinished = DATA.with_name("unfinished-" + DATA.name)
    np.savez(unfinished, **arrays)
    unfinished.replace(DATA)


@cache
def training_data(test: str = "lewm") -> Recording:
    """The training data, with views for a test of success: "lewm", "moderate" or "strict"."""
    actions, angles, speeds = episodes()
    periodic = test == "moderate"
    angles_only = pose(angles, periodic)
    goals = strict_goals(angles) if test == "strict" else angles_only
    views = {"state": View(features(angles, speeds, periodic), goals), "pose": View(angles_only, goals)}
    return Recording(actions, np.full(len(actions), FRAMES), views)


def pose(angles: np.ndarray, periodic: bool = False) -> np.ndarray:
    """(..., 2) joint angles -> (..., 2) the angles in tolerances. With `periodic`, (..., 3): the shoulder's angle is a
    point on a circle, so that angles a full turn apart are the same. Angles within the tolerance are less than 1 apart
    either way."""
    angles = np.asarray(angles).astype(np.float64)
    if not periodic:
        return angles / TOLERANCE
    shoulder = np.stack([np.cos(angles[..., 0]), np.sin(angles[..., 0])], -1) / (2 * np.sin(TOLERANCE / 2))
    return np.concatenate([shoulder, angles[..., 1:] / TOLERANCE], -1)


def features(angles: np.ndarray, speeds: np.ndarray, periodic: bool = False) -> np.ndarray:
    """(..., 2) angles and (..., 2) speeds -> (..., 4) the angles, and how far each joint turns in `COAST` seconds at
    its current speed, all in tolerances. With `periodic`, (..., 5), the shoulder's angle as in `pose`."""
    if not periodic:
        return np.concatenate([angles, speeds * COAST], -1).astype(np.float64) / TOLERANCE
    return np.concatenate([pose(angles, periodic), (speeds * COAST).astype(np.float64) / TOLERANCE], -1)


def strict_goals(angles: np.ndarray) -> np.ndarray:
    """(E, T, 2) recorded angles -> (E, T, 4) where the fingertip was in the frame before and in the frame, in
    tolerances of the strict test. A frame less than 1 from a goal ends two steps in a row at it. The first frame
    stands in for the one before it."""
    tips = fingertips(angles) / STRICT_TOLERANCE
    return np.concatenate([np.concatenate([tips[:, :1], tips[:, :-1]], 1), tips], -1)
