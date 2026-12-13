"""Adapter for Reacher as LeWM evaluates it (https://github.com/lucas-maes/le-wm), and as the strict protocol of
CLEAR-LeWM does (https://github.com/DavidSunok/CLEAR-LeWM).

A two-joint arm turns in a plane. A task is a piece of a random training episode: start at one of its frames, and bring
both joints within 0.05 radians of the angles they had 25 steps later. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world stable-worldmodel's `ReacherDMControl` with its `qpos_match` task: the arm
of the DeepMind Control Suite's Reacher, two physics steps of 20 ms per action, and success after either of them. The
target that the original Reacher is about plays no part. Played from the start of an episode, the recorded actions give
back the recorded states to within the rounding of the copy that this reads.

CLEAR-LeWM's strict protocol cuts each task from another episode, and leaves out those whose fingertip starts within
1 cm of where the goal angles put it. Its test of success looks only at the ends of actions: two in a row have to end
with the fingertip within 1 cm of there.
"""

from __future__ import annotations

import os
import sys
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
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
# Under the strict test, the arm has to stop at the goal. So the policy that heads for it uses full torque only while
# the goal angles are more than 0.1 radians away, and brakes in proportion to the speed.
GAIN, DAMPING = 10, 0.1


class Reacher(Benchmark):
    """Reacher with tasks drawn the way LeWM draws them. `Reacher(42)` has the 50 tasks of its `eval.py`, and
    `Reacher(42, tasks=100, strict=True)` the 100 of CLEAR-LeWM's strict protocol with seed 42.

    Views:
        state: The joint angles, and how far each joint turns in 0.1 s at its current speed. The goal is the joint
            angles, or under the strict test where the fingertip is in two frames in a row.
        pose: The joint angles alone, without the speeds, which a frame does not show. The goal is the same.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks: 50, or 100 with `strict`, as in LeWM's and CLEAR-LeWM's evaluations.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        strict: Draw the tasks and test their success like CLEAR-LeWM's strict protocol.
    """

    start_counts = False

    def __init__(
        self, seed: int = 0, tasks: int | None = None, offset: int = 25, budget: int = 50, strict: bool = False
    ):
        self.name = "reacher" if (offset, budget) == (25, 50) else f"reacher-{offset}-{budget}"
        self.name += "-strict" if strict else ""
        self.budget, self.strict, self.recording = budget, strict, training_data(strict)
        tasks = tasks or (100 if strict else 50)
        _, angles, speeds = episodes()
        if strict:
            self.source, self.frame = strict_draw(angles, seed, tasks, offset)
        else:
            self.source, self.frame = draw(self.recording.lengths, seed, tasks, offset)
        self.start = angles[self.source, self.frame].astype(np.float64)
        self.start_speed = speeds[self.source, self.frame].astype(np.float64)
        self.target = angles[self.source, self.frame + offset].astype(np.float64)
        self.worlds = [mujoco.MjData(model()) for _ in range(tasks)]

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
        return self.angles / TOLERANCE if view == "pose" else features(self.angles, self.speeds)

    def goal(self, view: str) -> np.ndarray:
        if self.strict:
            return np.tile(fingertips(self.target), 2) / STRICT_TOLERANCE
        return self.target / TOLERANCE

    def success(self) -> np.ndarray:
        return self.held >= STRICT_HOLD if self.strict else reached(self.angles, self.target)

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        """Like stable-worldmodel: the action holds for two physics steps, and the task ends as soon as one reaches the
        goal. The strict test runs both, then counts the actions in a row that ended at the goal. MuJoCo clips actions
        to [-1, 1]."""
        for task in np.flatnonzero(active):
            world = self.worlds[task]
            world.ctrl = actions[task]
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model(), world)
                if not self.strict and reached(world.qpos, self.target[task]):
                    break
        if self.strict:
            near = np.linalg.norm(fingertips(self.angles) - fingertips(self.target), axis=-1) <= STRICT_TOLERANCE
            self.held = np.where(active, np.where(near, self.held + 1, 0), self.held)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 2))

    def rest_actions(self) -> np.ndarray:
        """No torque: the arm coasts, and slows down a little."""
        return np.zeros((len(self.source), 2))

    def straight_actions(self) -> np.ndarray:
        """Full torque that turns each joint toward its goal angle, as if the arm could stop at once. It overshoots, but
        the goal only has to be passed through. Under the strict test, the arm has to stop there, so it brakes."""
        if self.strict:
            return np.clip(GAIN * (self.target - self.angles) - DAMPING * self.speeds, -1, 1)
        return np.sign(self.target - self.angles)

    def best_actions(self, steps_left: int) -> np.ndarray | None:
        """The recorded actions of the episode that a task was cut from. They lead to its goal, but need not stop there,
        so under the strict test there is no best policy."""
        if self.strict:
            return None
        return self.recording.actions[self.source, np.minimum(self.frame + self.budget - steps_left, FRAMES - 1)]


@cache
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "dmcontrol_reacher" / "reacher.xml"))


def reached(angles: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(..., 2) angles, (..., 2) goals -> (...) bool, like stable-worldmodel's `ReacherQPosMatchTask`: both joints
    within the tolerance. Angles a full turn apart do not match."""
    return (np.abs(angles - goals) < TOLERANCE).all(-1)


def fingertips(angles: np.ndarray) -> np.ndarray:
    """(..., 2) joint angles -> (..., 2) where the fingertip is in the plane, in metres: MuJoCo's position of the geom
    `finger`, which CLEAR-LeWM's strict test measures."""
    shoulder = angles[..., 0].astype(np.float64)
    wrist = shoulder + angles[..., 1]
    return LINK * np.stack([np.cos(shoulder) + np.cos(wrist), np.sin(shoulder) + np.sin(wrist)], -1)


def strict_draw(angles: np.ndarray, seed: int, tasks: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
    """The episode that each task is cut from and the frame that it starts at, like CLEAR-LeWM's `sample_rows` for its
    strict protocol: each from another episode, and none whose fingertip starts within 1 cm of where it is `offset`
    steps later.

    Args:
        angles: (E, T, 2) the recorded joint angles.
        seed: Draws the tasks. Seeds 0, 1 and 42 give CLEAR-LeWM's three lists of 100 tasks.
        tasks: Number of tasks, at most one per episode.
        offset: Steps from the start of a task to its goal, in the same episode.
    """
    if not 0 < offset < angles.shape[1]:
        raise ValueError(f"no goal is {offset} steps ahead: the longest episode has {angles.shape[1]} frames")
    tips = fingertips(angles)
    allowed = np.linalg.norm(tips[:, offset:] - tips[:, :-offset], axis=-1) > STRICT_TOLERANCE  # (E, T - offset)
    episodes = np.flatnonzero(allowed.any(1))
    if tasks > len(episodes):
        raise ValueError(f"{tasks} tasks from different episodes, but only {len(episodes)} episodes have any")
    rng = np.random.default_rng(seed)
    source = episodes[rng.choice(len(episodes), tasks, replace=False)]
    frame = np.array([rng.choice(np.flatnonzero(allowed[episode])) for episode in source])
    order = np.argsort(source)  # CLEAR-LeWM lists the tasks in the order of the data.
    return source[order], frame[order]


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
def training_data(strict: bool = False) -> Recording:
    actions, angles, speeds = episodes()
    pose = angles.astype(np.float64) / TOLERANCE
    goals = strict_goals(angles) if strict else pose
    views = {"state": View(features(angles, speeds), goals), "pose": View(pose, goals)}
    return Recording(actions, np.full(len(actions), FRAMES), views)


def features(angles: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    """(..., 2) angles and (..., 2) speeds -> (..., 4) the angles, and how far each joint turns in `COAST` seconds at
    its current speed, all in tolerances."""
    return np.concatenate([angles, speeds * COAST], -1).astype(np.float64) / TOLERANCE


def strict_goals(angles: np.ndarray) -> np.ndarray:
    """(E, T, 2) recorded angles -> (E, T, 4) where the fingertip was in the frame before and in the frame, in
    tolerances of the strict test. A frame less than 1 from a goal ends two steps in a row at it. The first frame
    stands in for the one before it."""
    tips = fingertips(angles) / STRICT_TOLERANCE
    return np.concatenate([np.concatenate([tips[:, :1], tips[:, :-1]], 1), tips], -1)
