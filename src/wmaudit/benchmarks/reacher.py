"""Adapter for Reacher as LeWM evaluates it (https://github.com/lucas-maes/le-wm).

A two-joint arm turns in a plane. A task is a piece of a random training episode: start at one of its frames, and bring
both joints within 0.05 radians of the angles they had 25 steps later. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world stable-worldmodel's `ReacherDMControl` with its `qpos_match` task: the arm
of the DeepMind Control Suite's Reacher, two physics steps of 20 ms per action, and success after either of them. The
target that the original Reacher is about plays no part. Played from the start of an episode, the recorded actions give
back the recorded states to within the rounding of the copy that this reads.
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


class Reacher(Benchmark):
    """Reacher with tasks drawn the way LeWM draws them. `Reacher(42)` has the 50 tasks of its `eval.py`.

    Views:
        state: The joint angles, and how far each joint turns in 0.1 s at its current speed. The goal is the joint
            angles.
        pose: The joint angles alone, without the speeds, which a frame does not show.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
    """

    start_counts = False

    def __init__(self, seed: int = 0, tasks: int = 50, offset: int = 25, budget: int = 50):
        self.name = "reacher" if (offset, budget) == (25, 50) else f"reacher-{offset}-{budget}"
        self.budget, self.recording = budget, training_data()
        _, angles, speeds = episodes()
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
        return self.target / TOLERANCE

    def success(self) -> np.ndarray:
        return reached(self.angles, self.target)

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        """Like stable-worldmodel: the action holds for two physics steps, and the task ends as soon as one reaches the
        goal. MuJoCo clips actions to [-1, 1]."""
        for task in np.flatnonzero(active):
            world = self.worlds[task]
            world.ctrl = actions[task]
            for _ in range(SUBSTEPS):
                mujoco.mj_step(model(), world)
                if reached(world.qpos, self.target[task]):
                    break

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 2))

    def rest_actions(self) -> np.ndarray:
        """No torque: the arm coasts, and slows down a little."""
        return np.zeros((len(self.source), 2))

    def straight_actions(self) -> np.ndarray:
        """Full torque that turns each joint toward its goal angle, as if the arm could stop at once. It overshoots, but
        the goal only has to be passed through."""
        return np.sign(self.target - self.angles)

    def best_actions(self, steps_left: int) -> np.ndarray:
        """The recorded actions of the episode that a task was cut from. They lead to its goal."""
        return self.recording.actions[self.source, np.minimum(self.frame + self.budget - steps_left, FRAMES - 1)]


@cache
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "dmcontrol_reacher" / "reacher.xml"))


def reached(angles: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(..., 2) angles, (..., 2) goals -> (...) bool, like stable-worldmodel's `ReacherQPosMatchTask`: both joints
    within the tolerance. Angles a full turn apart do not match."""
    return (np.abs(angles - goals) < TOLERANCE).all(-1)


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
def training_data() -> Recording:
    actions, angles, speeds = episodes()
    pose = angles.astype(np.float64) / TOLERANCE
    views = {"state": View(features(angles, speeds), pose), "pose": View(pose, pose)}
    return Recording(actions, np.full(len(actions), FRAMES), views)


def features(angles: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    """(..., 2) angles and (..., 2) speeds -> (..., 4) the angles, and how far each joint turns in `COAST` seconds at
    its current speed, all in tolerances."""
    return np.concatenate([angles, speeds * COAST], -1).astype(np.float64) / TOLERANCE
