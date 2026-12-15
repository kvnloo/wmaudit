"""Adapter for Cube as LeWM evaluates it (https://github.com/lucas-maes/le-wm).

A robot arm moves a cube around on a table. A task is a piece of a random training episode: start at one of its frames,
and get the cube within 4 cm of where it was 25 steps later. The arm may end up anywhere. The budget is 50 steps.

The tasks follow LeWM's `eval.py`, the world OGBench's `CubeEnv`, rewritten to need nothing but MuJoCo. With MuJoCo 3.5
or 3.6, which move like the published data, every run ends as in the original. Version 3.7 changed how the gripper
moves: from there on, about 1 run in 200 ends differently.

CLEAR-LeWM's protocols draw other tasks: none that start solved, and each from another episode. Its strict protocol
also scores the cube's orientation, up to the cube's symmetries: within 3 cm and 15 degrees for three steps in a row.
Its older protocols want 4 cm and 15 degrees from the goal's own orientation, for five steps in a row.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from functools import cache
from itertools import permutations, product
from math import factorial
from pathlib import Path

import mujoco
import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks import clear_lewm
from wmaudit.benchmarks.lewm import draw

SOURCE = "hf://datasets/galilai-group/ogb_cube_single/ogb_cube_single.lance"
DATA = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wmaudit" / "cube.npz"
FRAMES = 201  # In every episode.

# Lengths are in metres, angles in radians.
TOLERANCE = 0.04
UNITS = np.array([0.05, 0.05, 0.05, 0.3, 1])  # What an action of 1 does: move along x, y and z, turn, and close.
LOW, HIGH = (0.25, -0.35, 0.02), (0.6, 0.35, 0.35)  # The hand is never sent outside this box.
SUBSTEPS = 25  # Of 2 ms each, per action.
CLOSED = 0.8  # The angle of the fingers when there is nothing between them.
HAND, WRIST = "ur5e/robotiq/pinch", "ur5e/attachment_site"
ABOVE = 0.1558  # From the hand up to the wrist. The hand always points down.

ARM, GRIP, CUBE = slice(0, 6), slice(6, 7), slice(14, 17)  # Where to find these among MuJoCo's 21 positions.
TURN = slice(17, 21)  # The cube's orientation, a quaternion (w, x, y, z).


@dataclass(frozen=True)
class Test:
    """What success takes: the cube within `tolerance` metres of the goal, and if `angle` is set, turned less than that
    many degrees from the goal's orientation, up to the cube's 24 symmetries if `symmetric`. For `hold` steps in a row.
    """

    tolerance: float = TOLERANCE
    angle: float | None = None
    symmetric: bool = False
    hold: int = 1


LEWM = Test()  # Also that of CLEAR-LeWM's moderate protocol.
STRICT = Test(0.03, 15.0, symmetric=True, hold=3)  # CLEAR-LeWM's strict protocol.
POSE = Test(0.04, 15.0, hold=5)  # CLEAR-LeWM's older protocols.


class Cube(Benchmark):
    """Cube with tasks drawn the way LeWM draws them. `Cube(42)` has the 50 tasks of its `eval.py`, and
    `Cube(42, protocol="strict")` the 100 of CLEAR-LeWM's strict protocol with seed 42.

    Views:
        state: The positions of the cube and the hand, and how far the hand is closed. The goal is the cube's position.
            Where the test scores the cube's orientation, both have it too, and the goal is the cube in a frame and in
            those before it that the test holds for.

    Args:
        seed: Draws the tasks.
        tasks: Number of tasks: 50, or 100 under CLEAR-LeWM's protocols, as in their evaluations.
        offset: Steps from the start of a task to its goal, in the episode that it is cut from.
        budget: Steps allowed per task.
        frame: Start every task at this frame of its episode, not at a random one. At frame 10, the hand is still on its
            way to the cube, so the task is to grasp it (as in https://github.com/lucas-maes/le-wm/issues/23).
        protocol: Draw the tasks and test their success like one of CLEAR-LeWM's protocols: "moderate", "strict",
            "clear-id", "clear-standard" or "clear-hard".
    """

    start_counts = False

    def __init__(
        self,
        seed: int = 0,
        tasks: int | None = None,
        offset: int = 25,
        budget: int = 50,
        frame: int | None = None,
        protocol: str | None = None,
    ):
        clear_lewm.check(protocol)
        if protocol is not None and frame is not None:
            raise ValueError("CLEAR-LeWM's protocols draw the frames that tasks start at")
        self.name = "cube" if (offset, budget) == (25, 50) else f"cube-{offset}-{budget}"
        self.test = {"strict": STRICT, None: LEWM, "moderate": LEWM}.get(protocol, POSE)
        self.budget, self.recording = budget, training_data(self.test)
        _, positions, velocities = episodes()
        if protocol is None:
            self.source, self.frame = draw(self.recording.lengths, seed, tasks or 50, offset)
        else:
            self.name += f"-{protocol}"
            allowed = clear_starts(positions, protocol, offset)
            self.source, self.frame, heldout = clear_lewm.sample(allowed, protocol, seed, tasks)
            if heldout is not None:
                self.recording = replace(self.recording, heldout=heldout)
        if frame is not None:
            if not 0 <= frame < FRAMES - offset:
                raise ValueError(f"no goal is {offset} steps after frame {frame}: episodes have {FRAMES} frames")
            self.name += f"-from-{frame}"
            self.frame = np.full(len(self.source), frame)
        self.start = positions[self.source, self.frame].astype(np.float64)
        self.start_velocity = velocities[self.source, self.frame].astype(np.float64)
        self.target = positions[self.source, self.frame + offset, CUBE].astype(np.float64)
        self.target_turn = positions[self.source, self.frame + offset, TURN].astype(np.float64)
        self.worlds = [mujoco.MjData(model()) for _ in self.source]

    def reset(self) -> None:
        for world, position, velocity in zip(self.worlds, self.start, self.start_velocity):
            mujoco.mj_resetData(model(), world)
            world.qpos, world.qvel = position, velocity
            mujoco.mj_forward(model(), world)
        self.held = np.zeros(len(self.source), int)  # Steps in a row that ended at the goal.

    @property
    def positions(self) -> np.ndarray:
        """(B, 21) where all parts of the arm and the cube are now, in MuJoCo's order."""
        return np.stack([world.qpos for world in self.worlds])

    def state(self, view: str) -> np.ndarray:
        return features(self.positions, self.test)

    def goal(self, view: str) -> np.ndarray:
        if self.test == LEWM:
            return self.target / TOLERANCE
        goal = np.concatenate([self.target / self.test.tolerance, orientation(self.target_turn, self.test)], -1)
        return np.tile(goal, self.test.hold)

    def success(self) -> np.ndarray:
        if self.test.hold == 1:
            return self.reached()
        return self.held >= self.test.hold

    def reached(self) -> np.ndarray:
        """(B,) bool, tasks whose cube is at the goal now."""
        positions = self.positions
        near = np.linalg.norm(positions[:, CUBE] - self.target, axis=1) <= self.test.tolerance
        if self.test.angle is None:
            return near
        turn = symmetric_angle if self.test.symmetric else angle
        return near & (turn(positions[:, TURN], self.target_turn) <= self.test.angle)

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        for task in np.flatnonzero(active):
            command(self.worlds[task], actions[task])
            mujoco.mj_step(model(), self.worlds[task], nstep=SUBSTEPS)
        if self.test.hold > 1:
            self.held = np.where(active, np.where(self.reached(), self.held + 1, 0), self.held)

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1, 1, (len(self.source), 5))

    def rest_actions(self) -> np.ndarray:
        """Not quite rest: the motors yield to gravity, so the arm sinks by some centimetres."""
        return np.zeros((len(self.source), 5))

    def straight_actions(self) -> np.ndarray:
        """Close the hand, and move it the way that the cube has to go, as if it held the cube."""
        way = (self.target - self.positions[:, CUBE]) / UNITS[:3]
        way /= np.maximum(np.abs(way).max(1, keepdims=True), 1)
        return np.column_stack([way, np.zeros(len(way)), np.ones(len(way))])

    def best_actions(self, steps_left: int) -> np.ndarray | None:
        """The recorded actions of the episode that a task was cut from. They lead to its goal, but need not stay there,
        so where the test holds for several steps there is no best policy."""
        if self.test.hold > 1:
            return None
        return self.recording.actions[self.source, np.minimum(self.frame + self.budget - steps_left, FRAMES - 1)]


@cache
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(Path(__file__).parent / "ogbench_cube" / "world.xml"))


def command(world: mujoco.MjData, action: np.ndarray) -> None:
    """Turn an action into targets for the motors, like OGBench's `set_control`.

    It starts from the pose of the hand that MuJoCo reports. After a step, that is the pose of 2 ms ago.
    """
    move, hand = action * UNITS, world.site(HAND)
    target = np.clip(hand.xpos + move[:3], LOW, HIGH)
    yaw = np.arctan2(hand.xmat[3], hand.xmat[0]) + move[3]
    world.ctrl[:6] = reach(world.qpos[ARM], target, yaw)
    world.ctrl[6:] = 255 * np.clip(np.clip(world.qpos[GRIP] / CLOSED, 0, 1) + move[4], 0, 1)


def reach(joints: np.ndarray, target: np.ndarray, yaw: float) -> np.ndarray:
    """(6,) joint angles that bring the hand to a target, pointing down. Like OGBench's `DiffIKController`.

    Starts from the current angles and corrects them until the wrist is right to 0.1 mm and 0.0001 radians.
    """
    world, wrist = scratch(), model().site(WRIST).id
    world.qpos[ARM] = joints
    sin, cos = np.sin(yaw), np.cos(yaw)
    goal, turn, error, jacobian = np.empty(4), np.empty(4), np.empty(6), np.empty((6, model().nv))
    mujoco.mju_mat2Quat(goal, np.array([sin, -cos, 0, -cos, -sin, 0, 0, 0, -1]))
    for _ in range(20):
        mujoco.mj_kinematics(model(), world)
        mujoco.mj_comPos(model(), world)
        error[:3] = target + (0, 0, ABOVE) - world.site_xpos[wrist]
        mujoco.mju_mat2Quat(turn, world.site_xmat[wrist])
        mujoco.mju_negQuat(turn, turn)
        mujoco.mju_mulQuat(turn, goal, turn.copy())
        mujoco.mju_quat2Vel(error[3:], turn, 1)
        if np.linalg.norm(error[:3]) <= 1e-4 and np.linalg.norm(error[3:]) <= 1e-4:
            break
        mujoco.mj_jacSite(model(), world, jacobian[:3], jacobian[3:], wrist)
        arm = jacobian[:, ARM]
        change = arm.T @ np.linalg.solve(arm @ arm.T + 1e-12 * np.eye(6), error)
        world.qpos[ARM] += change * min(1, np.radians(45) / np.abs(change).max())
    return world.qpos[ARM].copy()


@cache
def scratch() -> mujoco.MjData:
    """A world to try out arm positions in. Making one takes as long as a quarter of a step."""
    return mujoco.MjData(model())


@cache
def episodes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The training data: (E, T, 5) actions, and MuJoCo's (E, T, 21) positions and (E, T, 20) velocities."""
    if not DATA.exists():
        download()
    with np.load(DATA) as data:
        return np.nan_to_num(data["action"]), data["qpos"], data["qvel"]  # No action follows an episode's last frame.


def download() -> None:
    """Read three columns of the training data from Hugging Face, and keep them in `DATA`."""
    import lance  # Only needed here.

    print(f"Reading the training data of Cube from Hugging Face: 370 MB, kept in {DATA}", file=sys.stderr, flush=True)
    table = lance.dataset(SOURCE, version=1).to_table(columns=["action", "qpos", "qvel"])
    columns = {name: table[name].combine_chunks() for name in table.column_names}
    arrays = {name: np.asarray(x.flatten()).reshape(-1, FRAMES, x.type.list_size) for name, x in columns.items()}
    DATA.parent.mkdir(parents=True, exist_ok=True)
    unfinished = DATA.with_name("unfinished-" + DATA.name)
    np.savez(unfinished, **arrays)
    unfinished.replace(DATA)


@cache
def training_data(test: Test = LEWM) -> Recording:
    actions, positions, _ = episodes()
    states = features(positions, test)
    goals = states[..., :3]
    if test != LEWM:  # In float32, to save memory: features span less than 100 tolerances.
        states = states.astype(np.float32)
        cube = np.concatenate([states[..., :3], states[..., 7:]], -1)  # The cube's position and orientation.
        goals = clear_lewm.last(cube, test.hold)
    return Recording(actions, np.full(len(actions), FRAMES), {"state": View(states, goals)})


def features(positions: np.ndarray, test: Test = LEWM) -> np.ndarray:
    """(..., 21) MuJoCo's positions -> (..., 7) the positions of the cube and the hand in tolerances, and the grip. If
    the test scores the cube's orientation, that comes last (see `orientation`).

    The grip goes from 0 to 2. That puts an open hand more than 1 away from one that holds the cube: they never match.
    """
    arm, grip, cube = (positions[..., part].astype(np.float64) for part in (ARM, GRIP, CUBE))
    hand = hands(arm.reshape(-1, 6)).reshape(cube.shape)
    parts = [cube / test.tolerance, hand / test.tolerance, 2 * grip / CLOSED]
    if test.angle is not None:
        parts.append(orientation(positions[..., TURN], test))
    return np.concatenate(parts, -1)


def matrices(quaternions: np.ndarray) -> np.ndarray:
    """(..., 4) quaternions (w, x, y, z) -> (..., 3, 3) rotation matrices, like CLEAR-LeWM's `_quaternion_matrix_wxyz`.
    The columns are the cube's axes."""
    q = np.asarray(quaternions, np.float64)
    w, x, y, z = np.moveaxis(q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None), -1, 0)
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return np.stack([np.stack(row, -1) for row in rows], -2)


def angle(quaternions: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(..., 4), (..., 4) -> (...) the angle between two orientations, in degrees, like CLEAR-LeWM's
    `quaternion_angle_deg`."""
    q0, q1 = (np.asarray(q, np.float64) for q in (quaternions, goals))
    q0, q1 = (q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None) for q in (q0, q1))
    return np.degrees(2 * np.arccos(np.clip(np.abs((q0 * q1).sum(-1)), 0, 1)))


def symmetries() -> np.ndarray:
    """(24, 3, 3) the turns that leave a cube looking the same, in CLEAR-LeWM's order."""
    signs = list(product((-1, 1), repeat=3))
    turns = [np.eye(3)[:, order] * np.array(sign) for order in permutations(range(3)) for sign in signs]
    return np.array([turn for turn in turns if np.linalg.det(turn) > 0.5])


def symmetric_angle(quaternions: np.ndarray, goals: np.ndarray) -> np.ndarray:
    """(..., 4), (..., 4) -> (...) the smallest angle between two orientations of the cube over its 24 symmetries, in
    degrees, like CLEAR-LeWM's `cube_symmetry_angle_deg`."""
    relative = np.swapaxes(matrices(quaternions), -1, -2) @ matrices(goals)
    traces = np.einsum("...ij,kji->...k", relative, symmetries(), optimize=True)
    return np.degrees(np.arccos(np.clip((traces - 1) / 2, -1, 1)).min(-1))


# The 15 distinct entries of a symmetric tensor of order 4 in 3D, as powers of x, y and z, and how often each occurs.
POWERS = [(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]
TIMES = np.array([factorial(4) / (factorial(i) * factorial(j) * factorial(k)) for i, j, k in POWERS])


def orientation(quaternions: np.ndarray, test: Test) -> np.ndarray:
    """(..., 4) quaternions -> features of the cube's orientation under a test, in tolerances.

    Without symmetries, (..., 9): the rotation matrix. Matrices of orientations `a` degrees apart are 2 sqrt(2)
    sin(a / 2) apart, so dividing by that at the test's angle puts orientations within it less than 1 apart.

    With symmetries, (..., 15): the sum over the cube's three axes of the fourth tensor power of each, which the 24
    symmetries do not change. Turning by `a` degrees about an axis of the cube moves it by sqrt(2) sin(2a), and about
    any other axis slightly more. Dividing by that at the test's angle keeps orientations less than 1 apart within it.
    """
    axes = matrices(quaternions)
    if not test.symmetric:
        return axes.reshape(*axes.shape[:-2], 9) / (2 * np.sqrt(2) * np.sin(np.radians(test.angle) / 2))
    x, y, z = axes[..., 0, :], axes[..., 1, :], axes[..., 2, :]  # (..., 3) the coordinates of the three axes.
    tensor = np.stack([(x**i * y**j * z**k).sum(-1) for i, j, k in POWERS], -1) * np.sqrt(TIMES)
    return tensor / (np.sqrt(2) * np.sin(2 * np.radians(test.angle)))


def clear_starts(positions: np.ndarray, protocol: str, offset: int) -> np.ndarray:
    """(E, T - offset) bool, the frames that CLEAR-LeWM lets a task start at: those that do not start solved under the
    protocol's test, and under `clear-hard` start at least 8 cm from the goal. The older protocols leave out tasks that
    start solved under LeWM's test, which ignores the orientation.
    """
    if not 0 < offset < positions.shape[1]:
        raise ValueError(f"no goal is {offset} steps ahead: episodes have {positions.shape[1]} frames")
    cube, turn = positions[..., CUBE], positions[..., TURN]
    distance = np.linalg.norm(cube[:, offset:] - cube[:, :-offset], axis=-1)  # In the precision of the data.
    if protocol == "strict":
        solved = (distance <= STRICT.tolerance) & (symmetric_angle(turn[:, :-offset], turn[:, offset:]) <= STRICT.angle)
    else:
        solved = distance <= TOLERANCE
    return ~solved & (distance >= 0.08) if protocol == "clear-hard" else ~solved


def hands(joints: np.ndarray) -> np.ndarray:
    """(N, 6) joint angles -> (N, 3) position of the hand.

    Begins with an arm whose angles are all 0, and turns the hand around one joint after the other, from the wrist down.
    """
    world = mujoco.MjData(model())
    mujoco.mj_kinematics(model(), world)
    hand = np.tile(world.site(HAND).xpos, (len(joints), 1))
    for joint in reversed(range(6)):
        axis, centre, angle = world.xaxis[joint], world.xanchor[joint], joints[:, joint, None]
        arm = hand - centre
        along = (arm @ axis)[:, None] * axis
        hand = centre + along + np.cos(angle) * (arm - along) + np.sin(angle) * np.cross(axis, arm)
    return hand
