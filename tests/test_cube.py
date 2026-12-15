"""The Cube adapter against LeWM's published data, its own sampler, OGBench's own world, and what others measured."""

import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from make_cube import FIVE_EPISODES, play  # noqa: E402

from wmaudit import Best, Lookup, Random, Rest, Straight, audit, rollout, stats  # noqa: E402
from wmaudit.benchmarks import cube, find  # noqa: E402
from wmaudit.benchmarks.cube import (  # noqa: E402
    ARM,
    CUBE,
    FRAMES,
    POSE,
    STRICT,
    TOLERANCE,
    TURN,
    Cube,
    angle,
    command,
    hands,
    model,
    orientation,
    symmetric_angle,
)
from wmaudit.benchmarks.lewm import draw  # noqa: E402

ORIGINAL_PHYSICS = tuple(map(int, mujoco.__version__.split(".")[:2])) < (3, 7)  # Then the gripper changed.

# What LeWM's eval.py prints as `random_episode_indices`, with its settings for Cube (seed 42).
PUBLISHED_ROWS = """
128267 136513 172735 179377 185182 189273 257500 332101 366907 404927 456735 556268 712588 745268 808839 870336 882105
891249 895808 905240 905399 1005679 1031561 1058181 1096293 1114684 1269622 1294136 1315639 1362611 1401662 1408039
1442084 1478821 1523727 1529852 1555599 1564529 1570913 1579945 1653716 1663520 1687855 1725130 1725718 1784621 1795165
1862756 1951073 1960957
"""


@pytest.fixture
def forget():
    """Load the training data anew, before and after the test."""
    for function in (cube.episodes, cube.training_data):
        function.cache_clear()
    yield
    for function in (cube.episodes, cube.training_data):
        function.cache_clear()


@pytest.fixture
def five(forget, monkeypatch):
    """Cut the training data down to five episodes, so that nothing has to be downloaded."""
    monkeypatch.setattr(cube, "DATA", FIVE_EPISODES)
    with np.load(FIVE_EPISODES) as data:
        return dict(data)


@pytest.fixture
def everything():
    if not cube.DATA.exists():
        pytest.skip("needs the training data: run `wmaudit cube` once")


def turned(quaternions: np.ndarray, axes: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """(N, 4) orientations (w, x, y, z), turned further about (N, 3) axes of the cube by (N,) angles."""
    half = np.radians(degrees)[:, None] / 2
    w, v = quaternions[:, :1], quaternions[:, 1:]
    dw, dv = np.cos(half), np.sin(half) * axes / np.linalg.norm(axes, axis=1, keepdims=True)
    return np.concatenate([w * dw - (v * dv).sum(1, keepdims=True), w * dv + dw * v + np.cross(v, dv)], 1)


def test_turns_of_the_cube_up_to_its_symmetries():
    """A quarter turn about an axis of the cube leaves it looking the same."""
    rng = np.random.default_rng(0)
    start = rng.normal(size=(1000, 4))
    quarter = turned(start, np.eye(3)[rng.integers(0, 3, 1000)], np.full(1000, 90.0))
    np.testing.assert_allclose(angle(start, quarter), 90, rtol=0, atol=1e-6)
    np.testing.assert_allclose(symmetric_angle(start, quarter), 0, rtol=0, atol=1e-5)
    small = turned(start, rng.normal(size=(1000, 3)), np.full(1000, 10.0))
    np.testing.assert_allclose(angle(start, small), 10, rtol=0, atol=1e-6)
    np.testing.assert_allclose(symmetric_angle(start, small), 10, rtol=0, atol=1e-6)


@pytest.mark.parametrize("test, measure", [(STRICT, symmetric_angle), (POSE, angle)])
def test_orientations_less_than_one_apart_pass_the_test(test, measure):
    rng = np.random.default_rng(0)
    start = rng.normal(size=(100_000, 4))
    goal = turned(start, rng.normal(size=(100_000, 3)), rng.uniform(0, 30, 100_000))
    if test.symmetric:  # Seen from another side.
        goal = turned(goal, np.eye(3)[rng.integers(0, 3, 100_000)], 90.0 * rng.integers(0, 4, 100_000))
    near = np.linalg.norm(orientation(start, test) - orientation(goal, test), axis=1) < 1
    assert 0.2 < near.mean() < 0.8
    assert (measure(start, goal)[near] < test.angle).all()


def test_strict_success_takes_three_steps_in_a_row_at_the_goal(five):
    """At the start of an episode, the cube rests at its goal and the hand is far from it: the task is solved after the
    third step, not before. Turned 20 degrees from its goal, it never is."""
    _, positions, velocities = cube.episodes()
    for degrees, solved in ((0.0, [False, False, True]), (20.0, [False, False, False])):
        bench = Cube(0, tasks=1, protocol="strict")
        bench.start, bench.start_velocity = positions[:1, 0].astype(float), velocities[:1, 0].astype(float)
        bench.target = positions[:1, 0, CUBE].astype(float)
        bench.target_turn = turned(positions[:1, 0, TURN].astype(float), np.array([[0, 0, 1.0]]), np.array([degrees]))
        bench.reset()
        outcomes = []
        for _ in solved:
            bench.step(bench.rest_actions(), np.ones(1, bool))
            outcomes.append(bool(bench.success()[0]))
        assert outcomes == solved
    assert bench.best_actions(bench.budget) is None


def test_clear_lewm_protocols(five):
    """Its older protocols score the cube's orientation without its symmetries, for five steps in a row."""
    bench = Cube(0, tasks=1, protocol="clear-hard")
    assert (bench.name, bench.test) == ("cube-clear-hard", POSE)
    assert bench.recording.heldout.sum() == 1 and bench.recording.heldout[bench.source].all()
    assert find("cube-strict")["cube-strict"].keywords == {"protocol": "strict"}
    with pytest.raises(ValueError, match="draw the frames that tasks start at"):
        Cube(0, protocol="strict", frame=10)


def test_recorded_actions_lead_from_one_recorded_state_to_the_next(five):
    world, targets, after = mujoco.MjData(model()), [], []
    episode, frame = (x.ravel() for x in np.mgrid[:5, 1 : FRAMES - 1 : 3])
    for position, velocity, action in zip(*(five[name][episode, frame] for name in ("qpos", "qvel", "action"))):
        position, velocity = position.astype(np.float64), velocity.astype(np.float64)
        earlier = position.copy()
        mujoco.mj_integratePos(model(), earlier, velocity, -model().opt.timestep)
        world.qpos = earlier
        mujoco.mj_kinematics(model(), world)  # The original read the pose of the hand before the last 2 ms.
        world.qpos, world.qvel = position, velocity
        command(world, action)
        targets.append(world.ctrl.copy())
        mujoco.mj_step(model(), world, nstep=cube.SUBSTEPS)
        after.append(world.qpos.copy())
    targets, after, expected = np.array(targets), np.array(after), five["qpos"][episode, frame + 1]
    np.testing.assert_allclose(targets, five["control"][episode, frame + 1], rtol=0, atol=1e-4)
    np.testing.assert_allclose(after[:, ARM], expected[:, ARM], rtol=0, atol=1e-5 if ORIGINAL_PHYSICS else 1e-3)
    np.testing.assert_allclose(after[:, CUBE], expected[:, CUBE], rtol=0, atol=1e-5 if ORIGINAL_PHYSICS else 1e-3)


def test_same_outcomes_as_in_the_original_world(five):
    """Doing nothing, random actions, the straight line and the recorded actions, each on 50 tasks."""
    different = play(Cube(0)) != five["solved_at"]
    assert different.sum() <= (0 if ORIGINAL_PHYSICS else 6)


def test_tasks_are_the_ones_that_lewm_draws():
    episode, frame = draw(np.full(10_000, FRAMES), seed=42, tasks=50, offset=25)
    np.testing.assert_array_equal(episode * FRAMES + frame, np.array(PUBLISHED_ROWS.split(), int))


def test_position_of_the_hand():
    joints, world, expected = np.random.default_rng(0).uniform(-np.pi, np.pi, (100, 6)), mujoco.MjData(model()), []
    for angles in joints:
        world.qpos[ARM] = angles
        mujoco.mj_kinematics(model(), world)
        expected.append(world.site(cube.HAND).xpos.copy())
    np.testing.assert_allclose(hands(joints), expected, rtol=0, atol=1e-12)


def test_an_open_hand_never_matches_one_that_holds_the_cube(five):
    states = cube.training_data().views["state"].states.reshape(-1, 7)
    holds, is_open = states[:, 2] * TOLERANCE > 0.05, five["qpos"][..., 6].ravel() < 0.05 * cube.CLOSED
    assert holds.any() and is_open.any()
    assert states[holds, -1].min() - states[is_open, -1].max() > 1


def test_audit(five):
    result = audit(partial(Cube, tasks=10), seeds=[0])
    assert result.name == "cube" and result.cut_from_training == result.recorded == 10
    assert result.solved["best possible"] == result.solved["lookup (state)"] == 10
    assert list(result.solved) == [
        "do nothing",
        "random actions",
        "straight to the goal",
        "lookup (state)",
        "lookup (state, own episode hidden)",
        "best possible",
    ]


def test_other_goals_and_budgets(five):
    ((name, make),) = find("cube-50-100").items()
    bench = make(0)
    assert (bench.name, bench.budget) == (name, 100)
    np.testing.assert_array_equal(bench.target, five["qpos"][bench.source, bench.frame + 50, CUBE])
    with pytest.raises(ValueError, match="longest episode has 201 frames"):
        Cube(offset=201)


def test_tasks_that_all_start_at_the_same_frame(five):
    """At frame 10, the cube still has to be grasped. Its goal is in the air, so it takes the recorded actions."""
    ((name, make),) = find("cube-from-10").items()
    bench = make(0, tasks=10)
    assert bench.name == name
    np.testing.assert_array_equal(bench.source, Cube(0, tasks=10).source)
    np.testing.assert_array_equal(bench.start, five["qpos"][bench.source, 10])
    np.testing.assert_array_equal(bench.start_velocity, five["qvel"][bench.source, 10])
    np.testing.assert_array_equal(bench.target, five["qpos"][bench.source, 35, CUBE])
    assert [rollout(bench, policy).sum() for policy in (Rest(), Straight(), Best())] == [0, 0, 10]
    ((name, make),) = find("cube-50-100-from-150").items()
    bench = make(0)
    assert (bench.name, bench.budget) == (name, 100)
    np.testing.assert_array_equal(bench.target, five["qpos"][bench.source, FRAMES - 1, CUBE])
    for frame in (-1, 151):
        with pytest.raises(ValueError, match=f"no goal is 50 steps after frame {frame}: episodes have 201 frames"):
            Cube(offset=50, frame=frame)


def test_download(forget, monkeypatch, tmp_path, capsys):
    """With a stand-in for Hugging Face that has five episodes, in two pieces."""
    arrow = pytest.importorskip("pyarrow")
    with np.load(FIVE_EPISODES) as data:
        published = dict(data)

    def column(name):
        pieces = [np.concatenate(published[name][part]) for part in (slice(2), slice(2, 5))]
        return arrow.chunked_array([arrow.FixedSizeListArray.from_arrays(x.ravel(), x.shape[1]) for x in pieces])

    dataset = SimpleNamespace(to_table=lambda columns: arrow.table({name: column(name) for name in columns}))
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda source, version: dataset))
    monkeypatch.setattr(cube, "DATA", tmp_path / "new" / "cube.npz")
    actions, positions, velocities = cube.episodes()
    np.testing.assert_array_equal(actions[:, :-1], published["action"][:, :-1])
    np.testing.assert_array_equal(actions[:, -1], 0)
    np.testing.assert_array_equal(positions, published["qpos"])
    np.testing.assert_array_equal(velocities, published["qvel"])
    assert "370 MB" in capsys.readouterr().err
    assert [file.name for file in cube.DATA.parent.iterdir()] == ["cube.npz"]
    monkeypatch.delitem(sys.modules, "lance")
    cube.episodes.cache_clear()
    np.testing.assert_array_equal(cube.episodes()[0], actions)  # This time from the file.


@pytest.mark.slow
def test_how_many_tasks_start_solved(everything):
    """https://arxiv.org/abs/2610.01224 reports 745 of 2,000. https://arxiv.org/abs/2611.00427 reports 183 of the 250
    tasks of seeds 42 to 46, which is right only if height does not count."""
    _, positions, _ = cube.episodes()
    way = positions[:, 25:, CUBE].astype(np.float64) - positions[:, :-25, CUBE]
    assert (np.linalg.norm(way, axis=-1) <= TOLERANCE).mean() == pytest.approx(0.384, abs=0.001)
    way = np.stack([bench.target - bench.start[:, CUBE] for bench in map(Cube, range(42, 47))])
    assert (np.linalg.norm(way, axis=-1) <= TOLERANCE).sum(1)[0] == 16
    assert (np.linalg.norm(way, axis=-1) <= TOLERANCE).sum() == 93
    assert (np.linalg.norm(way[..., :2], axis=-1) <= TOLERANCE).sum() == 183


@pytest.mark.slow
def test_every_episode_follows_the_same_routine(everything):
    """The arm lifts the cube and puts it down elsewhere, then lifts it again and puts it back in the same place."""
    _, positions, _ = cube.episodes()
    high = positions[..., CUBE][..., 2] > 0.03
    lifted, landed = high[:, 1:] & ~high[:, :-1], ~high[:, 1:] & high[:, :-1]
    usual = np.flatnonzero((lifted.sum(1) == 2) & (landed.sum(1) == 2))
    assert len(usual) == 9996
    lifted, landed = (np.nonzero(x[usual])[1].reshape(-1, 2) for x in (lifted, landed))
    assert (lifted.min(0) >= (28, 114)).all() and (lifted.max(0) <= (32, 121)).all()
    way = positions[usual[:, None], landed + 1, CUBE.start : CUBE.start + 2]
    way = np.linalg.norm(way - positions[usual[:, None], lifted, CUBE.start : CUBE.start + 2], axis=-1)
    assert np.median(way[:, 0]) == pytest.approx(0.21, abs=0.01)
    assert (way[:, 1] < TOLERANCE).mean() > 0.998


@pytest.mark.slow
def test_which_kinds_of_tasks_the_policies_solve(everything):
    """On the 1,000 tasks of the report. The cube starts at its goal, or else in the hand, or else it takes a grasp."""
    counts = {"tasks": 0, "rest": 0, "random": 0, "straight": 0, "lookup": 0}
    for seed in range(1000, 21000, 1000):
        bench = Cube(seed)
        at, hand, grip = np.split(cube.features(bench.start), [3, 6], axis=1)
        there = np.linalg.norm(at - bench.goal("state"), axis=1) <= 1
        around = np.linalg.norm(at - hand, axis=1) < 0.5  # The hand is within 2 cm of the cube, closed or not.
        held = around & (grip[:, 0] > 1)
        kinds = np.stack([there, ~there & held, ~there & ~held])
        counts["tasks"] += kinds.sum(1)
        policies = [Rest(), Random(np.random.default_rng([seed, 1])), Straight(), Lookup(skip_source=True, seed=seed)]
        for name, policy in zip(("rest", "random", "straight", "lookup"), policies):
            solved = kinds & rollout(bench, policy)
            counts[name] += solved.sum(1)
            assert name != "straight" or around[solved[2]].all()  # The open hand only has to close.
    assert counts["tasks"].tolist() == [373, 420, 207]
    expected = {"rest": (373, 72, 0), "random": (372, 109, 1), "straight": (373, 420, 53), "lookup": (373, 420, 207)}
    for name, solved in expected.items():
        np.testing.assert_allclose(counts[name], solved, rtol=0, atol=0 if ORIGINAL_PHYSICS else 5)


@pytest.mark.slow
def test_at_frame_10_the_cube_still_has_to_be_grasped(everything):
    """https://github.com/lucas-maes/le-wm/issues/23 starts LeWM's 50 tasks there, which gives `Cube(42, frame=10)`."""
    states = TOLERANCE * cube.training_data().views["state"].states
    at, hand, goal, nearer_goal = states[:, 10, :3], states[:, 10, 3:6], states[:, 35, :3], states[:, 34, :3]
    gap = np.linalg.norm(at - hand, axis=1)
    assert gap.min() > 0.09 and np.median(gap) == pytest.approx(0.16, abs=0.005)
    assert np.median(goal[:, 2] - at[:, 2]) == pytest.approx(0.08, abs=0.005)
    assert (np.linalg.norm(goal - at, axis=1) <= TOLERANCE).sum() == 10  # They start solved.
    assert (np.linalg.norm(nearer_goal - at, axis=1) <= TOLERANCE).sum() == 539
    policies = [Random(np.random.default_rng([42, 1])), Straight(), Lookup(skip_source=True, seed=42)]
    solved = [rollout(Cube(42, frame=10), policy).sum() for policy in policies]
    np.testing.assert_allclose(solved, (0, 0, 49), rtol=0, atol=0 if ORIGINAL_PHYSICS else 1)


@pytest.mark.slow
def test_lewm_does_worse_than_the_straight_line(everything):
    """LeWM's released model solves 175 of the 250 tasks of seeds 42 to 46, says https://arxiv.org/abs/2611.00427."""
    benches, policies = [Cube(seed) for seed in range(42, 47)], [Rest(), Straight(), Lookup(skip_source=True)]
    solved = [sum(rollout(bench, policy).sum() for bench in benches) for policy in policies]
    np.testing.assert_allclose(solved, (113, 207, 250), rtol=0, atol=0 if ORIGINAL_PHYSICS else 3)
    assert stats.fisher(175, 250, solved[1], 250) < 0.005
