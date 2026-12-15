"""The Reacher adapter against LeWM's published data, its own sampler, the code that recorded the data, and what others
measured."""

import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from make_reacher import FIVE_EPISODES  # noqa: E402

from wmaudit import Random, Rest, Straight, audit, rollout, stats  # noqa: E402
from wmaudit.benchmarks import find, reacher  # noqa: E402
from wmaudit.benchmarks.lewm import draw  # noqa: E402
from wmaudit.benchmarks.reacher import (  # noqa: E402
    FRAMES,
    STRICT_TOLERANCE,
    SUBSTEPS,
    Reacher,
    fingertips,
    model,
    pose,
    reached,
)

# The 100 tasks that CLEAR-LeWM (https://github.com/DavidSunok/CLEAR-LeWM) draws with LeWM's code and seed 42, as rows
# of LeWM's file (episode * 201 + frame), from its manifests/reacher/official-seed42-n100.json.
PUBLISHED_ROWS = """
88042 128264 136510 153436 172731 179372 185177 189268 195417 257494 261133 280889 310092 322958 332093 366898 380814
391204 404917 456080 456724 481495 556254 579531 627836 654891 663662 712570 731407 736927 744596 745250 778809 808794
825781 870290 874776 878654 882083 891202 895785 905217 905377 930487 938082 943778 956128 1000515 1005654 1031535
1058155 1096265 1098563 1114657 1134607 1265800 1269590 1279874 1294104 1315606 1346308 1362552 1371790 1372888 1379783
1401627 1407506 1407979 1442048 1478784 1494135 1496927 1523689 1527335 1529814 1543346 1555561 1564490 1570874 1579906
1599272 1617553 1653675 1663478 1672818 1673649 1687813 1691770 1725087 1725675 1784577 1795095 1805128 1820087 1854237
1862710 1889969 1944631 1951025 1960883
"""

# CLEAR-LeWM's three lists of 100 tasks for its strict protocol, as rows of LeWM's file, from its
# manifests/v0.9/reacher/strict-seed{0,1,42}-n100.json. And the tasks of each list that LeWM's released model failed,
# from its results/v1.0.0/runs/official-reacher-strict-{0,1,42}.json.
STRICT_ROWS = {
    0: """
5573 10725 16503 32928 44060 56557 67075 81565 97588 146230 149889 160561 168807 178126 248379 270589 348951 350682
456428 510867 514412 530183 537022 553050 598602 612915 621838 645820 659015 678462 717594 752345 758093 759466
767562 778955 786267 786357 805759 844550 847829 922031 961151 973945 1003525 1012578 1017394 1050914 1052793
1065811 1081307 1083598 1105944 1116164 1146709 1159594 1192821 1208838 1230748 1252033 1260423 1267821 1293683
1294201 1302118 1338094 1340781 1349602 1372102 1378464 1409628 1434861 1441220 1444039 1445495 1453941 1456415
1526418 1527340 1528334 1610776 1620021 1626944 1673584 1682380 1689878 1692935 1694174 1710546 1723482 1752799
1783639 1787993 1818538 1864373 1873192 1901908 1934496 1962796 1995171
""",
    1: """
39630 54919 69357 79279 108754 123871 125040 170901 184170 232011 233876 247341 248316 267558 287126 297214 321495
406377 431280 496318 512319 522133 524146 544260 553995 560549 586485 586540 605132 621161 645668 657769 692012
727032 738434 765562 805108 815532 843120 843554 850578 856474 903158 905459 912554 917285 921283 941842 969848
996004 1003279 1018732 1023134 1026241 1033384 1059953 1073441 1082818 1095539 1167858 1190221 1228342 1248901
1283209 1286718 1353168 1440707 1449941 1452763 1497958 1499560 1502797 1503147 1512987 1545131 1548720 1556036
1573263 1614767 1630925 1638712 1647418 1649380 1671176 1686415 1711070 1726109 1731096 1748836 1805258 1838719
1850769 1889221 1892065 1923231 1941799 1950351 1960990 1970729 2009725
""",
    42: """
87640 127445 135808 153014 171130 177574 184025 187546 195279 255393 260463 280893 308783 322439 330212 364146
379832 389418 401209 453614 455203 481224 552810 579368 627005 652781 662189 708666 727957 734085 739618 742171
778290 802897 822977 862214 873666 874021 877132 885117 891088 897944 899196 927932 933732 940979 953853 996000
997611 1023006 1048620 1088549 1093945 1107390 1132382 1262043 1263901 1279729 1284667 1302889 1343644 1355574
1367491 1371597 1376303 1388838 1400133 1405543 1429760 1465911 1488033 1491265 1514788 1516621 1519866 1540294
1541524 1556624 1559254 1566711 1594587 1616319 1641906 1653126 1670963 1671160 1674256 1690635 1709533 1714213
1773038 1785763 1804209 1814153 1847011 1848623 1886450 1937718 1940555 1943756
""",
}
LEWM_FAILED = {
    0: [6, 23, 36, 39, 42, 47, 49, 62, 70, 81, 83, 95, 96, 97],
    1: [2, 7, 11, 30, 35, 46, 58, 63, 65, 68, 75, 90, 99],
    42: [11, 18, 22, 28, 40, 47, 67, 72, 85, 88, 95, 99],
}

# The tasks that CLEAR-LeWM's random actions solved, by seed and whether the test is strict: on each strict list, from
# its results/v1.0.0/runs/random-reacher-strict-{0,1,42}.json, and on the tasks of PUBLISHED_ROWS under LeWM's own test,
# from its results/reference/reacher-official-random-seed42-n100.json.
RANDOM_SOLVED = {
    (0, True): [69],
    (1, True): [5, 11, 19, 22, 24, 62, 69, 92, 93, 96],
    (42, True): [8, 11, 33, 34, 38, 51, 56, 70, 74, 79, 80, 89, 95],
    (42, False): [4, 16, 25, 39, 46, 49, 51, 56, 62, 64, 70, 76, 82, 86, 91, 92],
}


class FullTorque(Rest):
    """Full torque toward the goal angles, which is what heading straight for the goal means without the strict test."""

    def act(self, bench, active, steps_left):
        return np.sign(bench.target - bench.angles)


class PairedRandom(Rest):
    """CLEAR-LeWM's random actions: stable-worldmodel's `RandomPolicy`, seeded like the list of tasks. It runs the 100
    tasks at once, and draws the actions of all of them at each step, in float32."""

    def __init__(self, seed: int):
        self.seed = seed

    def start(self, bench):
        self.rng = np.random.default_rng(self.seed)

    def act(self, bench, active, steps_left):
        return self.rng.uniform(-1, 1, (len(bench.source), 2)).astype(np.float32)


@pytest.fixture
def forget():
    """Load the training data anew, before and after the test."""
    for function in (reacher.episodes, reacher.training_data):
        function.cache_clear()
    yield
    for function in (reacher.episodes, reacher.training_data):
        function.cache_clear()


@pytest.fixture
def five(forget, monkeypatch):
    """Cut the training data down to five episodes, so that nothing has to be downloaded."""
    monkeypatch.setattr(reacher, "DATA", FIVE_EPISODES)
    with np.load(FIVE_EPISODES) as data:
        return dict(data)


@pytest.fixture
def everything():
    if not reacher.DATA.exists():
        pytest.skip("needs the training data: run `wmaudit reacher` once")


def replay(five: dict, episode: int, substeps: int) -> np.ndarray:
    """(200, 2) the angles that the recorded actions of an episode lead to, from its first state."""
    world, angles = mujoco.MjData(model()), []
    world.qpos, world.qvel = five["qpos"][episode, 0], five["qvel"][episode, 0]
    for frame in range(FRAMES - 1):
        world.ctrl = five["action"][episode, frame]
        mujoco.mj_step(model(), world, nstep=substeps)
        angles.append(world.qpos.copy())
    return np.array(angles)


def test_recorded_actions_give_back_the_recorded_episodes(five):
    """The copy that the adapter reads rounds LeWM's numbers to float32. Over whole episodes that adds up to less than
    a microradian."""
    for episode in range(5):
        np.testing.assert_allclose(replay(five, episode, SUBSTEPS), five["qpos"][episode, 1:], rtol=0, atol=1e-6)


def test_two_physics_steps_per_action(five):
    """With one or three, the replays are more than the tolerance away from the recorded episodes most of the time."""
    for substeps in (1, 3):
        for episode in range(5):
            assert reached(replay(five, episode, substeps), five["qpos"][episode, 1:]).mean() < 0.1


def test_tasks_are_the_ones_that_lewm_draws():
    episode, frame = draw(np.full(10_000, FRAMES), seed=42, tasks=100, offset=25)
    np.testing.assert_array_equal(episode * FRAMES + frame, np.array(PUBLISHED_ROWS.split(), int))


def test_both_joints_must_be_within_the_tolerance():
    goal = np.array([1.0, -0.5])
    assert reached(goal + [0.049, -0.049], goal)
    assert not reached(goal + [0.051, 0], goal)
    assert not reached(goal + [0, -0.051], goal)
    assert not reached(goal + [2 * np.pi, 0], goal)  # The arm looks the same a full turn on, but that does not count.


def test_success_counts_after_either_physics_step(five):
    """An arm that swings through its goal between the two physics steps of an action has reached it."""
    bench = Reacher(0, tasks=1)
    bench.target = bench.start.copy()
    bench.start, bench.start_speed = bench.target - [[0.06, 0]], np.array([[4.0, 0]])  # 0.08 radians per physics step.
    bench.reset()
    bench.step(np.zeros((1, 2)), np.ones(1, bool))
    assert bench.success().all()
    world = mujoco.MjData(model())
    world.qpos, world.qvel = bench.start[0], bench.start_speed[0]
    mujoco.mj_step(model(), world, nstep=SUBSTEPS)
    assert not reached(world.qpos, bench.target[0])  # After both physics steps, the arm is past the goal.


def test_the_moderate_test_takes_the_shoulder_the_short_way_round():
    """CLEAR-LeWM's moderate test: a full turn of the shoulder brings the arm back."""
    goal = np.array([1.0, -0.5])
    assert reached(goal + [2 * np.pi + 0.049, 0], goal, periodic=True)
    assert reached(goal + [-2 * np.pi, -0.049], goal, periodic=True)
    assert not reached(goal + [0.051, 0], goal, periodic=True)
    assert not reached(goal + [0, 2 * np.pi], goal, periodic=True)  # Not the wrist.


def test_poses_less_than_one_apart_pass_the_moderate_test():
    rng = np.random.default_rng(0)
    angles = rng.uniform(-10, 10, (100_000, 2))
    turns = 2 * np.pi * rng.integers(-1, 2, 100_000)  # Of the shoulder.
    goals = angles + rng.normal(0, 0.04, angles.shape) + np.column_stack([turns, np.zeros(100_000)])
    near = np.linalg.norm(pose(angles, periodic=True) - pose(goals, periodic=True), axis=1) < 1
    assert 0.2 < near.mean() < 0.8
    np.testing.assert_array_equal(reached(angles, goals, periodic=True)[near], True)


def test_moderate_success_counts_only_when_an_action_ends(five):
    """CLEAR-LeWM's moderate test runs both physics steps of an action. An arm that swings through its goal between
    them has not reached it."""
    bench = Reacher(0, tasks=1, protocol="moderate")
    bench.target = bench.start.copy()
    bench.start, bench.start_speed = bench.target - [[0.06, 0]], np.array([[4.0, 0]])  # 0.08 radians per physics step.
    bench.reset()
    bench.step(np.zeros((1, 2)), np.ones(1, bool))
    assert not bench.success()[0]


def test_held_out_tasks(five):
    """Under CLEAR-LeWM's `clear-standard`, a task is cut from an episode held out of training, and the older
    protocols keep LeWM's test."""
    bench = Reacher(0, tasks=1, protocol="clear-standard")
    assert bench.name == "reacher-clear-standard" and bench.test == "lewm"
    assert bench.recording.heldout.sum() == 1 and bench.recording.heldout[bench.source].all()


def test_fingertips_are_where_mujoco_puts_the_finger():
    world = mujoco.MjData(model())
    for angles in np.random.default_rng(0).uniform(-3, 3, (20, 2)):
        world.qpos = angles
        mujoco.mj_forward(model(), world)
        np.testing.assert_allclose(fingertips(angles), world.geom("finger").xpos[:2], rtol=0, atol=1e-12)


def test_strict_success_takes_two_actions_in_a_row_at_the_goal(five):
    """An arm that rests at its goal has reached it after the second action. One that swings through it between the two
    physics steps of an action has not."""
    bench = Reacher(0, tasks=1, strict=True)
    bench.start = bench.target = np.array([[1.0, 0.0]])  # A straight arm: the fingertip is 24 cm from the shoulder.
    bench.start_speed = np.zeros((1, 2))
    bench.reset()
    for solved in (False, True):
        bench.step(np.zeros((1, 2)), np.ones(1, bool))
        assert bench.success()[0] == solved

    bench.start, bench.start_speed = bench.target - [[0.06, 0]], np.array([[4.0, 0]])  # 0.08 radians per physics step.
    bench.reset()
    bench.step(np.zeros((1, 2)), np.ones(1, bool))
    world = mujoco.MjData(model())
    world.qpos, world.qvel = bench.start[0], bench.start_speed[0]
    mujoco.mj_step(model(), world, nstep=SUBSTEPS)
    np.testing.assert_allclose(bench.angles[0], world.qpos, rtol=0, atol=1e-12)  # Both ran, the first reached it.
    assert not bench.success()[0] and bench.held[0] == 0  # The fingertip ended about 2 cm past the goal's.


def test_strict_audit(five):
    """Heading for the goal and braking solves every task. There is no best policy."""
    result = audit(partial(Reacher, tasks=5, strict=True), seeds=[0])
    assert result.name == "reacher-strict" and result.tasks == 5
    assert result.solved["straight to the goal"] == 5 and "best possible" not in result.solved


def test_audit(five):
    result = audit(partial(Reacher, tasks=10), seeds=[0])
    assert result.name == "reacher" and result.cut_from_training == result.recorded == 10
    assert result.solved["best possible"] == result.solved["lookup (state)"] == result.solved["lookup (pose)"] == 10
    assert list(result.solved) == [
        "do nothing",
        "random actions",
        "straight to the goal",
        "lookup (state)",
        "lookup (state, own episode hidden)",
        "lookup (pose)",
        "lookup (pose, own episode hidden)",
        "best possible",
    ]


def test_other_goals_and_budgets(five):
    ((name, make),) = find("reacher-50-100").items()
    bench = make(0)
    assert (bench.name, bench.budget) == (name, 100)
    np.testing.assert_array_equal(bench.target, five["qpos"][bench.source, bench.frame + 50])
    with pytest.raises(ValueError, match="longest episode has 201 frames"):
        Reacher(offset=201)
    ((name, make),) = find("reacher-50-100-strict").items()
    assert make.keywords == {"protocol": "strict", "offset": 50, "budget": 100}
    assert Reacher(0, tasks=5, offset=50, budget=100, strict=True).name == name
    with pytest.raises(ValueError, match="only 5 episodes"):
        make(0)  # Like CLEAR-LeWM, 100 tasks, each from another episode.
    with pytest.raises(ValueError, match="longest episode has 201 frames"):
        Reacher(offset=201, strict=True)


def test_download(forget, monkeypatch, tmp_path, capsys):
    """With a stand-in for Hugging Face that has five episodes, in two pieces."""
    arrow = pytest.importorskip("pyarrow")
    with np.load(FIVE_EPISODES) as data:
        published = {name: x.reshape(5 * FRAMES, -1) for name, x in data.items()}
    rows = np.arange(5 * FRAMES, dtype=np.int32)
    published["episode_idx"], published["step_idx"] = rows // FRAMES, rows % FRAMES

    def column(name):
        x = published[name]
        if x.ndim == 1:
            return arrow.chunked_array([x[:400], x[400:]])
        return arrow.chunked_array([arrow.FixedSizeListArray.from_arrays(p.ravel(), 2) for p in (x[:400], x[400:])])

    dataset = SimpleNamespace(to_table=lambda columns: arrow.table({name: column(name) for name in columns}))
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda source, version: dataset))
    monkeypatch.setattr(reacher, "DATA", tmp_path / "new" / "reacher.npz")
    actions, angles, speeds = reacher.episodes()
    np.testing.assert_array_equal(actions[:, :-1], published["action"].reshape(5, FRAMES, 2)[:, :-1])
    np.testing.assert_array_equal(actions[:, -1], 0)
    np.testing.assert_array_equal(angles, published["qpos"].reshape(5, FRAMES, 2))
    np.testing.assert_array_equal(speeds, published["qvel"].reshape(5, FRAMES, 2))
    assert "64 MB" in capsys.readouterr().err
    assert [file.name for file in reacher.DATA.parent.iterdir()] == ["reacher.npz"]
    monkeypatch.delitem(sys.modules, "lance")
    reacher.episodes.cache_clear()
    np.testing.assert_array_equal(reacher.episodes()[0], actions)  # This time from the file.

    published["step_idx"][[3, 4]] = published["step_idx"][[4, 3]]
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda source, version: dataset))
    reacher.DATA.unlink()
    reacher.episodes.cache_clear()
    with pytest.raises(ValueError, match="in order"):
        reacher.episodes()


@pytest.mark.slow
def test_how_many_tasks_start_solved(everything):
    """CLEAR-LeWM counts 0.5665340909% of the 1,760,000 possible tasks that start at their goal, and 2 of its 100."""
    _, angles, _ = reacher.episodes()
    solved = reached(angles[:, :-25], angles[:, 25:])
    assert (solved.sum(), solved.size) == (9_971, 1_760_000)
    episode, frame = draw(np.full(10_000, FRAMES), seed=42, tasks=100, offset=25)
    np.testing.assert_array_equal(np.flatnonzero(solved[episode, frame]), [16, 56])


@pytest.mark.slow
def test_the_data_come_from_random_actions(everything):
    """LeWM's paper says that a Soft Actor-Critic policy collected them. stable-worldmodel's collect_reacher.py runs its
    `RandomPolicy` on ten worlds at once, seeded from numpy's `default_rng(3072)`: their first actions are its first
    draws."""
    actions, _, _ = reacher.episodes()
    policy = np.random.default_rng(np.random.default_rng(3072).integers(0, 1_000_000).item())
    np.testing.assert_array_equal(actions[:10, 0], policy.uniform(-1, 1, (10, 2)).astype(np.float32))
    recorded = actions[:, :-1]
    assert abs(recorded.mean()) < 0.001 and abs(recorded.std() - 1 / np.sqrt(3)) < 0.001  # Uniform on [-1, 1].


@pytest.mark.slow
def test_random_actions_do_as_well_as_in_the_original_world(everything):
    """CLEAR-LeWM's random actions solved 16 of its 100 tasks in stable-worldmodel's own world."""
    bench = Reacher(42, tasks=100)
    solved = sum(int(rollout(bench, Random(np.random.default_rng(seed))).sum()) for seed in range(10))
    assert stats.fisher(solved, 1000, 16, 100) > 0.05


def test_lewm_outcomes_task_by_task():
    """scores/clear-lewm-v1.json gives LeWM's outcomes on the strict tasks in the order of CLEAR-LeWM's lists."""
    published = json.loads((Path(__file__).parents[1] / "scores" / "clear-lewm-v1.json").read_text())
    failed = [task for task, outcome in enumerate(published["outcomes"]["reacher-strict"]["LeWM"]) if outcome == "0"]
    assert failed == [100 * i + task for i, seed in enumerate(STRICT_ROWS) for task in LEWM_FAILED[seed]]


@pytest.mark.slow
def test_lewm_does_worse_than_the_straight_line(everything):
    """Full torque toward the goal solves all of CLEAR-LeWM's 100 tasks. The released LeWM solved 87 of them."""
    assert rollout(Reacher(42, tasks=100), Straight()).all()
    assert stats.fisher(87, 100, 100, 100) < 0.001


@pytest.mark.slow
def test_how_many_strict_tasks_start_solved(everything):
    """CLEAR-LeWM's strict protocol leaves out 2.2419318181818184% of the 1,760,000 possible tasks: those whose
    fingertip starts within 1 cm of the goal's."""
    tips = fingertips(reacher.episodes()[1])
    solved = np.linalg.norm(tips[:, 25:] - tips[:, :-25], axis=-1) <= STRICT_TOLERANCE
    assert (solved.sum(), solved.size) == (39_458, 1_760_000)


@pytest.mark.slow
def test_strict_tasks_are_the_ones_that_clear_lewm_draws(everything):
    for seed, rows in STRICT_ROWS.items():
        bench = Reacher(seed, tasks=100, strict=True)
        np.testing.assert_array_equal(bench.source * FRAMES + bench.frame, np.array(rows.split(), int))


@pytest.mark.slow
@pytest.mark.parametrize("seed, strict", list(RANDOM_SOLVED))
def test_clear_lewm_random_runs_replay_task_for_task(everything, seed, strict):
    """Replayed with the same random numbers, CLEAR-LeWM's random actions solve the tasks that they solved in
    stable-worldmodel's world, and no others. So the tasks, their starts, the physics and both tests of success agree,
    and its 1 of 100 on seed 0 is what those numbers give, not a bug."""
    solved = rollout(Reacher(seed, tasks=100, strict=strict), PairedRandom(seed))
    assert np.flatnonzero(solved).tolist() == RANDOM_SOLVED[seed, strict]


@pytest.mark.slow
def test_random_actions_under_the_strict_test(everything):
    """CLEAR-LeWM's random actions solved 1, 10 and 13 of its three lists of strict tasks. Here they solve about 10 of
    each."""
    benches = [Reacher(seed, tasks=100, strict=True) for seed in STRICT_ROWS]
    solved = sum(int(rollout(bench, Random(np.random.default_rng(i))).sum()) for bench in benches for i in range(10))
    assert stats.fisher(solved, 3000, 24, 300) > 0.05


@pytest.mark.slow
def test_lewm_does_more_than_swing_through_but_less_than_braking(everything):
    """On CLEAR-LeWM's 300 strict tasks, LeWM's released model solved 261. Full torque solves 225, and LeWM solves 65 of
    the 75 that it fails. Heading for the goal and braking solves all 300."""
    benches = [Reacher(seed, tasks=100, strict=True) for seed in STRICT_ROWS]
    lewm = np.ones(300, bool)
    lewm[[100 * i + task for i, seed in enumerate(STRICT_ROWS) for task in LEWM_FAILED[seed]]] = False
    full_torque = np.concatenate([rollout(bench, FullTorque()) for bench in benches])
    assert (lewm.sum(), full_torque.sum(), (lewm & ~full_torque).sum()) == (261, 225, 65)
    assert all(rollout(bench, Straight()).all() for bench in benches)
    assert stats.fisher(261, 300, 300, 300) < 0.001
