"""The Reacher adapter against LeWM's published data, its own sampler, the code that recorded the data, and what others
measured."""

import sys
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from make_reacher import FIVE_EPISODES  # noqa: E402

from wmaudit import Random, Straight, audit, rollout, stats  # noqa: E402
from wmaudit.benchmarks import find, reacher  # noqa: E402
from wmaudit.benchmarks.lewm import draw  # noqa: E402
from wmaudit.benchmarks.reacher import FRAMES, SUBSTEPS, Reacher, model, reached  # noqa: E402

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


@pytest.mark.slow
def test_lewm_does_worse_than_the_straight_line(everything):
    """Full torque toward the goal solves all of CLEAR-LeWM's 100 tasks. The released LeWM solved 87 of them."""
    assert rollout(Reacher(42, tasks=100), Straight()).all()
    assert stats.fisher(87, 100, 100, 100) < 0.001
