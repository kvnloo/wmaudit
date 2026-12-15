"""The Push-T adapter against LeWM's published data, its own sampler, stable-worldmodel's own world, and what others
measured."""

import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

pymunk = pytest.importorskip("pymunk")

from make_pusht import SIX_EPISODES, play  # noqa: E402

from wmaudit import Best, Lookup, Random, Rest, Straight, audit, recorded_solutions, rollout, stats  # noqa: E402
from wmaudit.benchmarks import find, pusht  # noqa: E402
from wmaudit.benchmarks.lewm import draw  # noqa: E402
from wmaudit.benchmarks.pusht import STRICT, PushT, Table, features, reached  # noqa: E402

ORIGINAL_PHYSICS = tuple(map(int, pymunk.version.split(".")[:2])) < (7, 4)  # From 7.4 on, a few runs end differently.

# What LeWM's eval.py prints as `random_episode_indices`, with its settings for Push-T (seed 42), in
# https://github.com/lucas-maes/le-wm/issues/79.
PUBLISHED_ROWS = """
150187 159883 201656 209210 216281 221571 305393 388512 429216 472611 532318 645504 829098 867812 941648 1015425
1028336 1038327 1043460 1054182 1054375 1175223 1206116 1237214 1279178 1299073 1475334 1504936 1529287 1582218 1627801
1635424 1673952 1715192 1768147 1775706 1805133 1816073 1823056 1832756 1920150 1933212 1962500 2005033 2005680 2069969
2083086 2164264 2263297 2275346
"""


@pytest.fixture
def forget():
    """Load the training data anew, before and after the test."""
    for function in (pusht.episodes, pusht.training_data):
        function.cache_clear()
    yield
    for function in (pusht.episodes, pusht.training_data):
        function.cache_clear()


@pytest.fixture
def six(forget, monkeypatch):
    """Cut the training data down to six episodes, so that nothing has to be downloaded."""
    monkeypatch.setattr(pusht, "DATA", SIX_EPISODES)
    with np.load(SIX_EPISODES) as data:
        return dict(data)


@pytest.fixture
def everything():
    if not pusht.DATA.exists():
        pytest.skip("needs the training data: run `wmaudit pusht` once")


def replay(episode: int) -> np.ndarray:
    """(T, 7) the states that the recorded actions of an episode lead to, from its first state."""
    actions, states, lengths = pusht.episodes()
    table, replayed = Table(states[episode, 0].astype(np.float64)), []
    for action in actions[episode, : lengths[episode]]:
        replayed.append(table.state())
        table.step(action)
    return np.array(replayed)


def test_recorded_actions_give_back_the_recorded_states(six):
    """Three replays of each of two demonstrations, played from their start."""
    for episode, length in enumerate(six["lengths"]):
        np.testing.assert_allclose(replay(episode), pusht.episodes()[1][episode, :length], rtol=0, atol=1e-4)


def test_same_outcomes_as_in_the_original_world(six):
    """Doing nothing, random actions, the straight line and the recorded actions, each on 50 tasks."""
    np.testing.assert_array_equal(play(PushT(0)), six["solved_at"])


def test_tasks_are_the_ones_that_lewm_draws():
    """LeWM's eval.py finds 1,869,611 frames that are 25 steps or more before the end of their episode."""
    with np.load(SIX_EPISODES) as data:
        lengths = data["all_lengths"].astype(int)
    assert (len(lengths), lengths.sum(), (lengths - 25).sum()) == (18_685, 2_336_736, 1_869_611)
    episode, frame = draw(lengths, seed=42, tasks=50, offset=25)
    rows = (np.cumsum(lengths) - lengths)[episode] + frame
    np.testing.assert_array_equal(rows, np.array(PUBLISHED_ROWS.split(), int))


def test_success_takes_the_agent_the_block_and_its_angle():
    goal = np.array([100.0, 100, 300, 300, 0.1, 0, 0])
    changes = {
        (19, 0, 0, 0, 0): True,
        (21, 0, 0, 0, 0): False,
        (0, 0, 14, 14, 0): True,
        (14, 0, 14, 14, 0): False,  # The agent and the block are each near, but not both together.
        (0, 0, 0, 0, np.radians(19)): True,
        (0, 0, 0, 0, np.radians(21)): False,
        (0, 0, 0, 0, 2 * np.pi - 0.3): True,  # 0.3 radians the other way round.
        (0, 0, 0, 0, 2 * np.pi - 0.4): False,
    }
    states = goal + np.array([[*change, 0, 0] for change in changes])
    np.testing.assert_array_equal(reached(states, np.tile(goal, (len(states), 1))), list(changes.values()))


def test_states_less_than_one_apart_pass_both_tests_of_success():
    rng = np.random.default_rng(0)
    states = np.zeros((100_000, 7))
    states[:, :4], states[:, 4] = rng.uniform(0, 512, (100_000, 4)), rng.uniform(0, 2 * np.pi, 100_000)
    goals = states + rng.normal(0, [10, 10, 10, 10, 0.3, 0, 0], states.shape)
    goals[:, 4] %= 2 * np.pi
    near = np.linalg.norm(features(states) - features(goals), axis=1) < 1
    assert 0.2 < near.mean() < 0.8
    np.testing.assert_array_equal(reached(states, goals)[near], True)


def test_strict_test_counts_the_block_alone():
    """CLEAR-LeWM's strict test: the block within 10 pixels and 10 degrees of its goal, wherever the agent is."""
    goal = np.array([100.0, 100, 300, 300, 0.1, 0, 0])
    changes = {
        (200, -50, 0, 0, 0): True,
        (0, 0, 9, 0, 0): True,
        (0, 0, 11, 0, 0): False,
        (0, 0, 0, 0, np.radians(9)): True,
        (0, 0, 0, 0, np.radians(11)): False,
    }
    states = goal + np.array([[*change, 0, 0] for change in changes])
    np.testing.assert_array_equal(reached(states, np.tile(goal, (len(states), 1)), STRICT), list(changes.values()))


def test_blocks_less_than_one_apart_pass_the_strict_test():
    rng = np.random.default_rng(0)
    states = np.zeros((100_000, 7))
    states[:, :4], states[:, 4] = rng.uniform(0, 512, (100_000, 4)), rng.uniform(0, 2 * np.pi, 100_000)
    goals = states + rng.normal(0, [100, 100, 5, 5, 0.15, 0, 0], states.shape)
    goals[:, 4] %= 2 * np.pi
    near = np.linalg.norm(features(states, STRICT, agent=False) - features(goals, STRICT, agent=False), axis=1) < 1
    assert 0.2 < near.mean() < 0.8
    np.testing.assert_array_equal(reached(states, goals, STRICT)[near], True)


def test_strict_success_takes_three_steps_in_a_row_at_the_goal(six):
    """Nothing pushes the block, so it stays at its goal: the task is solved after the third step, not before."""
    bench = PushT(0, tasks=1, protocol="strict")
    bench.start = np.array([[100.0, 100, 300, 300, 0.5, 0, 0]])  # The agent rests far from the block.
    bench.target = bench.start + [[300, 0, 0, 0, 0, 0, 0]]  # The agent's goal does not count.
    bench.reset()
    for solved in (False, False, True):
        bench.step(bench.rest_actions(), np.ones(1, bool))
        assert bench.success()[0] == solved
    assert bench.best_actions(bench.budget) is None


def test_held_out_tasks_with_copies_in_training(six):
    """Under CLEAR-LeWM's `clear-standard`, a task is cut from an episode held out of training, but other replays of
    its demonstration are training data."""
    result = audit(partial(PushT, tasks=1, protocol="clear-standard"), seeds=[0])
    assert (result.name, result.episodes, result.heldout) == ("pusht-clear-standard", 5, 1)
    assert result.cut_from_heldout == result.copies_in_training == 1 and result.cut_from_training == 0
    assert [check.flagged for check in result.checks() if check.name == "Held-out split"] == [True]
    with pytest.raises(ValueError, match="unknown protocol 'hard'"):
        PushT(protocol="hard")


def test_replays_of_one_demonstration_are_copies(six):
    copies = pusht.training_data().copies
    assert len(set(copies[:3])) == len(set(copies[3:])) == 1 and copies[0] != copies[3]


def test_other_replays_of_its_demonstration_hold_the_solution_of_every_task(six):
    """So hiding the episode that a task was cut from hides the other replays too."""
    bench = PushT(0)
    assert recorded_solutions(bench, skip_source=True).sum() == 0
    bench.recording = replace(bench.recording, copies=None)
    assert recorded_solutions(bench, skip_source=True).sum() == 50


def test_audit(six):
    result = audit(partial(PushT, tasks=10), seeds=[0])
    assert result.name == "pusht" and result.cut_from_training == result.recorded == 10
    assert result.solved["best possible"] == result.solved["lookup (state)"] == 10
    assert result.solved["lookup (state, own episode and copies hidden)"] == result.recorded_elsewhere == 0
    assert list(result.solved) == [
        "do nothing",
        "random actions",
        "straight to the goal",
        "lookup (state)",
        "lookup (state, own episode and copies hidden)",
        "best possible",
    ]


def test_other_goals_and_budgets(six):
    ((name, make),) = find("pusht-50-100").items()
    bench = make(0)
    assert (bench.name, bench.budget) == (name, 100)
    np.testing.assert_array_equal(bench.target, pusht.episodes()[1][bench.source, bench.frame + 50])
    with pytest.raises(ValueError, match="longest episode has 131 frames"):
        PushT(offset=131)


def test_download(forget, monkeypatch, tmp_path, capsys):
    """With a stand-in for Hugging Face that has the six episodes, in two pieces."""
    arrow = pytest.importorskip("pyarrow")
    with np.load(SIX_EPISODES) as data:
        published = dict(data)
    columns = {
        "episode_idx": np.repeat(np.arange(6), published["lengths"]),
        "step_idx": np.concatenate([np.arange(length) for length in published["lengths"]]),
        "action": published["action"],
        "state": published["state"],
    }

    def column(x):
        pieces = [x[:300], x[300:]]
        if x.ndim == 1:
            return arrow.chunked_array(pieces)
        return arrow.chunked_array([arrow.FixedSizeListArray.from_arrays(p.ravel(), p.shape[1]) for p in pieces])

    def hugging_face(table):
        dataset = SimpleNamespace(to_table=lambda columns: arrow.table({name: column(table[name]) for name in columns}))
        monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda source, version: dataset))

    hugging_face(columns)
    monkeypatch.setattr(pusht, "DATA", tmp_path / "new" / "pusht.npz")
    actions, states, lengths = pusht.episodes()
    frames = np.arange(actions.shape[1]) < lengths[:, None]
    np.testing.assert_array_equal(lengths, published["lengths"])
    np.testing.assert_array_equal(actions[frames], published["action"])
    np.testing.assert_array_equal(states[frames], published["state"])
    np.testing.assert_array_equal(states[~frames], 0)
    assert "100 MB" in capsys.readouterr().err
    assert [file.name for file in pusht.DATA.parent.iterdir()] == ["pusht.npz"]
    monkeypatch.delitem(sys.modules, "lance")
    pusht.episodes.cache_clear()
    np.testing.assert_array_equal(pusht.episodes()[1], states)  # This time from the file.

    hugging_face({**columns, "step_idx": columns["step_idx"][::-1]})
    pusht.DATA.unlink()
    pusht.episodes.cache_clear()
    with pytest.raises(ValueError, match="does not list the frames of each episode in order"):
        pusht.episodes()
    assert not pusht.DATA.exists()


@pytest.mark.slow
def test_each_demonstration_is_replayed_101_times(everything):
    """As PushT-Pro found: 18,685 episodes start from only 185 states. The replays of each come one after another."""
    copies = pusht.training_data().copies
    np.testing.assert_array_equal(np.bincount(copies), np.full(185, 101))
    assert (np.diff(copies) != 0).sum() == 184


@pytest.mark.slow
def test_recorded_actions_give_back_almost_every_episode(everything):
    """Every 20th episode, played from its start. The others stray from the recording by less than 20 pixels."""
    _, states, lengths = pusht.episodes()
    episodes = range(0, len(lengths), 20)
    gaps = np.array([np.abs(replay(e) - states[e, : lengths[e]])[:, :5].max() for e in episodes])
    if ORIGINAL_PHYSICS:
        assert (gaps < 1e-3).sum() == 929 and gaps.max() < 20
    else:
        assert (gaps < 1e-3).sum() > 900


@pytest.mark.slow
def test_lewm_does_better_than_other_demonstrations(everything):
    """On LeWM's 50 tasks, its released model solves 45 (https://github.com/lucas-maes/le-wm/issues/80) or 49 (in
    issue 62). PushT-Pro's lookup plays whole recorded segments, and solves 25 without the 101 replays of the task's
    demonstration."""
    bench = PushT(42)
    policies = [Rest(), Random(np.random.default_rng([42, 1])), Straight(), Lookup(seed=42)]
    policies += [Lookup(skip_source=True, seed=42), Best()]
    solved = [rollout(bench, policy).sum() for policy in policies]
    np.testing.assert_allclose(solved, (0, 0, 15, 50, 35, 50), rtol=0, atol=0 if ORIGINAL_PHYSICS else 2)
    assert stats.fisher(45, 50, solved[4], 50) < 0.05


@pytest.mark.slow
def test_a_third_of_the_tasks_take_no_pushing(everything):
    """On the 1,000 tasks of the report. The block starts in place, or the agent has to push it there."""
    counts, moves, turns = {"tasks": 0, "rest": 0, "straight": 0}, [], []
    for seed in range(1000, 21000, 1000):
        bench = PushT(seed)
        way = bench.target - bench.start
        move, turn = np.linalg.norm(way[:, 2:4], axis=1), np.abs(way[:, 4])
        turn = np.degrees(np.minimum(turn, 2 * np.pi - turn))
        moves.append(move), turns.append(turn)
        kinds = np.stack([(move < 20) & (turn < 20), (move >= 20) | (turn >= 20)])
        counts["tasks"] += kinds.sum(1)
        for name, policy in (("rest", Rest()), ("straight", Straight())):
            counts[name] += (kinds & rollout(bench, policy)).sum(1)
    assert counts["tasks"].tolist() == [340, 660]
    assert np.median(moves) == pytest.approx(24.8, abs=0.05) and np.median(turns) == pytest.approx(11.1, abs=0.05)
    np.testing.assert_allclose(counts["rest"], (3, 0), rtol=0, atol=0 if ORIGINAL_PHYSICS else 2)
    np.testing.assert_allclose(counts["straight"], (195, 180), rtol=0, atol=0 if ORIGINAL_PHYSICS else 5)
