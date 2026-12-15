"""CLEAR-LeWM's protocols (https://github.com/DavidSunok/CLEAR-LeWM) against its lists of tasks, its random runs and its
published results. tests/clear_lewm.json holds what these tests need of them, and tests/make_clear_lewm.py makes it."""

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from wmaudit import Rest, Straight, rollout
from wmaudit.benchmarks import clear_lewm, find
from wmaudit.benchmarks.tworoom import legal
from wmaudit.policies import exposed
from wmaudit.report import Scores

HERE = Path(__file__).parent
CLEAR = json.loads((HERE / "clear_lewm.json").read_text())
PUBLISHED = json.loads((HERE.parent / "scores" / "clear-lewm-v1.json").read_text())
PACKAGES = {"pusht": "pymunk", "reacher": "mujoco", "cube": "mujoco"}  # Two-Room needs none, and no download.
ACTIONS = {"tworoom": 2, "pusht": 2, "reacher": 2, "cube": 5}  # Numbers in an action.


def cases(kind: str) -> list:
    """The (name, seed) of everything of a kind in clear_lewm.json. Only the tests of Two-Room are quick."""
    return [
        pytest.param(name, int(seed), marks=[] if name.startswith("tworoom") else pytest.mark.slow)
        for name, seeds in CLEAR[kind].items()
        for seed in seeds
    ]


class PairedRandom(Rest):
    """CLEAR-LeWM's random actions: stable-worldmodel's `RandomPolicy`, seeded like the list of tasks. It runs the 100
    tasks at once, and draws the actions of all of them at each step, in float32."""

    def __init__(self, seed: int, size: int):
        self.seed, self.size = seed, size

    def start(self, bench):
        self.rng = np.random.default_rng(self.seed)

    def act(self, bench, active, steps_left):
        return self.rng.uniform(-1, 1, (len(bench.source), self.size)).astype(np.float32)


def make(name: str, seed: int):
    """Build a benchmark by name, or skip the test if its packages or its training data are missing."""
    world = name.split("-")[0]
    if world in PACKAGES:
        pytest.importorskip(PACKAGES[world])
        if not importlib.import_module(f"wmaudit.benchmarks.{world}").DATA.exists():
            pytest.skip(f"needs the training data: run `wmaudit {world}` once")
    ((_, function),) = find(name).items()
    return function(seed)


def test_held_out_episodes_are_those_of_clear_lewm():
    """As CLEAR-LeWM's `split_episode_ids` gives them, for Push-T's 18,685 episodes and Cube's 10,000."""
    held = np.flatnonzero(clear_lewm.held_out(18_685, 42))
    assert len(held) == 3737
    assert held[:8].tolist() == [1, 6, 9, 11, 12, 18, 21, 23] and held[-3:].tolist() == [18677, 18682, 18683]
    held = np.flatnonzero(clear_lewm.held_out(10_000, 0))
    assert len(held) == 2000
    assert held[:8].tolist() == [1, 9, 14, 17, 20, 23, 24, 41] and held[-3:].tolist() == [9990, 9992, 9995]


def test_each_task_is_cut_from_another_episode():
    allowed = np.zeros((10, 6), bool)
    allowed[[1, 4, 7], 2:] = True
    source, frame = clear_lewm.draw(allowed, 0, 3)
    assert source.tolist() == [1, 4, 7] and allowed[source, frame].all()
    with pytest.raises(ValueError, match="but only 3 episodes have any"):
        clear_lewm.draw(allowed, 0, 4)


def test_goals_of_tests_that_hold_for_several_steps():
    """Each frame comes with the frames before it. The first frame of an episode stands in for those before it."""
    goals = np.arange(8.0).reshape(2, 4, 1)
    np.testing.assert_array_equal(clear_lewm.last(goals, 3)[1], [[4, 4, 4], [4, 4, 5], [4, 5, 6], [5, 6, 7]])
    np.testing.assert_array_equal(clear_lewm.last(goals, 1), goals)


def test_published_runs():
    """Every published model on CLEAR-LeWM's 300 tasks of each protocol, task by task."""
    scores = Scores(PUBLISHED["tasks"], PUBLISHED["solved"], PUBLISHED["seeds"], PUBLISHED["outcomes"])
    assert scores.seeds == [0, 1, 42] and scores.tasks == 300
    assert {name: len(models) for name, models in scores.solved.items()} == {
        "tworoom-moderate": 15,
        "tworoom-strict": 15,
        "pusht-moderate": 15,
        "pusht-strict": 15,
        "reacher-moderate": 13,  # Neither GCBC nor DINOv2 LeWM ran on Reacher.
        "reacher-strict": 13,
        "cube-moderate": 15,
        "cube-strict": 15,
    }
    older = json.loads((HERE.parent / "scores" / "reacher-strict-clear-lewm.json").read_text())
    assert scores.solved["reacher-strict"]["LeWM"] == older["solved"]["reacher-strict"]["LeWM"] == 261


@pytest.mark.parametrize("name, seed", cases("tasks"))
def test_tasks_are_the_ones_that_clear_lewm_draws(name, seed):
    """Those of its manifests: v0.9 for `moderate` and `strict`, and the older lists for the other protocols."""
    bench = make(name, seed)
    starts = " ".join(f"{episode}:{frame}" for episode, frame in zip(bench.source, bench.frame))
    assert starts == CLEAR["tasks"][name][str(seed)]


@pytest.mark.parametrize("name, seed", cases("random"))
def test_random_runs_replay_task_for_task(name, seed):
    """Replayed with the same random numbers, CLEAR-LeWM's random actions solve the tasks that they solved in its runs.
    So the tasks, their starts, the physics and the tests of success agree.

    Two-Room's agree on every task, and so do Push-T's and Reacher's. On Cube, the hand knocks the cube about at random,
    so small differences in the physics grow: CLEAR-LeWM ran MuJoCo 3.8.1, and with 4.1 here, 4 of the 600 runs end
    differently.
    """
    world = name.split("-")[0]
    solved = rollout(make(name, seed), PairedRandom(seed, ACTIONS[world]))
    published = np.array([outcome == "1" for outcome in CLEAR["random"][name][str(seed)]])
    if world == "pusht":
        pymunk = pytest.importorskip("pymunk")
        allowed = 0 if tuple(map(int, pymunk.version.split(".")[:2])) < (7, 4) else 2
    else:
        allowed = 3 if world == "cube" else 0
    assert (solved != published).sum() <= allowed


@pytest.mark.parametrize(
    "protocol, blocked, passed, detours", [("moderate", 167, 161, (6, 6)), ("strict", 173, 163, (7, 10))]
)
def test_walking_straight_in_two_room(protocol, blocked, passed, detours):
    """On more than half of the 300 tasks, the wall is in the way of the straight line. But an agent that heads straight
    for the goal slides along the wall, and nearly always into the door. Of the few tasks where it gets stuck, each
    SADL+INTACT model solves most."""
    benches = [make(f"tworoom-{protocol}", seed) for seed in PUBLISHED["seeds"]]
    wall = np.concatenate([~legal(bench.start, bench.target) for bench in benches])
    solved = np.concatenate([rollout(bench, Straight()) for bench in benches])
    assert solved[~wall].all()
    assert (wall.sum(), solved[wall].sum()) == (blocked, passed)
    models = PUBLISHED["outcomes"][f"tworoom-{protocol}"]
    better = [(np.array(list(models[name]))[~solved] == "1").sum() for name in models if "INTACT" in name]
    assert (len(better), min(better), max(better)) == (12, *detours)


@pytest.mark.parametrize("name, seed", cases("tworoom_positions"))
def test_random_runs_go_the_same_way(name, seed):
    """On Two-Room, CLEAR-LeWM's runs also list where the agent was after every step. It goes the same way here, to the
    last bit. Random actions solve few of these tasks, so the outcomes alone would say little about the wall."""

    class Watched(PairedRandom):
        def act(self, bench, active, steps_left):
            before.append(bench.position), moves.append(active)
            return super().act(bench, active, steps_left)

    bench, before, moves = make(name, seed), [], []
    rollout(bench, Watched(seed, 2))
    places, seen = np.stack([*before, bench.position], 1), np.stack([*moves, np.ones(len(bench.source), bool)], 1)
    digest = hashlib.sha256(places[seen].astype("<f4").tobytes()).hexdigest()
    assert digest == CLEAR["tworoom_positions"][name][str(seed)]


@pytest.mark.slow
def test_cube_turns_as_clear_lewm_measures_them():
    """From the start of each strict task to its goal, plainly and up to the cube's symmetries. CLEAR-LeWM reads the
    orientations from another column of its copy of the data, so the angles agree to within its rounding."""
    from wmaudit.benchmarks.cube import TURN, angle, episodes, symmetric_angle

    bench = make("cube-strict", 0)
    turns = episodes()[1][..., TURN]
    start, goal = turns[bench.source, bench.frame], turns[bench.source, bench.frame + 25]
    expected = np.array(CLEAR["cube_strict_angles"])
    np.testing.assert_allclose(angle(start, goal), expected[:, 0], rtol=0, atol=1e-5)
    np.testing.assert_allclose(symmetric_angle(start, goal), expected[:, 1], rtol=0, atol=1e-5)


@pytest.mark.slow
def test_held_out_pusht_tasks_keep_replays_in_training():
    """CLEAR-LeWM holds out episodes one by one, so it holds out no demonstration whole. Every task of `clear-standard`
    and `clear-hard` keeps 67 to 92 of the 100 other replays of its demonstration in training."""
    kept = []
    for seed in (0, 1, 42):
        bench = make("pusht-clear-hard", seed)
        copies, training = bench.recording.copies, bench.recording.training
        assert np.isin(copies, copies[training]).all()
        kept += [int((training & (copies == group)).sum()) for group in copies[bench.source]]
    assert (min(kept), max(kept)) == (67, 92)


@pytest.mark.slow
@pytest.mark.parametrize("world, episodes, copied", [("pusht", 18_685, True), ("reacher", 10_000, False)])
def test_held_out_tasks(world, episodes, copied):
    """Under `clear-standard` and `clear-hard`, every task is cut from an episode held out of training. On Push-T, other
    replays of its demonstration are training data."""
    bench = make(f"{world}-clear-standard", 42)
    held = bench.recording.heldout
    assert len(held) == episodes and held.sum() == round(episodes / 5) and held[bench.source].all()
    assert exposed(bench).all() if copied else not exposed(bench).any()
