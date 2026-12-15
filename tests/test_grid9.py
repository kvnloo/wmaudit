"""The Grid9 adapter against CleanJepa's own code and published numbers."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cleanjepa")

from cleanjepa.worlds import Grid9World, RandomPolicy  # noqa: E402
from cleanjepa.worlds.grid9 import to_discrete  # noqa: E402

from wmaudit import Best, Lookup, PlanningLookup, Random, rollout  # noqa: E402
from wmaudit.benchmarks import GRID9, GRID9_FAR, find  # noqa: E402
from wmaudit.benchmarks.grid9 import CELLS, Grid9, dynamics, thumbnails, training_data  # noqa: E402
from wmaudit.policies import number  # noqa: E402

PUBLISHED_RANDOM = {"l0": 20, "l1": 16, "l2": 16, "l3": 8, "l4": 6, "l5": 34}
GRID = torch.tensor([9, 1])


@pytest.mark.parametrize("level", GRID9)
def test_random_baseline_of_the_published_results(level):
    """Same tasks, same dynamics and same success rule as the published scores, through both rollout loops."""
    bench = Grid9(level)
    generator = torch.Generator().manual_seed(2)  # The seed that CleanJepa's eval_plan.py uses.
    theirs = bench.tasks.rollout(RandomPolicy(bench.tasks, generator), bench.budget)["success"].numpy()
    assert 100 * theirs.mean() == pytest.approx(PUBLISHED_RANDOM[level])

    class Same(Random):
        def act(self, bench, active, steps_left):
            return bench.tasks.random_actions(self.rng).numpy()

    ours = rollout(bench, Same(torch.Generator().manual_seed(2)))
    np.testing.assert_array_equal(ours, theirs)


def every_state(level, **probabilities):
    """CleanJepa's world with one copy for every joint state and move, and the matching indices."""
    target, _ = dynamics(level)
    free = Grid9World(level, 1).walls.flatten().logical_not().numpy()
    states = np.flatnonzero(free[target])
    if level == "l3":
        states = states[states // CELLS != states % CELLS]  # The agent is never on the block.
    state, move = (x.ravel() for x in np.meshgrid(states, np.arange(5), indexing="ij"))
    world = Grid9World(level, len(state), **probabilities)
    cell = lambda index: torch.stack([torch.from_numpy(index) // 9, torch.from_numpy(index) % 9], 1)  # noqa: E731
    if level == "l3":
        world.agent, world.block = cell(state // CELLS), cell(state % CELLS)
    elif level == "l5":
        world.agent, world.wind = cell(state // 4), torch.from_numpy(state % 4 + 1)
    else:
        world.agent = cell(state)
    return world, state, move


def index(level, world):
    agent = world.agent @ GRID
    if level == "l3":
        return (agent * CELLS + world.block @ GRID).numpy()
    return (agent * 4 + world.wind - 1 if level == "l5" else agent).numpy()


@pytest.mark.parametrize("level", GRID9)
def test_rules_match_cleanjepa_in_every_state(level):
    _, outcomes = dynamics(level)
    assert sum(p for p, _ in outcomes) == 1
    for happens, (_, after) in enumerate(outcomes):  # Outcome 0 is the plain move, outcome 1 the slip or the gust.
        world, state, move = every_state(level, slip_prob=happens, wind_prob=happens)
        world.step(torch.from_numpy(move))
        np.testing.assert_array_equal(index(level, world), after[state, move])


@pytest.mark.parametrize("level", GRID9)
def test_training_data_obeys_the_rules(level):
    """Every recorded transition is a possible outcome, and slips and gusts are as frequent as they should be."""
    recording = training_data(level)
    move = to_discrete(torch.from_numpy(recording.actions[:, :-1])).numpy()
    position = (recording.views["state"].states / 2).astype(int)
    agent = position[..., 0] * 9 + position[..., 1]
    if level == "l5":  # The wind is hidden from the view: some wind must explain each episode.
        _, outcomes = dynamics(level)
        fits = [
            np.any([after[agent[:, :-1] * 4 + wind, move] // 4 == agent[:, 1:] for _, after in outcomes], 0).all(1)
            for wind in range(4)
        ]
        assert np.any(fits, 0).all()
        return
    state = agent * CELLS + position[..., 2] * 9 + position[..., 3] if level == "l3" else agent
    _, outcomes = dynamics(level)
    possible = [after[state[:, :-1], move] == state[:, 1:] for _, after in outcomes]
    assert np.any(possible, 0).all()
    if level == "l4":
        differs = outcomes[0][1][state[:, :-1], move] != outcomes[1][1][state[:, :-1], move]
        assert possible[1][differs].mean() == pytest.approx(0.5, abs=0.01)


def test_training_data_matches_the_dataset_card():
    """Two figures that the card of grid9-l3-push gives: moved blocks per transition, and episodes with a push."""
    block = training_data("l3").views["state"].states[..., 2:]
    pushed = (np.diff(block, axis=1) != 0).any(-1)
    assert 100 * pushed.mean() == pytest.approx(6.5, abs=0.05)
    assert 100 * pushed.any(1).mean() == pytest.approx(91, abs=0.5)


@pytest.mark.parametrize("level", ["l0", "l1", "l3", "l4", "l5"])
def test_live_and_recorded_frames_look_the_same(level):
    """The same state has the same pixel features in the data as in the tasks (L2 has random distractors)."""
    views = training_data(level).views
    state, pixels = views["state"].states[:20].reshape(-1, views["state"].states.shape[-1]), views["pixels"].states[:20]
    world = Grid9World(level, len(state))
    position = torch.from_numpy(state / 2).long()
    world.agent = position[:, :2]
    if level == "l3":
        world.block = position[:, 2:]
    live = thumbnails(world.render().permute(0, 2, 3, 1).numpy())
    np.testing.assert_allclose(live, pixels.reshape(len(state), -1), atol=1e-5)


def test_neighbouring_frames_are_two_tolerances_apart():
    world = Grid9World("l0", 2)
    world.agent = torch.tensor([[2, 2], [3, 2]])
    frames = thumbnails(world.render().permute(0, 2, 3, 1).numpy())
    assert np.linalg.norm(frames[0] - frames[1]) == pytest.approx(2, abs=1e-5)


@pytest.mark.parametrize("level", GRID9)
def test_rollouts_agree_with_the_exact_solution(level):
    benches = [Grid9(level, seed=1000 * run, tasks=2000) for run in (1, 2)]
    for policy, best in ((Best(), True), (Random(np.random.default_rng(0)), False)):
        simulated = np.concatenate([rollout(bench, policy) for bench in benches])
        exact = np.concatenate([bench.exact(best) for bench in benches])
        error = np.sqrt((exact * (1 - exact)).sum()) / len(exact)  # Standard error of the simulated rate.
        assert abs(simulated.mean() - exact.mean()) <= 4 * error + 1e-6


@pytest.mark.parametrize("level", ["l0", "l1", "l4", "l5"])
def test_pixels_are_as_good_as_the_state_where_they_show_all_of_it(level):
    bench = Grid9(level)
    np.testing.assert_array_equal(rollout(bench, Lookup("pixels")), rollout(bench, Lookup("state")))


@pytest.mark.parametrize(
    "level, different", [("l0", 81), ("l1", 65), ("l2", 60_000), ("l3", 4_581), ("l4", 81), ("l5", 81)]
)
def test_frames_repeat_on_every_level_but_l2(level, different):
    """One frame for each free cell, or for each pair of cells where L3 was seen. L2 has random distractors."""
    frames = training_data(level).views["pixels"].states
    assert len(number(frames, np.ones(frames.shape[:2], bool))[1]) == different


@pytest.mark.parametrize("level, cells", [("l0", 81), ("l1", 65), ("l2", 65), ("l4", 81)])
def test_every_move_is_recorded_from_every_cell(level, cells):
    """On the levels with distant goals, so there the recorded moves show all the rules."""
    recording = training_data(level)
    moves = np.concatenate([recording.views["state"].states, recording.actions], -1)[:, :-1]
    different, count = np.unique(moves.reshape(-1, 4), axis=0, return_counts=True)
    assert len(different) == 5 * cells
    assert count.min() > 100


@pytest.mark.parametrize("level, view", [("l0", "state"), ("l0", "pixels"), ("l1", "pixels"), ("l2", "state")])
def test_planning_on_the_recorded_moves_solves_all_that_can_be_solved(level, view):
    """Nothing is left to chance here, and the recording has every move from every cell. So the rules say which tasks
    planning on it solves: those with a way to the goal that fits in the budget, which is cut to rule some out."""
    bench = Grid9(level, tasks=500)
    bench.budget = 6
    solvable = bench.exact(best=True) == 1
    assert 440 < solvable.sum() < 490
    np.testing.assert_array_equal(rollout(bench, PlanningLookup(view)), solvable)


def test_planning_on_the_recorded_moves_is_as_good_as_the_rules_where_moves_slip():
    """The recording has each move of L4 from each cell more than 100 times: enough to know how often it slips."""
    bench = Grid9("l4", tasks=2000)
    bench.budget = 8
    exact = bench.exact(best=True)
    error = np.sqrt((exact * (1 - exact)).sum()) / len(exact)
    assert 0.5 < exact.mean() < 0.7
    assert abs(rollout(bench, PlanningLookup("pixels")).mean() - exact.mean()) <= 4 * error


def test_planning_has_nothing_to_go_by_in_images_that_never_repeat():
    bench = Grid9("l2", seed=3)
    as_random = rollout(bench, Random(np.random.default_rng([3, 1])))
    np.testing.assert_array_equal(rollout(bench, PlanningLookup("pixels", seed=3)), as_random)


def test_distant_goals_stop_copying_but_not_planning():
    bench = Grid9("l1", seed=1000, tasks=10, far=True)
    solvable = bench.exact(best=True) == 1
    assert solvable.sum() >= 8
    np.testing.assert_array_equal(rollout(bench, PlanningLookup("pixels")), solvable)
    assert rollout(bench, Lookup("pixels")).sum() <= 3


@pytest.mark.parametrize("level", GRID9_FAR)
def test_distant_goals_are_drawn_like_cleanjepas_far(level):
    """`eval_plan.py --far`: goals 200 random moves from the start and at least 12 cells away, 16 moves on L0.

    Few tasks, because CleanJepa redraws all of them until every goal is far enough: 50 take seconds.
    """
    bench = find(f"grid9-{level}-far")[f"grid9-{level}-far"](1000, tasks=10)
    assert bench.name == f"grid9-{level}-far"
    assert bench.budget == (16 if level == "l0" else 25)
    assert bench.tasks.protocol == {"level": level, "walk": 200, "min_dist": 12}
    assert ((bench.tasks.goal_cell - bench.tasks.start.target()).abs().sum(1) >= 12).all()


def test_distant_goals_only_where_cleanjepa_defines_them():
    assert list(find("grid9-far")) == ["grid9-l0-far", "grid9-l1-far", "grid9-l2-far", "grid9-l4-far"]
    for level in ("l3", "l5"):
        with pytest.raises(ValueError, match="distant goals"):
            find(f"grid9-{level}-far")
        with pytest.raises(ValueError, match="distant goals"):
            Grid9(level, far=True)
