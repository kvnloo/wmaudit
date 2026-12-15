"""The auditor on benchmarks where the right answer is known: hand-made recordings and locks with planted flaws."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import cache, partial

import numpy as np
import pytest

from wmaudit import Benchmark, Lookup, PlanningLookup, Random, Recording, Rest, View, audit, recorded_solutions, rollout
from wmaudit.benchmarks.locks import Locks
from wmaudit.policies import Distance, batches, keys, sliding_min

BOTH = pytest.mark.parametrize("lookup", [Lookup, PlanningLookup])


class Line(Benchmark):
    """One task on the number line: walk from `start` to `goal` in whole steps. Cells are 2 tolerances apart."""

    name = "line"

    def __init__(self, start, goal, episodes, budget=10, source=-1):
        """`episodes` are lists of visited positions; the actions are the differences between them."""
        longest = max(map(len, episodes))
        # Padding looks like the goal, so using it by mistake would show.
        padded = np.array([list(e) + [goal] * (longest - len(e)) for e in episodes], float)
        actions = np.diff(padded, axis=1, append=padded[:, -1:])[..., None]
        frames = 2 * padded[..., None]
        self.recording = Recording(actions, np.array([len(e) for e in episodes]), {"state": View(frames, frames)})
        self.start, self.target, self.budget, self.source = start, goal, budget, np.array([source])

    def reset(self):
        self.position, self.path = np.array([float(self.start)]), [self.start]

    def state(self, view):
        return 2 * self.position[:, None]

    def goal(self, view):
        return np.array([[2.0 * self.target]])

    def success(self):
        return self.position == self.target

    def step(self, actions, active):
        assert active.all()  # A solved task must not be moved.
        self.position = self.position + actions[:, 0]
        self.path.append(int(self.position[0]))

    def random_actions(self, rng):
        return rng.choice([-1.0, 1.0], (1, 1))


def plans_nothing(line, **options):
    """Whether a lookup that plans finds nothing to go by, so that it walks like the random policy, whatever the seed.

    One seed is not enough: the random walk of seed 0 goes straight to the goal."""
    walks = []
    for seed in range(5):
        for policy in (PlanningLookup(seed=seed, **options), Random(np.random.default_rng([seed, 1]))):
            rollout(line, policy)
            walks.append(line.path)
    return walks[::2] == walks[1::2]


@BOTH
def test_lookup_takes_the_shortest_recorded_way(lookup):
    line = Line(0, 3, [[0, -1, 0, 1, 2, 3], [5, 0, 1, 2, 3, 4], [3, 2, 1, 0]])
    assert rollout(line, lookup()).all()
    assert line.path == [0, 1, 2, 3]
    assert recorded_solutions(line).all()


def test_planning_joins_pieces_of_episodes():
    line = Line(0, 4, [[9, 0, 1, 2], [2, 3, 2], [8, 3, 4]], budget=4)
    assert rollout(line, PlanningLookup()).all()
    assert line.path == [0, 1, 2, 3, 4]
    assert not recorded_solutions(line).any()


def test_planning_takes_the_surest_way_that_the_budget_allows():
    """A jump from 0 to 3 succeeded in one recording and failed in another. Single steps never failed."""
    for budget, path in ((3, [0, 1, 2, 3]), (2, [0, 3])):
        line = Line(0, 3, [[0, 3], [0, 9], [0, 1, 2, 3]], budget)
        line.recording.actions[1, 0] = 3
        assert rollout(line, PlanningLookup()).all()
        assert line.path == path


def test_planning_acts_at_random_where_nothing_was_recorded():
    assert plans_nothing(Line(0, 3, [[0, 1, 2]]))  # The goal.
    assert plans_nothing(Line(0, 3, [[8, 9, 3]]))  # The start, and every place near it.
    line = Line(0, 3, [[1, 2, 3], [-1, 1]])  # The start only. One step in any direction leads back to the recording.
    assert rollout(line, PlanningLookup()).all()
    assert line.path in ([0, 1, 2, 3], [0, -1, 1, 2, 3])


def test_planning_is_for_discrete_worlds_only():
    line = Line(0, 3, [[0, 1, 2, 3]])
    assert "lookup with planning (state)" not in audit(lambda seed: line, [0]).solved
    line.discrete = True
    assert audit(lambda seed: line, [0]).solved["lookup with planning (state)"] == 1


def test_segments_do_not_cross_episodes_or_enter_padding():
    # 0 ends one episode and 3 starts the next; the first episode is padded with copies of the goal.
    line = Line(0, 3, [[-2, -1, 0], [3, 4, 5, 6, 7]])
    assert not recorded_solutions(line).any()
    assert plans_nothing(line)


def test_only_padding_may_be_nan():
    line = Line(0, 3, [[9, 8], [0, 1, 2, 3]])
    recording, frames = line.recording, line.recording.views["state"].states
    frames[recording.padding] = np.nan
    assert recorded_solutions(line).all() and rollout(line, Lookup()).all() and rollout(line, PlanningLookup()).all()
    frames[1, 2] = np.nan
    with pytest.raises(ValueError, match="'state' has frames with NaN"):
        Recording(recording.actions, recording.lengths, recording.views)


def test_recorded_solution_must_fit_in_the_budget():
    walk = [[0, 1, 2, 3, 4]]
    assert recorded_solutions(Line(0, 4, walk, budget=4)).all()
    assert not recorded_solutions(Line(0, 4, walk, budget=3)).any()
    assert not rollout(Line(0, 4, walk, budget=3), Lookup()).any()
    assert rollout(Line(0, 4, walk, budget=4), PlanningLookup()).all()
    assert plans_nothing(Line(0, 4, walk, budget=3))


def test_near_is_not_a_match():
    assert not recorded_solutions(Line(0, 3, [[1, 2, 3]])).any()  # Starts one cell off.
    assert not recorded_solutions(Line(0, 3, [[0, 1, 2]])).any()  # Stops one cell short.


def test_skip_source_hides_only_the_own_episode():
    walk = [0, 1, 2]
    alone = Line(0, 2, [walk, [9, 8]], source=0)
    assert not recorded_solutions(alone, skip_source=True).any() and plans_nothing(alone, skip_source=True)
    for line in (Line(0, 2, [walk, [9, 8], walk], source=0), Line(0, 2, [walk, [9, 8]], source=1)):
        assert recorded_solutions(line, skip_source=True).all()
        assert rollout(line, PlanningLookup(skip_source=True)).all()


def test_skip_source_hides_the_copies_of_the_own_episode_too():
    walk = [0, 1, 2]
    line = Line(0, 2, [walk, [9, 8], walk], source=0)
    line.recording = replace(line.recording, copies=np.array([5, 7, 5]))  # The last episode is a copy of the first.
    assert recorded_solutions(line).all()
    assert not recorded_solutions(line, skip_source=True).any()
    assert not rollout(line, Lookup(skip_source=True)).any()
    assert rollout(line, PlanningLookup()).all() and plans_nothing(line, skip_source=True)
    np.testing.assert_array_equal(line.recording.first(2).copies, [5, 7])
    with pytest.raises(ValueError, match="copies needs one entry per episode"):
        replace(line.recording, copies=np.array([5, 7]))
    result = audit(lambda seed: line, [0])
    assert result.solved["lookup (state, own episode and copies hidden)"] == result.recorded_elsewhere == 0
    assert (
        "Without their own episode and its copies, 0.0% still"
        in {c.name: c.text for c in result.checks()}["Tasks cut from training"]
    )


def test_heldout_episodes_are_not_training_data():
    walk = [0, 1, 2]
    line = Line(0, 2, [walk, [9, 8]], source=0)
    line.recording = replace(line.recording, heldout=np.array([True, False]))
    assert not recorded_solutions(line).any()
    assert not rollout(line, Lookup()).any()
    assert plans_nothing(line)
    result = audit(lambda seed: line, [0])
    assert (result.episodes, result.frames, result.heldout) == (1, 2, 1)
    assert (result.cut_from_training, result.cut_from_heldout, result.copies_in_training) == (0, 1, 0)
    assert "lookup (state, own episode hidden)" not in result.solved  # Hiding it would change nothing.
    with pytest.raises(ValueError, match="heldout needs one entry per episode"):
        replace(line.recording, heldout=np.array([True, True]))


def test_less_data_means_fewer_training_episodes():
    line = Line(0, 2, [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    recording = replace(line.recording, heldout=np.array([True, False, True, False, False]))
    np.testing.assert_array_equal(recording.first(2).heldout, [True, False, True, False])
    np.testing.assert_array_equal(recording.first(1).lengths, [2, 2])
    assert len(line.recording.first(2).lengths) == 2


def test_solved_at_the_start_counts_and_takes_no_step():
    line = Line(3, 3, [[0, 1]])
    assert rollout(line, Random(np.random.default_rng(0))).all()
    assert line.path == [3]


def test_a_start_at_the_goal_may_not_count():
    line = Line(3, 3, [[0, 1]])
    line.start_counts = False
    assert rollout(line, Random(np.random.default_rng(0))).all()
    assert len(line.path) > 2 and line.path[-1] == 3  # It had to leave the goal and come back.
    line.budget = 1
    assert not rollout(line, Random(np.random.default_rng(0))).any()
    line = Line(3, 3, [[3, 4, 3]], budget=2)
    line.start_counts = False
    assert rollout(line, PlanningLookup()).all()
    assert line.path == [3, 4, 3]


@BOTH
def test_ties_are_broken_at_random(lookup):
    line = Line(0, 2, [[0, 1, 2], [0, -1, 2]])  # Both episodes take two steps, but the second starts to the left.
    left = 0
    for seed in range(200):
        assert rollout(line, lookup(seed=seed)).all()
        left += line.path == [0, -1, 2]
    assert 70 < left < 130


def test_sliding_min_matches_brute_force():
    x = np.random.default_rng(0).random((2, 3, 17))
    for width in (1, 2, 5, 16, 17, 40):
        expected = np.stack([x[..., i : i + width].min(-1) for i in range(17)], -1)
        np.testing.assert_array_equal(sliding_min(x, width), expected)


def test_batches_keep_every_task_and_are_never_empty():
    for tasks, frames in ((5, 10), (5, 90), (5, 10_000), (1, 10_000)):
        split = batches(np.arange(tasks), frames, pairs=200)
        np.testing.assert_array_equal(np.concatenate(split), np.arange(tasks))
        assert all(len(batch) == 1 or 0 < len(batch) * frames <= 200 for batch in split)


def test_distance_matches_the_definition():
    rng = np.random.default_rng(0)
    frames, queries = rng.random((4, 5, 3)), rng.random((6, 3))
    expected = np.linalg.norm(queries[:, None, None] - frames, axis=-1)
    np.testing.assert_allclose(Distance(frames, np.zeros(frames.shape[:2], bool))(queries), expected, atol=1e-7)


def test_identical_frames_are_zero_apart():
    """In float32, rounding errors used to put them up to 0.004 apart, which decided some ties."""
    frames = np.random.default_rng(0).random((20, 50, 243), np.float32)
    for episodes in (np.arange(20), np.array([7])):
        distance = Distance(frames, np.zeros(frames.shape[:2], bool))(frames[episodes, 0])
        same = np.zeros(distance.shape, bool)
        same[np.arange(len(episodes)), episodes, 0] = True
        np.testing.assert_array_equal(distance == 0, same)


def test_identical_frames_have_the_same_key():
    """In the precision of the recording, and whatever the sign of a zero."""
    recorded = np.array([[0.1, 0], [0.1, 1]], np.float32)
    assert keys(np.array([[0.1, -0.0], [0.1, 1]]), np.float32) == keys(recorded, np.float32)
    assert len(set(keys(recorded, np.float32))) == 2


RUNS = range(20)
ALWAYS = {"Number of tasks"}  # 100 locks are too few to see a 10-point difference.
KINDS = ("lookup", "lookup with planning")


def flags(result):
    return {check.name for check in result.checks() if check.flagged}


def test_clean_locks_raise_no_flag():
    result = audit(partial(Locks, tasks=500), RUNS)
    assert flags(result) == set()
    assert result.recorded == 0 and result.ceiling == 1
    assert result.rate("random actions") == pytest.approx(1e-3, abs=1e-3)
    assert result.rate("lookup (state)") == pytest.approx(1e-3, abs=1e-3)


def test_leaked_tasks():
    result = audit(partial(Locks, leaked=0.3), RUNS)
    assert flags(result) == ALWAYS | {"Recorded solutions", "Tasks cut from training"}
    assert result.cut_from_training == result.recorded == 0.3 * result.total
    assert result.recorded_elsewhere == 0
    for kind in KINDS:
        assert result.rate(f"{kind} (state)") == pytest.approx(0.3, abs=0.005)
        assert result.rate(f"{kind} (state, own episode hidden)") == pytest.approx(0, abs=0.005)


def test_solutions_recorded_in_other_episodes():
    result = audit(partial(Locks, recorded=0.8), RUNS)
    assert flags(result) == ALWAYS | {"Recorded solutions", "Lookup"}
    assert result.recorded == result.recorded_elsewhere == 0.8 * result.total
    for kind in KINDS:
        assert result.rate(f"{kind} (state)") == pytest.approx(0.8, abs=0.005)


def test_solutions_recorded_in_pieces():
    """No episode opens these locks, so there is nothing to copy. Planning on all the recorded moves opens each one."""
    result = audit(partial(Locks, pieces=0.8, digits=10**6), RUNS)  # With so many digits, luck opens none.
    assert flags(result) == ALWAYS | {"Lookup"}
    assert result.recorded == result.solved["lookup (state)"] == 0
    assert result.solved["lookup with planning (state)"] == 0.8 * result.total
    assert {c.name: c.text for c in result.checks()}["Lookup"] == (
        "Copying recorded actions solves 0.0% (state). Planning on the recorded moves solves 80.0% (state). "
        "Memory and planning can explain a score up to that."
    )


def test_heldout_tasks():
    result = audit(partial(Locks, heldout=0.3), RUNS)
    assert flags(result) == ALWAYS
    assert result.cut_from_heldout == 0.3 * result.total
    assert result.recorded == result.cut_from_training == result.copies_in_training == 0
    assert (result.heldout, result.episodes) == (30, 100)
    for kind in KINDS:
        assert result.rate(f"{kind} (state)") == pytest.approx(0, abs=0.005)
    assert "lookup (state, own episode hidden)" not in result.solved
    text = {c.name: c.text for c in result.checks()}["Held-out split"]
    assert text == "30.0% of tasks were cut from the 30 held-out episodes, which have no copies in training."


def test_heldout_tasks_with_copies_in_training():
    result = audit(partial(Locks, copied=0.3), RUNS)
    assert flags(result) == ALWAYS | {"Recorded solutions", "Held-out split"}
    assert result.cut_from_heldout == result.copies_in_training == result.recorded == 0.3 * result.total
    assert result.recorded_elsewhere == result.cut_from_training == 0
    assert (result.heldout, result.episodes) == (30, 130)
    for kind in KINDS:
        assert result.rate(f"{kind} (state)") == pytest.approx(0.3, abs=0.005)
        assert result.rate(f"{kind} (state, own episode and copies hidden)") == pytest.approx(0, abs=0.005)
    assert {c.name: c.text for c in result.checks()}["Held-out split"] == (
        "30.0% of tasks were cut from the 30 held-out episodes, but 30.0% have copies of their episode in training. "
        "Without their own episode and its copies, 0.0% still have a recorded solution."
    )


def test_outcomes_of_each_task():
    result = audit(partial(Locks, recorded=0.5), [3, 4])
    assert result.seeds == [3, 4]
    lookup = np.array([c == "1" for c in result.outcomes["lookup (state)"]])
    kinds = np.concatenate([Locks(seed, recorded=0.5).kind for seed in (3, 4)])
    np.testing.assert_array_equal(lookup, kinds == "recorded")
    assert all(len(outcomes) == result.total for outcomes in result.outcomes.values())


def test_tasks_that_start_solved():
    result = audit(partial(Locks, open=0.1), RUNS)
    assert flags(result) == ALWAYS | {"Solved at the start", "Floor"}
    assert result.solved_at_start == result.solved["do nothing"] == 0.1 * result.total


def test_tasks_that_cannot_be_solved():
    result = audit(partial(Locks, broken=0.2), RUNS)
    assert flags(result) == ALWAYS | {"Ceiling"}
    assert result.ceiling == 0.8
    assert result.covered(0.8) == 1


def test_tasks_that_take_no_planning():
    result = audit(partial(Locks, plain=0.6), RUNS)
    assert flags(result) == ALWAYS | {"Straight line"}
    assert result.rate("straight to the goal") == pytest.approx(0.6, abs=0.005)


def test_tasks_that_chance_can_solve():
    result = audit(partial(Locks, notches=1, digits=4), RUNS)
    assert "Floor" in flags(result)
    assert result.floor == pytest.approx(0.25, abs=0.03)


def test_many_tasks_do_not_round_away_matches():
    # In float32, features this large used to hide 3 of 4 recorded solutions from the lookup.
    result = audit(partial(Locks, tasks=1000, leaked=0.3), range(2))
    assert result.recorded == 0.3 * result.total
    assert result.rate("lookup (state)") == pytest.approx(0.3, abs=0.005)


def test_lookup_with_less_data():
    """The recordings of the tasks come first, so the first n episodes open n locks."""
    result = audit(partial(Locks, recorded=0.5, notches=8), range(2), sizes=[10, 30])
    assert result.by_size == {n: {f"{kind} (state)": n / 100 * result.total for kind in KINDS} for n in (10, 30)}
    assert result.rate("lookup (state)") == 0.5


def test_own_policies_are_scored_on_the_same_tasks():
    class Halves(Rest):
        """Opens every second lock."""

        def act(self, bench, active, steps_left):
            return np.where(np.arange(len(active))[:, None] % 2, bench.best_actions(steps_left), bench.rest_actions())

    assert audit(Locks, RUNS, {"half": Halves()}).rate("half") == 0.5


def test_lookup_matches_brute_force():
    """Score every segment of small random recordings one by one, and compare with the choice of the policy."""
    rng = np.random.default_rng(0)

    class Fixed:
        """A frozen benchmark: random recording, states and goals."""

        def __init__(self):
            episodes, frames, tasks = 6, 9, 4
            states, goals = rng.random((episodes, frames, 3)), rng.random((episodes, frames, 2))
            labels = np.arange(episodes * frames, dtype=float).reshape(episodes, frames, 1)  # Names the copied frame.
            self.recording = Recording(labels, rng.integers(1, frames + 1, episodes), {"state": View(states, goals)})
            self.states, self.goals = rng.random((tasks, 3)), rng.random((tasks, 2))
            self.source = rng.integers(-1, episodes, tasks)

        def state(self, view):
            return self.states

        def goal(self, view):
            return self.goals

    for trial in range(200):
        bench, steps_left, skip = Fixed(), int(rng.integers(1, 12)), bool(trial % 2)
        view, expected = bench.recording.views["state"], []
        for state, goal, source in zip(bench.states, bench.goals, bench.source):
            segments = []
            for e, length in enumerate(bench.recording.lengths):
                for t in range(length):
                    for end in range(t + 1, min(length, t + steps_left + 1)):
                        if not (skip and e == source):
                            near = np.linalg.norm(view.states[e, t] - state) + np.linalg.norm(view.goals[e, end] - goal)
                            segments.append((near + 0.01 * (end - t), e, t))
            expected.append([9 * e + t for cost, e, t in segments if cost <= min(segments)[0] + 0.002])
        policy = Lookup(skip_source=skip)
        policy.FRAMES = int(rng.choice([1, 18, 2**16]))  # Begin with 1 episode, 2 episodes or all of them.
        policy.start(bench)
        active = np.array([True, True, False, True])
        chosen = policy.act(bench, active, steps_left)[:, 0]
        assert all(chosen[task] in expected[task] for task in np.flatnonzero(active))


def exact_choices(moves, goal):
    """A function that gives the best actions in a state with some steps left: those with the highest chance to arrive,
    and of these the ones that arrive soonest. It tries every way to go, and counts in fractions.

    `moves` has a Counter of the places that each action led to, for every state and action.
    """

    @cache
    def worth(state, action, left):
        """The chance to arrive after an action, and the mean number of steps left then (0 if it does not arrive)."""
        after = moves[state, action]
        return tuple(sum(Fraction(n, after.total()) * value(s, left - 1)[i] for s, n in after.items()) for i in (0, 1))

    @cache
    def value(state, left):
        if state == goal:
            return 1, left
        return max((worth(*move, left) for move in moves if move[0] == state and left), default=(0, 0))

    def best(state, left):
        worths = {action: worth(s, action, left) for s, action in moves if s == state}
        return [action for action in worths if worths[action] == max(worths.values()) > (0, 0)]

    return best


def test_planning_matches_an_exact_solution():
    """On small random recordings, in which the same action can lead to several places."""
    rng, budget, at_random = np.random.default_rng(0), 6, 9

    class Fixed:
        """A frozen benchmark: a random recording, and a task in each of its five states. Some goals are not in it."""

        def __init__(self):
            frames, actions = rng.integers(0, 5, (8, 7, 1)), rng.integers(0, 3, (8, 7, 1))
            copies, heldout = rng.integers(0, 6, 8), np.append(False, rng.random(7) < 0.2)
            views = {"state": View(frames, frames)}
            self.recording = Recording(actions, rng.integers(2, 8, 8), views, copies, heldout)
            self.goals, self.source, self.budget = rng.integers(0, 6, 5), rng.integers(-1, 8, 5), budget

        def state(self, view):
            return np.arange(5)[:, None]

        def goal(self, view):
            return self.goals[:, None]

        def random_actions(self, rng):
            return np.full((5, 1), at_random)

    for trial in range(100):
        bench, policy = Fixed(), PlanningLookup(skip_source=bool(trial % 2))
        policy.start(bench)
        chosen = {left: policy.act(bench, np.ones(5, bool), left)[:, 0] for left in range(1, budget + 1)}
        recording, frames = bench.recording, bench.recording.views["state"].states[..., 0]
        for task, source in enumerate(bench.source):
            own = (recording.copies == recording.copies[source]) & (source >= 0) & policy.skip_source
            moves = {}
            for e in np.flatnonzero(~recording.heldout & ~own):
                for t in range(recording.lengths[e] - 1):
                    moves.setdefault((frames[e, t], recording.actions[e, t, 0]), Counter())[frames[e, t + 1]] += 1
            best = exact_choices(moves, bench.goals[task])
            for left in chosen:
                assert chosen[left][task] in (best(task, left) or [at_random])
