"""Tests for Grid9MultiMazeOOD: exact 60/21 split, dynamics, BFS oracle, OOD isolation and registration."""

from __future__ import annotations

import numpy as np
import pytest

from wmaudit import Best, PlanningLookup, Random, audit, recorded_solutions, rollout
from wmaudit.benchmarks import find
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import (
    ACTION_DELTAS,
    ACTION_VECS,
    GRID_SIZE,
    L1_WALLS,
    Grid9Env,
    continuous_to_discrete_action,
)
from wmaudit.benchmarks.grid9_multimaze import (
    BUDGET,
    COLUMNS,
    EPISODES,
    FRAMES,
    HELD,
    MULTIMAZE_LEVELS,
    SPLIT_SEED,
    Grid9MultiMazeOOD,
    maze,
    maze_split,
    moves_to,
    thumbnails,
    training_data,
)


def test_maze_split_matches_etajepa_and_is_disjoint():
    held, shown = maze_split()
    assert held.shape == (HELD, 2)
    assert shown.shape == (GRID_SIZE**2 - HELD, 2)

    rng = np.random.default_rng(SPLIT_SEED)
    pairs = np.stack(np.divmod(rng.permutation(GRID_SIZE**2), GRID_SIZE), 1)
    np.testing.assert_array_equal(held, pairs[:HELD])
    np.testing.assert_array_equal(shown, pairs[HELD:])

    held_set = {tuple(row) for row in held.tolist()}
    shown_set = {tuple(row) for row in shown.tolist()}
    assert len(held_set) == 21
    assert len(shown_set) == 60
    assert held_set.isdisjoint(shown_set)
    assert len(held_set | shown_set) == 81


def test_maze_geometry_and_bfs_distances():
    assert np.array_equal(maze((1, 7)), L1_WALLS)
    assert int(maze((7, 1)).sum()) == int(L1_WALLS.sum()) == 16
    assert moves_to(maze((1, 7)), (0, 8))[0, 0] == 22.0
    assert moves_to(maze((7, 1)), (0, 8))[0, 0] == 22.0
    assert moves_to(maze((1, 7)), (0, 8))[8, 0] == 28.0
    assert moves_to(maze((1, 7)), (1, 7))[8, 0] == 26.0
    blocked = maze((1, 7))
    blocked[1, 3] = True
    assert np.isinf(moves_to(blocked, (0, 8))[0, 0])


@pytest.mark.parametrize("level", MULTIMAZE_LEVELS)
def test_training_data_uses_only_shown_mazes_and_obeys_rules(level):
    held, shown = maze_split()
    held_set = {tuple(row) for row in held.tolist()}
    shown_set = {tuple(row) for row in shown.tolist()}

    rec = training_data(level)
    assert rec.actions.shape == (EPISODES, FRAMES, 2)
    assert rec.views["state"].states.shape == (EPISODES, FRAMES, 4)
    assert rec.views["pixels"].states.shape == (EPISODES, FRAMES, 3 * GRID_SIZE**2)

    coords = np.rint(rec.views["state"].states / 2.0).astype(int)
    ep_doors = coords[:, 0, 2:4]
    # Every episode keeps constant doors drawn strictly from shown (never held).
    assert (coords[:, :, 2:4] == ep_doors[:, None, :]).all()
    seen_doors = {tuple(row) for row in ep_doors.tolist()}
    assert seen_doors.issubset(shown_set)
    assert seen_doors.isdisjoint(held_set)
    assert len(seen_doors) == 60  # With 1,000 draws over 60 mazes, all 60 appear.

    # Verify every single recorded step obeys the maze wall rules (spot-check first 100 episodes exhaustively).
    for ep in range(100):
        doors = (int(ep_doors[ep, 0]), int(ep_doors[ep, 1]))
        walls = maze(doors)
        for t in range(FRAMES - 1):
            r, c = int(coords[ep, t, 0]), int(coords[ep, t, 1])
            a = continuous_to_discrete_action(rec.actions[ep, t])
            nr, nc = r + int(ACTION_DELTAS[a, 0]), c + int(ACTION_DELTAS[a, 1])
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and not walls[nr, nc]):
                nr, nc = r, c
            assert (int(coords[ep, t + 1, 0]), int(coords[ep, t + 1, 1])) == (nr, nc)


def test_l1_live_and_recorded_pixels_match():
    rec = training_data("l1")
    coords = np.rint(rec.views["state"].states[:5, :10] / 2.0).astype(int).reshape(-1, 4)
    recorded_px = rec.views["pixels"].states[:5, :10].reshape(-1, 3 * GRID_SIZE**2)
    frames = []
    for r, c, d0, d1 in coords:
        env = Grid9Env("l1", 0)
        env.walls = maze((int(d0), int(d1)))
        env.free_cells = np.argwhere(~env.walls)
        frame, _ = env.reset(state={"agent": (int(r), int(c))})
        frames.append(frame)
    live_px = thumbnails(np.stack(frames))
    np.testing.assert_allclose(live_px, recorded_px, atol=1e-5)


@pytest.mark.parametrize("level", MULTIMAZE_LEVELS)
def test_reset_determinism_preserves_l2_distractor_stream(level):
    bench = Grid9MultiMazeOOD(level, "unseen", seed=7, tasks=10)
    rng = np.random.default_rng(99)
    action_seq = [ACTION_VECS[rng.integers(0, 5, 10)] for _ in range(5)]

    bench.reset()
    f0_a = bench.render()
    g0_a = bench.goal_frames()
    traj_a = []
    for acts in action_seq:
        bench.step(acts, np.ones(10, bool))
        traj_a.append(bench.render())

    bench.reset()
    f0_b = bench.render()
    g0_b = bench.goal_frames()
    traj_b = []
    for acts in action_seq:
        bench.step(acts, np.ones(10, bool))
        traj_b.append(bench.render())

    np.testing.assert_array_equal(f0_a, f0_b)
    np.testing.assert_array_equal(g0_a, g0_b)
    for fa, fb in zip(traj_a, traj_b):
        np.testing.assert_array_equal(fa, fb)


@pytest.mark.parametrize("level", MULTIMAZE_LEVELS)
@pytest.mark.parametrize("split", ("unseen", "seen"))
def test_bfs_oracle_matches_exact_solvability(level, split):
    bench = Grid9MultiMazeOOD(level, split, seed=1000, tasks=100)
    assert bench.budget == BUDGET
    assert not bench.success().any()
    assert bench.through.all()
    for start, goal in zip(bench.starts, bench.goals):
        same_room = any(lo <= start[1] <= hi and lo <= goal[1] <= hi for lo, hi in ((0, 2), (4, 4), (6, 8)))
        assert not same_room
        assert COLUMNS == (3, 5)
    solved = rollout(bench, Best())
    exact = bench.exact(best=True)
    np.testing.assert_array_equal(solved, exact == 1.0)
    assert solved.mean() >= 0.98


@pytest.mark.parametrize("level", MULTIMAZE_LEVELS)
def test_random_rollout_agrees_with_exact_dp(level):
    benches = [Grid9MultiMazeOOD(level, "unseen", seed=1000 * run, tasks=400) for run in (1, 2)]
    simulated = np.concatenate([rollout(b, Random(np.random.default_rng(0))) for b in benches])
    exact = np.concatenate([b.exact(best=False) for b in benches])
    se = np.sqrt((exact * (1.0 - exact)).sum()) / len(exact)
    assert abs(simulated.mean() - exact.mean()) <= 4.0 * se + 1e-6


@pytest.mark.parametrize("level", MULTIMAZE_LEVELS)
def test_unseen_split_has_zero_recorded_solutions_and_blocks_planning_lookup(level):
    bench = Grid9MultiMazeOOD(level, "unseen", seed=2000, tasks=50)
    assert not recorded_solutions(bench).any()
    as_random = rollout(bench, Random(np.random.default_rng([2000, 1])))
    np.testing.assert_array_equal(rollout(bench, PlanningLookup("state", seed=2000)), as_random)
    np.testing.assert_array_equal(rollout(bench, PlanningLookup("pixels", seed=2000)), as_random)


def test_registration_and_validation():
    for name, exp_level, exp_split in [
        ("grid9-multimaze-l1", "l1", "unseen"),
        ("grid9-multimaze-l2", "l2", "unseen"),
        ("grid9-multimaze-l1-seen", "l1", "seen"),
        ("grid9-multimaze-l2-seen", "l2", "seen"),
    ]:
        found = find(name)
        assert list(found) == [name]
        bench = found[name](seed=0, tasks=5)
        assert isinstance(bench, Grid9MultiMazeOOD)
        assert bench.name == name
        assert bench.level == exp_level
        assert bench.split == exp_split

    assert list(find("grid9-multimaze")) == ["grid9-multimaze-l1", "grid9-multimaze-l2"]
    assert list(find("grid9-multimaze-seen")) == ["grid9-multimaze-l1-seen", "grid9-multimaze-l2-seen"]

    for bad in ("grid9-multimaze-l0", "grid9-multimaze-l3", "grid9-multimaze-l1-far"):
        with pytest.raises(ValueError):
            find(bad)
    with pytest.raises(ValueError):
        Grid9MultiMazeOOD("l3")
    with pytest.raises(ValueError):
        Grid9MultiMazeOOD("l1", "invalid")


def test_audit_passes_core_anti_goodhart_checks_on_unseen_and_flags_seen():
    unseen = audit(find("grid9-multimaze-l1")["grid9-multimaze-l1"], [1000, 2000])
    unseen_flags = {c.name for c in unseen.checks() if c.flagged}
    assert unseen_flags <= {"Number of tasks"}
    assert unseen.solved_at_start == 0
    assert unseen.recorded == 0
    assert unseen.rate("best possible") >= 0.98

    seen = audit(find("grid9-multimaze-l1-seen")["grid9-multimaze-l1-seen"], [1000, 2000])
    seen_flags = {c.name for c in seen.checks() if c.flagged}
    assert "Lookup" in seen_flags
