"""Multi-maze OOD benchmark on Grid9 L1/L2 with disjoint 60/21 training and held-out door splits.

In standard Grid9 L1 and L2, every episode and every test task shares the same fixed maze (doors at rows 1 and 7),
so a lookup that plans on the recorded moves solves ~98-100% of tasks without learning anything about walls.

This benchmark follows ETA-JEPA's 60/21 maze split (`etajepa/mazes.py`): the 81 pairs of doorway rows in columns 3
and 5 are deterministically split into 60 training mazes (`shown`) and 21 held-out mazes (`held`). Training consists
of 1,000 episodes of 60 frames recorded across the 60 shown mazes. Evaluation tasks are drawn from either the 21
unseen mazes (`split="unseen"`) or the 60 seen mazes (`split="seen"`), with a budget of 25 moves and an exact
per-task BFS shortest-path oracle.

By default (`through_door=True`), tasks require crossing at least one wall (`start` and `goal` lie in different rooms
or in a doorway, matching `etajepa.mazes`'s "through a door" split). That eliminates trivial within-room walks that
inflate the random floor above 5% and lets lookup baselines be evaluated cleanly against genuine cross-room planning.
"""

from __future__ import annotations

from collections import deque
from functools import cache

import numpy as np

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_DELTAS, ACTION_VECS, GRID_SIZE, Grid9Env

COLUMNS = (3, 5)  # Columns containing the two interior walls.
HELD = 21  # Of the 81 pairs of doorway rows, held out of training.
SPLIT_SEED = 123  # Deterministic seed matching etajepa/mazes.py.
RECORD_ENV_SEED = 5  # Deterministic environment seed matching etajepa/mazes.py.
BUDGET = 25
EPISODES, FRAMES = 1000, 60
CELLS = GRID_SIZE**2
MULTIMAZE_LEVELS = ("l1", "l2")
SPLITS = ("unseen", "seen")


def maze(doors: tuple[int, int]) -> np.ndarray:
    """(9, 9) bool, the walls of the maze with doorways at rows `doors` in columns 3 and 5."""
    walls = np.zeros((GRID_SIZE, GRID_SIZE), bool)
    walls[:, COLUMNS] = True
    walls[doors, COLUMNS] = False
    return walls


def maze_split() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (21, 2) held-out and (60, 2) training doorway pairs, matching `etajepa/mazes.py`."""
    rng = np.random.default_rng(SPLIT_SEED)
    pairs = np.stack(np.divmod(rng.permutation(CELLS), GRID_SIZE), 1)
    return pairs[:HELD], pairs[HELD:]


def _make_env(level: str, doors: tuple[int, int], seed: int) -> Grid9Env:
    """Construct a Grid9Env for `level` with custom interior walls."""
    env = Grid9Env(level, seed)
    env.walls = maze(doors)
    env.free_cells = np.argwhere(~env.walls)
    return env


def moves_to(walls: np.ndarray, goal: tuple[int, int] | np.ndarray) -> np.ndarray:
    """(9, 9) float64, shortest-path distance in moves from every cell to `goal` (inf if unreachable)."""
    goal_rc = (int(goal[0]), int(goal[1]))
    moves = np.full(walls.shape, np.inf, dtype=np.float64)
    if walls[goal_rc]:
        return moves
    moves[goal_rc] = 0.0
    queue: deque[tuple[int, int]] = deque([goal_rc])
    while queue:
        row, col = queue.popleft()
        next_dist = moves[row, col] + 1.0
        for dr, dc in ACTION_DELTAS[1:]:
            nr, nc = row + int(dr), col + int(dc)
            if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and not walls[nr, nc] and np.isinf(moves[nr, nc]):
                moves[nr, nc] = next_dist
                queue.append((nr, nc))
    return moves


def cells(positions) -> np.ndarray:
    """Grid/door coordinates in tolerances: neighbouring values are 2 apart, so only exact matches are < 1."""
    return 2.0 * np.asarray(positions, np.float64)


@cache
def one_move() -> float:
    """Distance between the unscaled thumbnails of two frames of the empty board, one move apart."""
    env, means = Grid9Env("l0"), []
    for agent in ((4, 4), (4, 5)):
        frame, _ = env.reset(state={"agent": agent})
        means.append(frame.reshape(GRID_SIZE, 8, GRID_SIZE, 8, 3).mean((1, 3)))
    return float(np.linalg.norm(means[0] - means[1]))


def thumbnails(frames: np.ndarray) -> np.ndarray:
    """(N, 72, 72, 3) uint8 frames -> (N, 243) float32 mean colour of each cell, scaled like `cells`."""
    n, size = len(frames), frames.shape[1] // GRID_SIZE
    mean = frames.reshape(n, GRID_SIZE, size, GRID_SIZE, size, 3).mean((2, 4), dtype=np.float32)
    return mean.reshape(n, -1) * (2.0 / one_move())


@cache
def training_data(level: str) -> Recording:
    """Record 1,000 episodes of 60 frames across the 60 shown mazes (same RNG loop as `etajepa.mazes.record`)."""
    if level not in MULTIMAZE_LEVELS:
        raise ValueError(f"Grid9MultiMazeOOD supports {MULTIMAZE_LEVELS}, got {level!r}")
    rng = np.random.default_rng(SPLIT_SEED)
    pairs = np.stack(np.divmod(rng.permutation(CELLS), GRID_SIZE), 1)
    shown = pairs[HELD:]
    actions = np.empty((EPISODES, FRAMES, 2), np.float32)
    states = np.empty((EPISODES, FRAMES, 4), np.float64)
    pixels = np.empty((EPISODES, FRAMES, 3 * CELLS), np.float32)
    env = Grid9Env(level, RECORD_ENV_SEED)
    for episode, doors_arr in enumerate(rng.choice(shown, EPISODES)):
        doors = (int(doors_arr[0]), int(doors_arr[1]))
        env.walls = maze(doors)
        env.free_cells = np.argwhere(~env.walls)
        frame, state = env.reset()
        ep_frames = np.empty((FRAMES, 72, 72, 3), np.uint8)
        for t in range(FRAMES):
            move = env.sample_behavior_action()
            actions[episode, t] = ACTION_VECS[move]
            states[episode, t] = (float(state[0]), float(state[1]), float(doors[0]), float(doors[1]))
            ep_frames[t] = frame
            frame, state = env.step(move)
        pixels[episode] = thumbnails(ep_frames)
    scaled_states = cells(states)
    views = {"state": View(scaled_states, scaled_states), "pixels": View(pixels, pixels)}
    return Recording(actions, np.full(EPISODES, FRAMES), views)


@cache
def _exact_random(doors: tuple[int, int], budget: int) -> np.ndarray:
    """(81, 81) float32, exact probability that uniform random moves reach goal g from cell s in `budget` steps."""
    walls = maze(doors)
    free = np.zeros((GRID_SIZE + 2, GRID_SIZE + 2), bool)
    free[1:-1, 1:-1] = ~walls
    cell_idx = np.arange(CELLS)[:, None]
    row = cell_idx // GRID_SIZE + ACTION_DELTAS[:, 0]
    col = cell_idx % GRID_SIZE + ACTION_DELTAS[:, 1]
    clear = free[row + 1, col + 1]
    after = np.where(clear, row * GRID_SIZE + col, cell_idx)  # (81, 5)
    solved = np.eye(CELLS, dtype=bool)
    chance = solved.astype(np.float64)
    for _ in range(budget):
        chance = np.where(solved, 1.0, chance[:, after].mean(axis=-1))
    return chance.astype(np.float32)


def _room_bins(cols: list[int] | np.ndarray) -> np.ndarray:
    """Room index in {0, 1, 2, 3, 4} separating the three rooms and the two doorway columns."""
    return np.digitize(cols, [COLUMNS[0], COLUMNS[0] + 1, COLUMNS[1], COLUMNS[1] + 1])


class Grid9MultiMazeOOD(Benchmark):
    """Multi-maze OOD benchmark on Grid9 L1 (clean walls) or L2 (walls + exogenous distractors).

    Views:
        state: Observable discrete state `(agent_r, agent_c, door0, door1)`, scaled by 2 so only exact matches
            in both agent cell and maze layout are within tolerance 1.
        pixels: Mean RGB colour of each 8x8 cell (243D float32), scaled like `grid9.thumbnails`.

    Args:
        level: `"l1"` or `"l2"`.
        split: `"unseen"` (21 held-out mazes) or `"seen"` (60 training mazes).
        seed: Draws the tasks and each task's deterministic environment seed.
        tasks: Number of tasks per draw (default 50, matching Grid9).
        through_door: If True (default), start and goal must lie in different rooms or a doorway.
    """

    discrete = True

    def __init__(
        self,
        level: str = "l1",
        split: str = "unseen",
        seed: int = 0,
        tasks: int = 50,
        through_door: bool = True,
    ):
        if level not in MULTIMAZE_LEVELS:
            raise ValueError(f"Grid9MultiMazeOOD level must be one of {MULTIMAZE_LEVELS}, got {level!r}")
        if split not in SPLITS:
            raise ValueError(f"Grid9MultiMazeOOD split must be one of {SPLITS}, got {split!r}")
        if tasks < 1:
            raise ValueError(f"tasks must be at least 1, got {tasks}")

        self.level, self.split, self.through_door = level, split, through_door
        self.name = f"grid9-multimaze-{level}" if split == "unseen" else f"grid9-multimaze-{level}-seen"
        self.budget = BUDGET
        self.recording = training_data(level)
        self.source = np.full(tasks, -1)

        held, shown = maze_split()
        pool = held if split == "unseen" else shown
        rng = np.random.default_rng(seed)

        self.doors: list[tuple[int, int]] = []
        self.starts = np.empty((tasks, 2), dtype=np.int32)
        self.goals = np.empty((tasks, 2), dtype=np.int32)
        self.through = np.empty(tasks, dtype=bool)
        self._dists: list[np.ndarray] = []
        self._env_seeds: list[int] = []

        for task in range(tasks):
            doors = tuple(int(v) for v in pool[int(rng.integers(len(pool)))])
            walls = maze(doors)
            free = np.argwhere(~walls)
            while True:
                start = free[int(rng.integers(len(free)))]
                goal = free[int(rng.integers(len(free)))]
                if np.array_equal(start, goal):
                    continue
                rooms = _room_bins([int(start[1]), int(goal[1])])
                crosses = bool(rooms[0] != rooms[1])
                if through_door and not crosses:
                    continue
                break
            self.doors.append(doors)
            self.starts[task] = start
            self.goals[task] = goal
            self.through[task] = crosses
            self._dists.append(moves_to(walls, goal))
            self._env_seeds.append(1000 * int(seed) + task)

        self._doors_arr = np.asarray(self.doors, dtype=np.int32)  # (B, 2)
        self._goal_state = cells(np.concatenate([self.goals, self._doors_arr], axis=1))
        self._goal_frames: np.ndarray | None = None
        self._goal_pixels: np.ndarray | None = None
        self.envs: list[Grid9Env] = []
        self.reset()

    def reset(self) -> None:
        self.envs = []
        goal_frames: list[np.ndarray] = []
        for task, (doors, env_seed) in enumerate(zip(self.doors, self._env_seeds)):
            env = _make_env(self.level, doors, env_seed)
            # Always reset goal then start so L2's exogenous RNG stream is identical across every rollout.
            env.reset(state={"agent": self.goals[task]})
            if self._goal_frames is None:
                goal_frames.append(env.render())
            env.reset(state={"agent": self.starts[task]})
            self.envs.append(env)
        if self._goal_frames is None:
            self._goal_frames = np.stack(goal_frames)
            self._goal_pixels = thumbnails(self._goal_frames)

    def render(self) -> np.ndarray:
        """(B, 72, 72, 3) uint8, current RGB frame of every task."""
        return np.stack([env.render() for env in self.envs])

    def goal_frames(self) -> np.ndarray:
        """(B, 72, 72, 3) uint8, goal RGB frame of every task."""
        assert self._goal_frames is not None
        return self._goal_frames.copy()

    def state(self, view: str) -> np.ndarray:
        if view == "pixels":
            return thumbnails(self.render())
        if view != "state":
            raise KeyError(f"unknown view {view!r}")
        agents = np.stack([env.agent for env in self.envs])
        return cells(np.concatenate([agents, self._doors_arr], axis=1))

    def goal(self, view: str) -> np.ndarray:
        if view == "pixels":
            assert self._goal_pixels is not None
            return self._goal_pixels.copy()
        if view != "state":
            raise KeyError(f"unknown view {view!r}")
        return self._goal_state.copy()

    def success(self) -> np.ndarray:
        agents = np.stack([env.agent for env in self.envs])
        return (agents == self.goals).all(axis=1)

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        actions = np.asarray(actions)
        for task in np.flatnonzero(active):
            self.envs[int(task)].step(actions[int(task)])

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return ACTION_VECS[rng.integers(0, 5, len(self.source))]

    def rest_actions(self) -> np.ndarray:
        return np.zeros((len(self.source), 2), np.float32)

    def best_actions(self, steps_left: int) -> np.ndarray:
        """Exact per-task BFS shortest-path oracle over each task's maze."""
        chosen = np.zeros((len(self.source), 2), np.float32)
        for task, (env, dist_grid) in enumerate(zip(self.envs, self._dists)):
            row, col = int(env.agent[0]), int(env.agent[1])
            best_action, best_dist = 0, dist_grid[row, col]
            for action in range(1, 5):
                nr, nc = row + int(ACTION_DELTAS[action, 0]), col + int(ACTION_DELTAS[action, 1])
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and not env.walls[nr, nc]:
                    if dist_grid[nr, nc] < best_dist:
                        best_dist, best_action = dist_grid[nr, nc], action
            chosen[task] = ACTION_VECS[best_action]
        return chosen

    def exact(self, best: bool) -> np.ndarray:
        """(B,) float32 exact success probability of the optimal policy (`best=True`) or uniform random moves."""
        self.reset()
        if best:
            dists = np.array(
                [dist_grid[int(start[0]), int(start[1])] for dist_grid, start in zip(self._dists, self.starts)],
                dtype=np.float64,
            )
            return (dists <= self.budget).astype(np.float32)
        probs = np.empty(len(self.source), dtype=np.float32)
        for task, (doors, start, goal) in enumerate(zip(self.doors, self.starts, self.goals)):
            g_idx = int(goal[0]) * GRID_SIZE + int(goal[1])
            s_idx = int(start[0]) * GRID_SIZE + int(start[1])
            probs[task] = _exact_random(doors, self.budget)[g_idx, s_idx]
        return probs
