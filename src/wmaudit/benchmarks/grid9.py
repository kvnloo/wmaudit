"""Adapter for Grid9, the six 9x9 grid worlds of CleanJepa (https://github.com/HappyFox001/CleanJepa).

The tasks are CleanJepa's own (`Grid9PlanningWorld`), with the settings of its published results: 50 tasks and a
budget of 25 moves. Or with its distant goals (`eval_plan.py --far`, from CleanJepa 0.7.0 on): each goal 200 random
moves from its start and at least 12 cells away, and a budget of 16 moves on L0. The training data is rebuilt with
CleanJepa's generator and seeds. The worlds are small enough to solve exactly, which gives the best possible score and
the exact score of random moves.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from cleanjepa.worlds import Grid9PlanningWorld

from wmaudit.benchmark import Benchmark, Recording, View
from wmaudit.benchmarks import GRID9_FAR
from wmaudit.benchmarks.cleanjepa_grid9.grid9_env import ACTION_DELTAS, ACTION_VECS, CW_ACTION, GRID_SIZE, Grid9Env

BUDGET = 25
FAR = {"walk": 200, "min_dist": 12}  # The distant goals of CleanJepa's `eval_plan.py --far`.
FAR_BUDGET = {"l0": 16}  # Under `--far`. The other levels keep BUDGET.
EPISODES, FRAMES = 1000, 60
DATA_SEEDS = {"l0": 0, "l1": 100, "l2": 200, "l3": 300, "l4": 400, "l5": 500}  # From the dataset cards.
CELLS = GRID_SIZE**2


class Grid9(Benchmark):
    """One level of Grid9.

    Views:
        state: The cells that a frame shows: the agent's, and in L3 the block's. The wind of L5 is hidden. The goal is
            the cell that decides success: the block's in L3, the agent's elsewhere.
        pixels: The frame, averaged over each 8x8-pixel cell. The goal is the goal frame, as for the models.

    Args:
        level: "l0" to "l5".
        seed: Draws the tasks.
        tasks: Number of tasks.
        far: Draw distant goals, like CleanJepa's `eval_plan.py --far`, which defines them on L0, L1, L2 and L4.
    """

    discrete = True

    def __init__(self, level: str, seed: int = 0, tasks: int = 50, far: bool = False):
        if far and level not in GRID9_FAR:
            raise ValueError(f"CleanJepa defines distant goals on {', '.join(GRID9_FAR)} only, not on {level}")
        self.name, self.level = f"grid9-{level}-far" if far else f"grid9-{level}", level
        self.budget = FAR_BUDGET.get(level, BUDGET) if far else BUDGET
        self.tasks = Grid9PlanningWorld(level, tasks, seed=seed, **(FAR if far else {}))
        self.recording = training_data(level)
        self.source = np.full(tasks, -1)  # CleanJepa draws fresh tasks.

    def reset(self) -> None:
        self.tasks.reset()

    def state(self, view: str) -> np.ndarray:
        if view == "pixels":
            return thumbnails(self.tasks.render().permute(0, 2, 3, 1).numpy())
        world = self.tasks.world
        return cells(torch.cat([world.agent, world.block], 1) if self.level == "l3" else world.agent)

    def goal(self, view: str) -> np.ndarray:
        if view == "pixels":
            return thumbnails(self.tasks.goal_frames().permute(0, 2, 3, 1).numpy())
        return cells(self.tasks.goal_cell)

    def success(self) -> np.ndarray:
        return self.tasks.success().numpy()

    def step(self, actions: np.ndarray, active: np.ndarray) -> None:
        self.tasks.step(torch.from_numpy(np.asarray(actions)), torch.from_numpy(active))

    def random_actions(self, rng: np.random.Generator) -> np.ndarray:
        return ACTION_VECS[rng.integers(0, 5, len(self.source))]

    def rest_actions(self) -> np.ndarray:
        return np.zeros((len(self.source), 2), np.float32)

    def best_actions(self, steps_left: int) -> np.ndarray:
        """Moves with the highest chance of success. In L5 they use the hidden wind, so they are an upper bound."""
        _, outcomes = dynamics(self.level)
        after = solve(self.level, best=True)[steps_left - 1][self._goal_index()]  # (B, S)
        state = self._state_index()
        chance = sum(p * np.take_along_axis(after, after_move[state], 1) for p, after_move in outcomes)  # (B, 5)
        return ACTION_VECS[chance.argmax(1)]

    def exact(self, best: bool) -> np.ndarray:
        """(B,) exact probability that the best policy (or random moves) solves each task, over slips and wind."""
        self.reset()
        return solve(self.level, best)[self.budget][self._goal_index(), self._state_index()]

    def _goal_index(self) -> np.ndarray:
        return (self.tasks.goal_cell @ torch.tensor([GRID_SIZE, 1])).numpy()

    def _state_index(self) -> np.ndarray:
        world = self.tasks.world
        agent = (world.agent @ torch.tensor([GRID_SIZE, 1])).numpy()
        if self.level == "l3":
            return agent * CELLS + (world.block @ torch.tensor([GRID_SIZE, 1])).numpy()
        return agent * 4 + world.wind.numpy() - 1 if self.level == "l5" else agent


def cells(positions) -> np.ndarray:
    """Grid positions in tolerances: neighbouring cells are 2 apart, so only the same cell counts as a match."""
    return 2.0 * np.asarray(positions, np.float64)


def thumbnails(frames: np.ndarray) -> np.ndarray:
    """(N, 72, 72, 3) uint8 frames -> (N, 243) mean colour of each cell.

    Scaled like `cells`: frames that differ by one move of the agent are 2 apart.
    """
    n, size = len(frames), frames.shape[1] // GRID_SIZE
    mean = frames.reshape(n, GRID_SIZE, size, GRID_SIZE, size, 3).mean((2, 4), dtype=np.float32)
    return mean.reshape(n, -1) * (2 / one_move())


@cache
def one_move() -> float:
    """Distance between the unscaled thumbnails of two frames of the empty board, one move apart."""
    env, means = Grid9Env("l0"), []
    for agent in ((4, 4), (4, 5)):
        frame, _ = env.reset(state={"agent": agent})
        means.append(frame.reshape(GRID_SIZE, 8, GRID_SIZE, 8, 3).mean((1, 3)))
    return float(np.linalg.norm(means[0] - means[1]))


@cache
def training_data(level: str) -> Recording:
    """Rebuild a level's published dataset: the loop of CleanJepa's `gen_grid9_datasets.py`, without the HDF5 file."""
    env = Grid9Env(level, DATA_SEEDS[level])
    actions = np.empty((EPISODES, FRAMES, 2), np.float32)
    states = np.empty((EPISODES, FRAMES, 6), np.float32)
    pixels = np.empty((EPISODES, FRAMES, 3 * CELLS), np.float32)
    for episode in range(EPISODES):
        frames = []
        frame, state = env.reset()
        for t in range(FRAMES):
            move = env.sample_behavior_action()
            actions[episode, t], states[episode, t] = ACTION_VECS[move], state
            frames.append(frame)
            if t + 1 < FRAMES:
                frame, state = env.step(move)
        pixels[episode] = thumbnails(np.stack(frames))
    shown = cells(states[..., :4] if level == "l3" else states[..., :2])
    decisive = cells(states[..., 2:4] if level == "l3" else states[..., :2])
    views = {"state": View(shown, decisive), "pixels": View(pixels, pixels)}
    return Recording(actions, np.full(EPISODES, FRAMES), views)


@cache
def dynamics(level: str) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
    """The exact rules of a level, over S joint states.

    Returns:
        target: (S,) the cell that decides success.
        outcomes: (probability, next state (S, 5)) for each way that a move can turn out.
    """
    walls = Grid9Env(level).walls
    free = np.zeros((GRID_SIZE + 2, GRID_SIZE + 2), bool)  # With a border, so that leaving the board is a wall.
    free[1:-1, 1:-1] = ~walls

    def move(cell: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The cell that a move leads to, and whether that cell is free."""
        row, column = cell // GRID_SIZE + delta[..., 0], cell % GRID_SIZE + delta[..., 1]
        return row * GRID_SIZE + column, free[row + 1, column + 1]

    if level == "l3":
        agent, block = np.divmod(np.arange(CELLS**2)[:, None], CELLS)
        ahead, clear = move(agent, ACTION_DELTAS)
        behind, room = move(block, ACTION_DELTAS)
        push = clear & (ahead == block)
        moved = np.where(push, room, clear)
        after = np.where(moved, ahead, agent) * CELLS + np.where(push & room, behind, block)
        return block[:, 0], [(1.0, after)]
    if level == "l5":
        agent, wind = np.divmod(np.arange(CELLS * 4)[:, None], 4)
        ahead, clear = move(agent, ACTION_DELTAS)
        landed = np.where(clear, ahead, agent)
        blown, clear = move(landed, ACTION_DELTAS[wind + 1])
        return agent[:, 0], [(0.7, landed * 4 + wind), (0.3, np.where(clear, blown, landed) * 4 + wind)]
    agent = np.arange(CELLS)[:, None]
    ahead, clear = move(agent, ACTION_DELTAS)
    after = np.where(clear, ahead, agent)
    if level == "l4":
        return agent[:, 0], [(0.5, after), (0.5, after[:, [CW_ACTION[a] for a in range(5)]])]
    return agent[:, 0], [(1.0, after)]


@cache
def solve(level: str, best: bool) -> np.ndarray:
    """(BUDGET + 1, 81, S) chance of reaching a goal cell from a state in at most k moves, by dynamic programming.

    With `best`, the moves are the best ones; otherwise they are uniformly random, stay included.
    """
    target, outcomes = dynamics(level)
    solved = target == np.arange(CELLS)[:, None]
    chance = [solved.astype(np.float32)]
    for _ in range(BUDGET):
        by_move = sum(p * chance[-1][:, after] for p, after in outcomes)  # (81, S, 5)
        chance.append(np.where(solved, 1, by_move.max(-1) if best else by_move.mean(-1)).astype(np.float32))
    return np.stack(chance)
