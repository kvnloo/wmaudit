"""Run the reference policies on a benchmark, measure what its training data gives away, and say what it means."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from wmaudit import stats
from wmaudit.benchmark import Benchmark
from wmaudit.policies import (
    Best,
    Distance,
    Lookup,
    PlanningLookup,
    Policy,
    Random,
    Rest,
    Straight,
    batches,
    exposed,
    goal_distances,
    sliding_min,
)

# A check is flagged beyond these limits. They are judgement calls: change them if your benchmark needs others.
MAX_FLOOR = 0.05  # Share of tasks that doing nothing or acting at random may solve.
MAX_STRAIGHT = 0.5  # Share of the distance from floor to ceiling that heading straight for the goal may cover.
MAX_LOOKUP = 0.5  # The same for a lookup.
MAX_RECORDED = 0.1  # Share of tasks whose solution may be in the training data.
MIN_CEILING = 0.99  # Share of tasks that the best policy should solve.
MAX_GAP = 0.1  # True difference between two models that the benchmark may fail to notice.

PLANNING = "lookup with planning"  # The name of `PlanningLookup` in reports.


def rollout(bench: Benchmark, policy: Policy) -> np.ndarray:
    """(B,) bool, the tasks that a policy solves within the budget."""
    bench.reset()
    policy.start(bench)
    solved = bench.success() & bench.start_counts
    for steps_left in range(bench.budget, 0, -1):
        if solved.all():
            break
        active = ~solved
        bench.step(policy.act(bench, active, steps_left), active)
        solved |= bench.success()
    return solved


def recorded_solutions(bench: Benchmark, skip_source: bool = False) -> np.ndarray:
    """(B,) bool, the tasks whose solution is in the training data.

    That is a recorded segment that fits in the budget and that starts close to the task's start and ends close to its
    goal, with both gaps together below the tolerance. Where nothing is in the way, its actions then solve the task.
    """
    bench.reset()
    to_states = Distance(bench.recording.views["state"].states, bench.recording.padding)
    to_goal, state = goal_distances(bench, "state", skip_source), bench.state("state")
    found = np.zeros(len(bench.source), bool)
    for rows in batches(np.arange(len(found)), frames=to_goal[0].size):
        gaps = to_states(state[rows])[..., :-1] + sliding_min(to_goal[rows, :, 1:], bench.budget)
        found[rows] = (gaps < 1).any((1, 2))
    return found


def reference_policies(bench: Benchmark, seed: int) -> dict[str, Policy]:
    """Every reference policy that this benchmark supports, by the name used in reports."""
    bench.reset()
    policies: dict[str, Policy] = {}
    if bench.rest_actions() is not None:
        policies["do nothing"] = Rest()
    policies["random actions"] = Random(np.random.default_rng([seed, 1]))  # Not the stream that draws the tasks.
    if bench.straight_actions() is not None:
        policies["straight to the goal"] = Straight()
    hidden = "own episode hidden" if bench.recording.copies is None else "own episode and copies hidden"
    for kind, lookup in lookup_kinds(bench).items():
        for view in bench.recording.views:
            policies[f"{kind} ({view})"] = lookup(view, seed=seed)
            if exposed(bench).any():  # Otherwise hiding them changes nothing.
                policies[f"{kind} ({view}, {hidden})"] = lookup(view, skip_source=True, seed=seed)
    if bench.best_actions(bench.budget) is not None:
        policies["best possible"] = Best()
    return policies


def lookup_kinds(bench: Benchmark) -> dict[str, type[Lookup | PlanningLookup]]:
    """The policies that only remember the training data, by the name used in reports. Planning on it takes frames that
    repeat."""
    return {"lookup": Lookup, PLANNING: PlanningLookup} if bench.discrete else {"lookup": Lookup}


@dataclass(frozen=True)
class Check:
    """One question about the benchmark, answered."""

    name: str
    flagged: bool
    text: str


@dataclass
class Audit:
    """Counts over all runs of a benchmark; every count is out of `total` tasks."""

    name: str
    budget: int
    tasks: int  # Per run, as in one published evaluation.
    runs: int
    episodes: int  # Size of the training data.
    frames: int
    copies: bool = False  # Whether some episodes are copies of others, which are hidden with them.
    heldout: int = 0  # Episodes held out of training, which tasks may be cut from. Not counted in `episodes`.
    seeds: list[int] = field(default_factory=list)  # The seed of each run, which drew its tasks.
    solved: dict[str, int] = field(default_factory=dict)  # By policy.
    outcomes: dict[str, str] = field(default_factory=dict)  # By policy, "1" or "0" for each task, run after run.
    solved_at_start: int = 0
    cut_from_training: int = 0
    cut_from_heldout: int = 0
    copies_in_training: int = 0  # Tasks cut from a held-out episode that has copies in the training data.
    recorded: int = 0
    recorded_elsewhere: int = 0  # In an episode other than the one the task was cut from and its copies.
    by_size: dict[int, dict[str, int]] = field(default_factory=dict)  # Training episodes -> lookup -> tasks solved.

    @property
    def total(self) -> int:
        return self.tasks * self.runs

    def rate(self, policy: str) -> float:
        return self.solved[policy] / self.total

    @property
    def floor(self) -> float:
        """What a policy scores without looking at anything."""
        return max(self.rate(p) for p in ("do nothing", "random actions") if p in self.solved)

    @property
    def ceiling(self) -> float:
        """What the best known policy scores, or 100% if the benchmark provides none."""
        return self.rate("best possible") if "best possible" in self.solved else 1.0

    def covered(self, rate: float) -> float:
        """A success rate as a share of the distance from floor to ceiling."""
        return (rate - self.floor) / (self.ceiling - self.floor) if self.ceiling > self.floor else float("nan")

    def checks(self) -> list[Check]:
        """What the counts say about the benchmark, and which of them should worry its users."""

        def share(count: int) -> str:
            return f"{100 * count / self.total:.1f}%"

        def rates(policies: list[str], prefix: str) -> str:
            return ", ".join(f"{100 * self.rate(p):.1f}% {p.removeprefix(prefix)}" for p in policies)

        gap = stats.detectable_gap(self.tasks)
        lookups = [p for p in self.solved if p.startswith("lookup") and "hidden" not in p]
        planning = [p for p in lookups if p.startswith(PLANNING)]
        memory = f"Copying recorded actions solves {rates([p for p in lookups if p not in planning], 'lookup ')}. "
        if planning:
            memory += f"Planning on the recorded moves solves {rates(planning, PLANNING + ' ')}. Memory and planning"
        else:
            memory += "Memory alone"
        own = "their own episode and its copies" if self.copies else "their own episode"
        others = f" Without {own}, {share(self.recorded_elsewhere)} still have a recorded solution."
        low = stats.wilson(round(self.floor * self.total), self.total)[0]
        checks = [
            Check(
                "Solved at the start",
                self.solved_at_start > 0,
                f"{share(self.solved_at_start)} of tasks start at their goal.",
            ),
            Check(
                "Floor",
                low > MAX_FLOOR,
                f"Doing nothing or acting at random solves {100 * self.floor:.1f}%. Read scores from there, not 0.",
            ),
        ]
        if "straight to the goal" in self.solved:
            straight = self.rate("straight to the goal")
            checks.append(
                Check(
                    "Straight line",
                    self.covered(straight) > MAX_STRAIGHT,
                    f"Heading straight for the goal solves {100 * straight:.1f}%. "
                    f"At most the other {100 * (1 - straight):.1f}% take planning.",
                )
            )
        checks += [
            Check(
                "Lookup",
                self.covered(max(map(self.rate, lookups))) > MAX_LOOKUP,
                f"{memory} can explain a score up to that.",
            ),
            Check(
                "Recorded solutions",
                self.recorded > MAX_RECORDED * self.total,
                f"The training data contains a solution to {share(self.recorded)} of tasks.",
            ),
            Check(
                "Tasks cut from training",
                self.cut_from_training > 0,
                f"{share(self.cut_from_training)} of tasks were cut from training episodes."
                + (others if self.cut_from_training else ""),
            ),
        ]
        if self.heldout:
            cut = f"{share(self.cut_from_heldout)} of tasks were cut from the {self.heldout:,} held-out episodes"
            copied = f", but {share(self.copies_in_training)} have copies of their episode in training." + others
            text = cut + (copied if self.copies_in_training else ", which have no copies in training.")
            checks.append(Check("Held-out split", self.copies_in_training > 0, text))
        if "best possible" in self.solved:
            high = stats.wilson(self.solved["best possible"], self.total)[1]
            ceiling = high < MIN_CEILING, f"The best known policy solves {100 * self.ceiling:.1f}%."
        else:
            ceiling = False, "Not measured: the benchmark provides no best policy."
        checks.append(Check("Ceiling", *ceiling))
        checks.append(
            Check(
                "Number of tasks",
                gap > MAX_GAP,
                f"With {self.tasks} tasks, two models must differ by about {100 * gap:.0f} points to be told apart "
                f"reliably (80% power). Seeing a {100 * MAX_GAP:.0f}-point difference takes "
                f"{stats.tasks_needed(MAX_GAP)} tasks.",
            )
        )
        return checks


def audit(
    make: Callable[[int], Benchmark],
    seeds: Iterable[int],
    policies: Mapping[str, Policy] | None = None,
    sizes: Iterable[int] = (),
) -> Audit:
    """Audit a benchmark.

    Args:
        make: Builds the benchmark from a seed. Each seed must draw its own tasks, or the intervals are too narrow.
        seeds: One run per seed.
        policies: More policies to score on the same tasks, such as your model.
        sizes: Also run the lookups with only this many training episodes, to see how much data memory needs.
    """
    result, sizes = None, list(sizes)
    for seed in seeds:
        bench = make(seed)
        bench.reset()
        recording, source = bench.recording, bench.source
        training = recording.training
        if result is None:
            lengths, copies = recording.lengths[training], recording.copies is not None
            result = Audit(bench.name, bench.budget, len(source), 0, len(lengths), int(lengths.sum()), copies)
            result.heldout = int((~training).sum())
        result.runs += 1
        result.seeds.append(seed)
        result.solved_at_start += int(bench.success().sum())
        cut, seen = source >= 0, exposed(bench)
        held = cut & ~training[np.maximum(source, 0)]
        recorded = int(recorded_solutions(bench).sum())
        result.cut_from_training += int((cut & ~held).sum())
        result.cut_from_heldout += int(held.sum())
        result.copies_in_training += int((held & seen).sum())
        result.recorded += recorded
        result.recorded_elsewhere += int(recorded_solutions(bench, skip_source=True).sum()) if seen.any() else recorded
        for name, policy in {**reference_policies(bench, seed), **(policies or {})}.items():
            solved = rollout(bench, policy)
            result.solved[name] = result.solved.get(name, 0) + int(solved.sum())
            result.outcomes[name] = result.outcomes.get(name, "") + "".join("01"[int(s)] for s in solved)
        everything = bench.recording
        for size in (size for size in sizes if size < training.sum()):
            bench.recording = everything.first(size)
            solved = result.by_size.setdefault(size, {})
            for kind, lookup in lookup_kinds(bench).items():
                for view in everything.views:
                    name = f"{kind} ({view})"
                    solved[name] = solved.get(name, 0) + int(rollout(bench, lookup(view, seed=seed)).sum())
        bench.recording = everything
    if result is None:
        raise ValueError("audit needs at least one seed")
    return result
