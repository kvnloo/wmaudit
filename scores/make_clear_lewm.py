"""Write clear-lewm-v1.json: the outcome of every task in CLEAR-LeWM's published runs, for the protocols wmaudit draws.

Run it with a checkout of CLEAR-LeWM at v1.0.0 (https://github.com/DavidSunok/CLEAR-LeWM):

    python scores/make_clear_lewm.py ../CLEAR-LeWM
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

RELEASE = "18275b66b26899ea451ecdfacf4710a7c3062e5c"  # CLEAR-LeWM v1.0.0.
SEEDS = [0, 1, 42]
BENCHMARKS = [
    f"{world}-{protocol}" for world in ("tworoom", "pusht", "reacher", "cube") for protocol in ("moderate", "strict")
]


def name(label: str) -> str:
    """CLEAR-LeWM's label of a policy -> the name in reports."""
    if label.startswith("intact-"):
        _, training, seed, inference = label.split("-")
        training = {"single_task": "task-specific", "four_task": "joint"}[training]
        inference = {"direct": "Direct", "guarded_a": "Guarded A"}[inference]
        return f"SADL+INTACT {training}, training seed {seed}, {inference}"
    return {
        "official": "LeWM",
        "gcbc-joint-lewm": "GCBC Joint LeWM",
        "dinov2-no-proprio-lewm": "DINOv2 No-Proprio LeWM",
    }[label]


def main(root: Path) -> None:
    runs = root / "results" / "v1.0.0" / "runs"
    outcomes: dict[str, dict[str, str]] = {}
    for benchmark in BENCHMARKS:
        world, protocol = benchmark.split("-")
        labels = sorted({path.name.rsplit("-", 3)[0] for path in runs.glob(f"*-{benchmark}-*.json")} - {"random"})
        for label in labels:
            outcome = ""
            for seed in SEEDS:
                run = json.loads((runs / f"{label}-{benchmark}-{seed}.json").read_text())
                manifest = root / "manifests" / "v0.9" / world / f"{protocol}-seed{seed}-n100.json"
                if run["manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
                    raise ValueError(f"{label} on {benchmark} with seed {seed} ran on other tasks than {manifest}")
                if [episode["pair_index"] for episode in run["episodes"]] != list(range(100)):
                    raise ValueError(f"{label} on {benchmark} with seed {seed} lists its tasks in another order")
                outcome += "".join("01"[bool(success)] for success in run["episode_successes"])
            outcomes.setdefault(benchmark, {})[name(label)] = outcome
    scores = {
        "source": f"CLEAR-LeWM v1.0.0, https://github.com/DavidSunok/CLEAR-LeWM/tree/{RELEASE}/results/v1.0.0/runs: "
        "the runs of each model on the three lists of 100 tasks in its manifests/v0.9 for each world and protocol, "
        "drawn with seeds 0, 1 and 42.",
        "licence": "MIT",
        "note": "One 1 or 0 per task, in the order of the lists. wmaudit's moderate and strict protocols draw the same "
        "lists with the same seeds. LeWM is LeWM's released model, planning with CEM like GCBC Joint LeWM and DINOv2 "
        "No-Proprio LeWM, which have no Reacher model. SADL+INTACT has two kinds of training (one model per world, "
        "or one for all four worlds), three training seeds and two ways of planning (Direct and Guarded A): twelve "
        "models per world.",
        "tasks": 100 * len(SEEDS),
        "seeds": SEEDS,
        "solved": {b: {model: o.count("1") for model, o in models.items()} for b, models in outcomes.items()},
        "outcomes": outcomes,
    }
    out = Path(__file__).with_name("clear-lewm-v1.json")
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(f"{out}: {sum(map(len, outcomes.values()))} models on {len(outcomes)} benchmarks")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
