"""Write clear_lewm.json: CLEAR-LeWM's lists of tasks, the outcomes of its random runs, and the angles it measures.

Run it with a checkout of CLEAR-LeWM at v1.0.0 (https://github.com/DavidSunok/CLEAR-LeWM):

    python tests/make_clear_lewm.py ../CLEAR-LeWM
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WORLDS = ("pusht", "reacher", "cube")
SEEDS = (0, 1, 42)
CURRENT = ("moderate", "strict")  # In manifests/v0.9, with seeds 0, 1 and 42.
OLDER = ("clear-id", "clear-standard", "clear-hard")  # In manifests, with seed 42.


def main(root: Path) -> None:
    tasks: dict[str, dict[str, str]] = {}
    random: dict[str, dict[str, str]] = {}
    for world in WORLDS:
        manifests = [root / "manifests" / "v0.9" / world / f"{p}-seed{s}-n100.json" for p in CURRENT for s in SEEDS]
        manifests += [root / "manifests" / world / f"{p}-seed42-n100.json" for p in OLDER]
        for path in manifests:
            manifest = json.loads(path.read_text())
            name, seed = f"{world}-{manifest['protocol']['name']}", str(manifest["seed"])
            starts = (f"{pair['episode_id']}:{pair['start_step']}" for pair in manifest["pairs"])
            tasks.setdefault(name, {})[seed] = " ".join(starts)
            run = root / "results" / "v1.0.0" / "runs" / f"random-{name}-{seed}.json"
            if run.exists():
                outcomes = json.loads(run.read_text())["episode_successes"]
                random.setdefault(name, {})[seed] = "".join("01"[bool(success)] for success in outcomes)
    strict = json.loads((root / "manifests" / "v0.9" / "cube" / "strict-seed0-n100.json").read_text())
    angles = [[pair["orientation_distance_deg"], pair["symmetry_orientation_distance_deg"]] for pair in strict["pairs"]]
    data = {
        "source": "CLEAR-LeWM v1.0.0, https://github.com/DavidSunok/CLEAR-LeWM/tree/"
        "18275b66b26899ea451ecdfacf4710a7c3062e5c: manifests/v0.9 and manifests/*/clear-*-seed42-n100.json, and "
        "results/v1.0.0/runs/random-*.json. MIT licence.",
        "tasks": tasks,  # Episode:frame where each task starts, in the order of the lists.
        "random": random,  # 1 or 0 for each task.
        "cube_strict_angles": angles,  # Degrees from the start's orientation to the goal's, plain and up to symmetry.
    }
    out = Path(__file__).with_name("clear_lewm.json")
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{out}: {sum(map(len, tasks.values()))} lists of tasks, {sum(map(len, random.values()))} random runs")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
