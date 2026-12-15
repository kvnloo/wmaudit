# Project: wmaudit

Audits goal-reaching benchmarks for world models: what chance, memory and a perfect policy score on them, whether the
training data contains the answers, and how large a difference between two models has to be. See README.md.

## Stack

- Python 3.10+. The core and the Two-Room adapter need only numpy.
- The Grid9 adapter needs torch and `cleanjepa>=0.5.1`. It reads undocumented attributes of CleanJepa's planning world,
  so CI tests the oldest version allowed and the newest.
- The Cube adapter needs `mujoco`, and `pylance` to read its training data: 370 MB, kept in `~/.cache/wmaudit`.
- The Push-T adapter needs `pymunk`, and `pylance` to read its training data: 84 MB, kept there too.
- The Reacher adapter needs `mujoco`, and `pylance` to read its training data: 48 MB, kept there too.

## Commands

- Set up: `python3 -m venv .venv && .venv/bin/pip install -e ".[grid9,cube,pusht,reacher,test]"`
- Test: `.venv/bin/python -m pytest` (2 minutes)
- Fast tests: `.venv/bin/python -m pytest tests/test_stats.py tests/test_audit.py tests/test_cli.py` (20 seconds)
- Slow tests: `.venv/bin/python -m pytest -m slow` (15 minutes: numbers in README.md that are not in `reports/`. Those
  on Cube, Push-T and Reacher are skipped until `wmaudit cube`, `wmaudit pusht` and `wmaudit reacher` have fetched their
  training data)
- Lint and format: `ruff check src tests && ruff format src tests`
- Audit: `.venv/bin/wmaudit tworoom --runs 2` (the commands that write `reports/` are in README.md)
- CI: `.github/workflows/ci.yml` runs lint and the default tests, on the oldest Python, numpy, MuJoCo, pymunk and
  CleanJepa allowed and the newest.
- Release: set the new version in `pyproject.toml`, in `CITATION.cff`, with its `date-released`, and at the top of
  README.md, push, then publish a GitHub release named after it, such as `v0.1.0`. `.github/workflows/release.yml` then
  builds it and uploads it to PyPI, which trusts that workflow: there is no token. PyPI takes each version only once.
  People also install `main` from GitHub, so it has to work. The JSON reports name the version that made them, so set
  the version (and reinstall) before making reports that older versions cannot make.

## Architecture

- `Benchmark` (tasks, dynamics, success test) holds a `Recording` (training episodes, and which ones are copies of one
  another) with one or more `View`s (features for comparing live states with recorded frames, in units of the success
  tolerance).
- `rollout` runs a `Policy` on a benchmark. `audit` runs the reference policies over many seeds and counts.
  Optional methods of a benchmark add policies: `rest_actions`, `straight_actions` (no planning), `best_actions`.
  `report` formats the counts and tests published model totals against them (Fisher's exact test, Holm-adjusted).
- Everything is batched over tasks (B). Recordings are padded to (episodes, frames, features).

## Conventions

- Plain numpy, type hints, shapes in docstrings, lines up to 120 characters.
- Every check needs a test where the right answer is known in advance: plant the flaw in `benchmarks/locks.py`.
- A benchmark whose training data has a held-out split marks it in `Recording.heldout`. No lookup uses those episodes,
  and the audit counts the tasks cut from them, and those whose episode has copies in training.
- An adapter needs tests against the original benchmark's own code or recordings, and against numbers that others
  published (see `tests/test_grid9.py` and `tests/test_tworoom.py`).
- Numbers in README.md come from `reports/*.json`, with six exceptions. Those on wm-eval's tasks come from
  `tests/test_tworoom.py`, those on the kinds of Cube tasks, on Cube's episodes and on the tasks of other papers from
  `tests/test_cube.py`, those on the kinds of Push-T tasks, its demonstrations and LeWM's 50 tasks from
  `tests/test_pusht.py`, those on CLEAR-LeWM's Reacher tasks and on Reacher's training data from
  `tests/test_reacher.py`, and those on CLEAR-LeWM's lists of tasks, random runs, held-out split and the wall in its
  Two-Room tasks from `tests/test_clear_lewm.py`. Those on goals 24 steps ahead are from larger samples, because 1,000
  tasks can be 3 points off: `TwoRoom(0, 100_000, 24)`, and `Cube(seed, 50, 24)`, `PushT(seed, 50, 24)` and
  `Reacher(seed, 50, 24)` for seeds 0 to 99, with random actions drawn from `default_rng([seed, 1])` in Reacher.
  Regenerate the reports and run the slow tests when the lookup or an adapter changes.
- `tests/test_readme.py` runs both Python examples in README.md, so keep them complete.

## Gotchas

- Scale features so that 1.0 is the success tolerance. Grid cells are 2 apart, so that neighbours never match.
- Distances in float32 lose matches when features span thousands of tolerances. Use float64 for states.
- `Distance` must put identical frames exactly 0 apart. Rounding errors in float32 used to decide ties between images,
  so the lookup's choices depended on the batch size, and counts could change by a task from run to run.
- Ties between recorded segments are common in small worlds. `Lookup` picks at random among those within `Lookup.TIE`.
  A fixed order is a hidden choice: on L4's published tasks, "first recorded wins" scored 90% and other orders 72-78%.
- `Lookup.search` skips episodes that cannot win. Its choices must stay those of the brute-force test, ties included.
- `benchmarks/cleanjepa_grid9/grid9_env.py` is an unmodified copy. Do not edit or format it.
- `Grid9PlanningWorld` draws its tasks from `seed` and its dynamics from `seed + 1`, so keep audit seeds far apart.
- Distant Grid9 goals (`Grid9(far=True)`, CleanJepa's `--far`) are slow to draw. CleanJepa redraws every task until all
  goals are 12 cells away, and on an empty board only 4% of draws are: 50 tasks take 2 to 7 seconds, 200 up to 30.
  Keep their tests to a few tasks.
- `lewm_tworoom/recording.npz` (3.4 MB) stands for LeWM's 12.8 GB file: `move` gives back its positions bit for bit.
  Keep the rules in float32 and in the same order of operations, or the hashes in `tests/test_tworoom.py` fail.
- Two-Room has two walls. `move` is LeWM's: only the agent's centre has to be level with the door. `slide` is
  CLEAR-LeWM's, for its moderate and strict protocols: the whole agent has to fit, and it slides along the wall. `slide`
  computes in float64 between positions in float32, in the order of CLEAR-LeWM's `resolve_motion`. That way its random
  runs go the same way to the last bit: `tests/clear_lewm.json` has a hash of where the agent was in each.
- Two-Room's training data was recorded with LeWM's wall. CLEAR-LeWM cuts its tasks from the pieces that its own wall
  allows as well: 5% of those that take 25 steps into the other room. Their actions still solve every task, but end up
  to 2 pixels from the goal. `recorded_solutions` also finds pieces that the new wall blocks (see `tworoom.py`).
- CLEAR-LeWM's strict Two-Room test also wants a legal way through the door. With its wall there is no other way into
  the goal's room, so `success` checks only the distance and the room.
- Some Two-Room episodes start up to 7 pixels outside the border, which is at 21 and 203. So `clear` checks the border
  as well. Without that, CLEAR-LeWM's lists came out right by luck, but from 5 starts too many.
- Two-Room, Cube and Push-T count success only after a step (`start_counts = False`), like stable-worldmodel.
- stable-worldmodel put goals `offset - 1` steps ahead before version 0.1.0 (so probably in LeWM's paper), and `offset`
  since then.
- MuJoCo 3.7 changed how Cube's gripper moves. Versions 3.5 and 3.6 move like the published data, so make `reports/cube`
  with 3.5.0, which needs Python 3.13 or older. From 3.7 on, the tests allow a few other outcomes.
- After a step, MuJoCo reports where the hand was 2 ms earlier. `command` in `cube.py` has to start from that, like
  OGBench, or its targets for the motors differ from the recorded ones.
- `ogbench_cube/world.xml` and `tests/cube.npz` are made by `ogbench_cube/export.py` and `tests/make_cube.py`. Both
  scripts need ogbench 1.2.2, which needs Python 3.12 or older.
- Push-T's 18,685 episodes are 185 demonstrations, each replayed 101 times with noise. `Recording.copies` groups them,
  so that hiding the episode a task was cut from hides the other 100 replays too. Without that, all tasks stay leaked.
- pymunk 7.4 changed Push-T's physics slightly. Versions 6.11 to 7.3 replay the published data alike, so make
  `reports/pusht` with 7.3.1. From 7.4 on, the slow tests allow a few other outcomes.
- When stable-worldmodel sets Push-T to a state, it runs the physics for 10 ms: the agent moves on at its recorded
  speed. `Table` does the same. So the recorded actions miss 3% of goals 75 steps ahead, and `best possible` with them.
- `tests/pusht.npz` is made by `tests/make_pusht.py`, which needs stable-worldmodel 0.1.1 and pymunk 7.3 or older.
- Reacher's success counts after each of the two physics steps of an action, as in stable-worldmodel, which stops at the
  first one that reaches the goal. So passing through the goal is enough, and heading for it at full torque solves all.
- Reacher's state view counts each joint's speed as the angle it turns in `COAST` = 0.1 s. Counted over one step, a
  fifth of the recorded solutions found in other episodes miss the goal when replayed, so `recorded` would be too high.
- LeWM's paper says a Soft Actor-Critic policy collected Reacher's data. They are random actions: the first actions of
  its episodes are the first draws of stable-worldmodel's `RandomPolicy` with the seed of `collect_reacher.py`.
- stable-worldmodel counted Reacher's success within 0.1 radians from 11 to 16 March 2026, and 0.05 since then. The
  first version of LeWM's paper came out on 13 March.
- `benchmarks/dmcontrol_reacher/*.xml` are unmodified copies from dm_control. Do not edit or format them.
- `tests/reacher.npz` is made by `tests/make_reacher.py` from the cached training data.
- `reacher-strict` is CLEAR-LeWM's strict protocol: each action runs both physics steps, and the fingertip has to
  end two actions in a row within 1 cm of the goal's. Its goal view is the fingertip in a frame and in the one before,
  so that the lookup copies segments that stay at the goal for two steps. Test it against CLEAR-LeWM's
  `results/v1.0.0/runs`, not its `results/reference/reacher-strict-*`, which use an older definition.
- CLEAR-LeWM's random actions are stable-worldmodel's `RandomPolicy`, seeded like the list of tasks: one float32 draw
  of (100, A) actions per step from `default_rng(seed)`. `tests/test_clear_lewm.py` replays its 24 random runs task for
  task, so its 1 of 100 on strict Reacher with seed 0 is a rare draw, not a bug.
- CLEAR-LeWM's protocols (`benchmarks/clear_lewm.py`): `moderate` and `strict` are the ones its specification and its
  results cover, with lists in `manifests/v0.9` (the same as v0.5 and v0.8) for seeds 0, 1 and 42. Its top-level
  seed-42 lists of those two use older definitions. `clear-id`, `clear-standard` and `clear-hard` are older protocols
  with lists for seed 42 only and no published runs. They keep LeWM's test of success on Push-T and Reacher, whatever
  their `sustained_steps` says, and want 4 cm and 15 degrees, not up to the cube's symmetries, for 5 steps on Cube. On
  Two-Room they keep LeWM's wall and test, and `TwoRoom` does not have them.
- CLEAR-LeWM ran pymunk 7.2.0 and MuJoCo 3.8.1. Its random runs replay on every task of Two-Room, Push-T and Reacher,
  but with MuJoCo 4.1, 4 of its 600 Cube runs end differently: the hand knocks the cube about, and small differences
  grow.
- CLEAR-LeWM holds out episodes one by one (`clear_lewm.held_out`), so no Push-T demonstration is held out whole:
  every held-out task keeps 67 to 92 of the other 100 replays of its demonstration in training.
- Under the strict test, Cube's view describes the cube's orientation by the sum of the fourth tensor powers of its
  three axes, which its 24 symmetries do not change. Orientations less than 1 apart are within 15 degrees, but 1% of
  those within 15 degrees are farther apart: the lookup misses a few matches, never counts a wrong one.
- `scores/clear-lewm-v1.json` and `tests/clear_lewm.json` are made by `scores/make_clear_lewm.py` and
  `tests/make_clear_lewm.py` from a checkout of CLEAR-LeWM at v1.0.0.
- Run reports and slow tests one at a time. Their matrix products use every core, so jobs that run side by side slow
  each other down.

## Key Files

- @src/wmaudit/audit.py - rollouts, checks, flag limits
- @src/wmaudit/report.py - the Markdown report, comparison with published scores
- @src/wmaudit/policies.py - the lookup and the other reference policies
- @src/wmaudit/benchmark.py - the interface for new benchmarks
- @src/wmaudit/benchmarks/tworoom.py - adapter for LeWM's Two-Room, whose tasks are cut from training episodes.
  `tworoom-moderate` and `tworoom-strict` follow CLEAR-LeWM's protocols, with its wall
- @src/wmaudit/benchmarks/cube.py - adapter for LeWM's Cube, a robot arm in MuJoCo. Its tasks are cut the same way, or
  all start at the same frame: `cube-from-10` is a test of grasping
- @src/wmaudit/benchmarks/pusht.py - adapter for LeWM's Push-T, rebuilt on pymunk. Its tasks are cut from training
  episodes, which are replays of 185 demonstrations
- @src/wmaudit/benchmarks/reacher.py - adapter for LeWM's Reacher, the arm of the DeepMind Control Suite in MuJoCo. Its
  tasks are cut from training episodes of random actions, and their goals are joint angles. `reacher-strict` follows
  CLEAR-LeWM's strict protocol
- @src/wmaudit/benchmarks/grid9.py - adapter for CleanJepa's Grid9, with an exact solver. `grid9-l0-far` and the like
  have the distant goals of CleanJepa's `eval_plan.py --far`, on L0, L1, L2 and L4
- @scores/grid9-cleanjepa-2026-12-06.json - published totals of seven models (INTACT has two planners, so eight scores)
- @scores/tworoom-lewm-paper.json - scores read from the bars of Figure 6 in LeWM's paper
- @scores/cube-lewm-paper.json, @scores/pusht-lewm-paper.json and @scores/reacher-lewm-paper.json - the same for Cube,
  Push-T and Reacher
- @scores/reacher-strict-clear-lewm.json - LeWM's released model on CLEAR-LeWM's 300 strict Reacher tasks
- @scores/clear-lewm-v1.json - every model of CLEAR-LeWM v1.0.0 on its 300 moderate and strict tasks of Two-Room,
  Push-T, Reacher and Cube, task by task, for `--seeds 0 1 42`
- @src/wmaudit/benchmarks/clear_lewm.py - how CLEAR-LeWM draws tasks and holds out episodes. Two-Room, Push-T, Reacher
  and Cube take a `protocol`: `tworoom-strict`, `cube-moderate`, `reacher-clear-hard` and the like
- tests/wm_eval/tworoom.csv - 600 new Two-Room tasks, and how LeWM, random actions and an expert did on each of them in
  the original world (published by wm-eval)
