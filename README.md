# wmaudit

**Find out what a world-model benchmark really measures.**

World models such as LeWM and DINO-WM are scored by how often they reach a goal in a small simulated world. That number
means little on its own. In the Two-Room world, LeWM's paper shows 87% for LeWM and 0% for random actions. But random
actions solve 25% of those tasks, walking straight at the goal as if there were no wall solves 92%, and copying actions
from the training data solves all of them.

`wmaudit` runs policies that learn nothing on the same tasks, and answers:

| Question | How |
| --- | --- |
| Are tasks solved before they begin? | Tests every start |
| What does chance score? | Does nothing, then acts at random |
| Do the tasks take planning? | Heads straight for the goal as if nothing were in the way, if the benchmark says how |
| What does memory score? | Copies actions from the training data: [the lookup](#the-lookup). Where frames repeat exactly, also plans on the recorded moves |
| Are the answers in the training data? | Searches for a recorded way from start to goal within the budget |
| What is the best possible score? | Runs the benchmark's exact solver, if it has one |
| Which differences between models are real? | Computes what the number of tasks can tell apart |

Give it published scores as well, and it tests every model against these policies.

This is version 0.3. It comes with five real benchmarks: Two-Room, Cube, Push-T, Reacher and Grid9, and with the
stricter protocols that [CLEAR-LeWM](#clear-lewms-protocols) proposes for the first four. You can [run it](#use-it) on
those, or [on your own](#audit-your-own-benchmark).

## Two-Room

The simplest of [LeWM](https://github.com/lucas-maes/le-wm)'s four worlds is two rooms joined by a door. A task starts
at a random frame of the training data, and its goal is where the agent was 25 steps later. Getting within 16 pixels of
that point in 50 steps counts as solved.

| Policy | Solved |
| --- | ---: |
| Do nothing | 10% |
| Random actions | 25% |
| Straight to the goal, as if there were no wall | 92% |
| Lookup, images | 100% |
| Lookup, images, without the episode that the task was cut from | 100% |
| Lookup, images, with 100 of the 10,000 episodes | 99% |
| LeWM (published) | 87% |
| PLDM (published) | 97% |
| DINO-WM, GCBC, GCIQL and GCIVL (published) | 100% |

The reference policies ran on 1,000 tasks drawn the way LeWM draws them, the models on LeWM's 50.

- **Few tasks take planning.** In three out of four, the start and the goal are in the same room. No published score is
  clearly better than walking straight at the goal: 50 tasks are too few to tell 100% from 92%.
- **Memory is enough.** Every task is cut from a training episode, but the lookup does not need that episode. The other
  9,999 show it the way as well. LeWM scores clearly below the lookup.
- **Random actions cannot score 0%,** as they do in the paper's figure. Three of LeWM's 50 tasks are solved by any first
  step. On average, random actions solve 26% of the 50, as [a user of LeWM
  reported](https://github.com/lucas-maes/le-wm/issues/101).

50 tasks are too few to compare LeWM with walking straight. But [wm-eval](https://github.com/omelas-tech/wm-eval) ran
LeWM's released model on three sets of 200 new tasks, and published how each of them went. This is how many LeWM and
random actions solved there, and how many the other policies solve on the same tasks:

| Goals | Random actions | LeWM | Straight to the goal | Lookup, images | Lookup, true positions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25 steps ahead, as in LeWM's evaluation | 47 | 165 | 190 | 200 | 200 |
| 50 steps ahead, with a budget of 100 | 25 | 122 | 151 | 199 | 200 |
| Anywhere in the two rooms, with a budget of 100 | 16 | 68 | 127 | 162 | 197 |

- **LeWM does worse than walking straight,** in all three sets (p < 0.01). Images are enough for that, too: with
  positions read off the images, as the centre of the red dot, walking straight solves exactly the same tasks.
- **But LeWM does more than walk straight.** It solves 36 of the 132 tasks that walking straight fails. Random actions
  solve none of those.
- **Harder goals do not rule out memory.** They bring walking straight down, but a lookup that sees true positions still
  solves almost everything. A position has only two coordinates, and 920,809 recorded frames leave no gaps.

What LeWM finds hard is distance, not the wall. A single score hides that. Over all three sets, LeWM solves:

| Distance to the goal | Goal in the same room | Goal in the other room |
| --- | ---: | ---: |
| Less than 40 pixels | 110 of 112 | 25 of 26 |
| 40 to 80 pixels | 120 of 175 | 68 of 92 |
| More than 80 pixels | 13 of 65 | 19 of 130 |

Walking straight solves every task whose goal is in the same room.

This does not show that the models memorise, or that they cannot plan. LeWM's paper calls Two-Room its simplest world
and reports three others. But a score on Two-Room cannot tell planning from walking straight, or from memory. That holds
for [CLEAR-LeWM's stricter tasks](#clear-lewms-protocols) too, whose goals are all in the other room. The full report is
in [reports/tworoom.md](https://github.com/plouis01/wmaudit/blob/main/reports/tworoom.md).

## Cube

In another of LeWM's worlds, a robot arm moves a cube around on a table. The tasks are made as in Two-Room: start at a
random frame of the training data, and get the cube within 4 cm of where it was 25 steps later. The budget is 50 steps,
and the arm may end up anywhere.

| Policy | Solved |
| --- | ---: |
| Do nothing | 45% |
| Random actions | 48% |
| Straight to the goal, as if the hand held the cube | 85% |
| Lookup, true positions | 100% |
| Lookup, true positions, without the episode that the task was cut from | 100% |
| Lookup, true positions, with 100 of the 10,000 episodes | 91% |
| GCIVL (published) | 57% |
| PLDM and GCIQL (published) | 65% |
| LeWM (published) | 75% |
| GCBC (published) | 84% |
| DINO-WM (published) | 86% |

Again, the reference policies ran on 1,000 tasks and the models on LeWM's 50. LeWM's paper has nearly the same score for
random actions, 49%. But the comparison is not quite fair: the reference policies know exactly where the cube and the
hand are, while the models have to see it in images.

The tasks are of three kinds. This is how many of the 1,000 belong to each, and how many of those the policies solve:

| | Cube starts at its goal | Cube starts in the hand | Cube has to be grasped |
| --- | ---: | ---: | ---: |
| Tasks | 373 | 420 | 207 |
| Do nothing | 373 | 72 | 0 |
| Random actions | 372 | 109 | 1 |
| Straight to the goal | 373 | 420 | 53 |
| Lookup, without the task's own episode | 373 | 420 | 207 |

- **Few tasks take a grasp.** A model that cannot grasp at all can still solve 79%. Even among the others, there are 53
  where the open hand is already around the cube and only has to close. For a better test of grasping, see the last
  point of this list.
- **No model is clearly better than the straight line.** PLDM, GCIQL and GCIVL are clearly worse. For LeWM, 50 tasks are
  too few to tell. But [another paper](https://arxiv.org/abs/2611.00427) ran its released model on 250 tasks that were
  drawn the same way, and it solved 175. The straight line solves 207 of them (p = 0.001), and the lookup all 250.
- **Memory is enough.** In all but 4 of the 10,000 episodes, the arm goes through the same routine: it lifts the cube
  after about 30 steps, puts it down elsewhere, lifts it again after about 118 steps and puts it down where it was. So
  the episodes resemble each other, and 94% of tasks have a solution in an episode other than their own.
- **Goals farther ahead help little.** With goals 50 steps ahead and a budget of 100, the straight line still solves
  69%, and the lookup 95% without the task's own episode. With goals 75 steps ahead and a budget of 150, it is 81% and
  97%: the cube is then often back where it was, so 36% of tasks start solved.
- **Starting every task at step 10 of its episode makes it a test of grasping.** The hand is then still about 16 cm from
  the cube, and the goal is about 8 cm above it. So the cube has to be grasped in all but 10 of the 10,000 episodes.
  Random actions solve 0.2% of these tasks, and the straight line 0.1%. Memory is still enough: the lookup solves 99%
  without the task's own episode. This version is called `cube-from-10` here. To score a model on it, add [one
  line](https://github.com/lucas-maes/le-wm/issues/23) to LeWM's `eval.py`. The user who proposed that reports about 5%
  for LeWM, and even that may come from tasks that started solved (see [Limits](#limits)).

This does not show that the models memorise, or that they cannot grasp. But most of the tasks in LeWM's evaluation take
no grasp, and copying solves them all, so the score does not show the opposite either. The full report is in
[reports/cube.md](https://github.com/plouis01/wmaudit/blob/main/reports/cube.md).

## Push-T

In Push-T, another of LeWM's worlds, a round agent pushes a T-shaped block across a table. The tasks are made as in
Two-Room: start at a random frame of the training data, and bring the agent and the block to where they were 25 steps
later. Their positions together must come within 20 pixels of those, and the block's angle within 20 degrees. The
budget is 50 steps.

| Policy | Solved |
| --- | ---: |
| Do nothing | 0.3% |
| Random actions | 3% |
| Straight to the goal, as if there were no block | 38% |
| Lookup, true positions | 99.7% |
| Lookup, true positions, without the 101 replays of the task's demonstration | 63% |
| Lookup, true positions, with 10 of the 185 demonstrations | 32% |
| GCIQL (published) | 20% |
| GCIVL (published) | 33% |
| DINO-WM and GCBC (published) | 75% |
| PLDM (published) | 78% |
| DINO-WM with proprioception (published) | 92% |
| LeWM (published) | 96% |

Again, the reference policies ran on 1,000 tasks and the models on LeWM's 50. As in Cube, the reference policies know
exactly where the agent and the block are, while the models see images. LeWM's paper has a similar score for random
actions, 2%.

- **Every task is a piece of a demonstration that the models trained on 101 times.** The training data are 185
  demonstrations, each replayed 101 times with different noise, as PushT-Pro found. The lookup copies them and solves
  99.7%. LeWM's 96% is clearly below that.
- **Even without its demonstration, memory solves 63%.** The other 184 demonstrations contain a whole solution for only
  14% of tasks, but the lookup looks again after every step and strings pieces together. On LeWM's own 50 tasks, it
  solves 35 that way. LeWM's released model solves 45 ([on a Mac](https://github.com/lucas-maes/le-wm/issues/80)) to 49
  ([on a GPU](https://github.com/lucas-maes/le-wm/issues/62)) of them, which is clearly more (p = 0.02 for 45). So LeWM
  does more than this lookup can with the other demonstrations. Whether it does more than copy its own, this benchmark
  cannot tell.
- **A third of the tasks take no pushing.** In 340 of the 1,000, the block already starts where it has to be, and only
  the agent has to move. Heading straight for where the agent has to be solves 195 of those, and 180 of the other 660
  by pushing the block along on the way. The median task moves the block 25 pixels, on a table of 512, and turns it 11
  degrees.
- **Goals farther ahead make the other demonstrations less useful, but not the task's own.** With goals 50 steps ahead
  and a budget of 100, the straight line solves 8%, and the lookup without the task's demonstration 41%. With goals 75
  steps ahead and a budget of 150, it is 4% and 30%. With its demonstration, the lookup still solves 99% and 96%. The
  recorded actions themselves miss 3% of the most distant goals: when stable-worldmodel sets up a task, it runs the
  physics for 10 ms, so the agent starts a little off its recorded position.

This does not show that the models memorise. But every task is a piece of a demonstration that they trained on 101
times, so a score on Push-T cannot tell planning from remembering the demonstration.
[PushT-Pro](https://haddyalchaer.com/pusht-pro) proposes harder tasks for that. The full report is in
[reports/pusht.md](https://github.com/plouis01/wmaudit/blob/main/reports/pusht.md).

Since version 0.8.0, CleanJepa can score models on demonstrations that they never trained on. Its `train_wm.py` [holds
out whole demonstrations](https://github.com/HappyFox001/CleanJepa/pull/167) with `--val-group-key state` (a tenth of
them, by default), and its `eval_plan.py` then draws the tasks only from those, with `--held-out`. Such a score is to be
compared with the lookup that does not see the task's demonstration either (63%, with the other 184 demonstrations), not
with the full lookup (99.7%). CleanJepa's `eval_plan.py` [runs such a lookup
itself](https://github.com/HappyFox001/CleanJepa/pull/205) with `--held-out --lookup`: one that compares images and
copies only the demonstrations that the model trained on.

## Reacher

The last of LeWM's four worlds is the Reacher of the [DeepMind Control
Suite](https://github.com/google-deepmind/dm_control): an arm with two joints turns in a plane. The tasks are made as in
Two-Room: start at a random frame of the training data, and bring both joints within 0.05 radians (3 degrees) of the
angles they had 25 steps later. The budget is 50 steps. The target that the original Reacher is about plays no part.

| Policy | Solved |
| --- | ---: |
| Do nothing | 1% |
| Random actions | 12% |
| Straight to the goal, as if the arm could stop at once | 100% |
| Lookup, angles and speeds | 100% |
| Lookup, angles and speeds, without the episode that the task was cut from | 99.6% |
| Lookup, angles only, without the episode that the task was cut from | 98% |
| Lookup, angles and speeds, with 100 of the 10,000 episodes | 81% |
| PLDM and DINO-WM (published) | 79% |
| LeWM (published) | 87% |

Again, the reference policies ran on 1,000 tasks and the models on LeWM's 50. LeWM's paper has a similar score for
random actions, 11%. As in Cube and Push-T, the reference policies know the exact state, while the models see images.
Those show the angles of the joints, but not how fast they turn, so one of the lookups sees only the angles. The rebuilt
world matches the original: replayed with the same random numbers, CLEAR-LeWM's four runs of random actions end the
same way on all 400 of their tasks.

- **No task takes planning.** LeWM's evaluation checks for success after each of the two physics steps of an action, and
  stops as soon as both joints are within the tolerance. So the arm only has to pass through the goal, not stop there,
  and turning both joints toward their goal angles at full torque solves all 1,000 tasks. All three published scores are
  clearly below that. [CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM) ran LeWM's released model on 100 tasks
  drawn the same way, and it solved 87. Full torque solves all 100 (p < 0.001).
- **Memory is enough.** Every task is cut from a training episode, but the lookup does not need that episode: without
  it, the lookup still solves 99.6%. The other 9,999 episodes contain a whole solution for only 2.4% of tasks, but the
  lookup looks again after every step and strings pieces together. Seeing only the angles, and without the task's own
  episode, it solves 98%.
- **The training data come from random actions.** LeWM's paper says that a Soft Actor-Critic policy collected them. But
  the first actions of the first ten episodes are exactly the first draws of stable-worldmodel's random policy, seeded
  as in the script that collected the data, and all actions have the mean and spread of uniform random numbers.
- **Goals farther ahead change nothing.** With goals 50 steps ahead and a budget of 100, or 75 steps ahead and a budget
  of 150, full torque still solves all 1,000 tasks, and the lookup without the task's own episode 99.9%.
- **The stricter test takes braking, not planning.** CLEAR-LeWM's strict protocol, `reacher-strict` here, checks the
  fingertip only at the end of each action, and two actions in a row have to end with it within 1 cm of where the goal
  angles put it. Full torque then overshoots: it solves 225 of CLEAR-LeWM's 300 tasks, and LeWM, which solved 261 of
  them, solves 65 of the 75 that full torque misses. But heading for the goal and braking near it solves all 300, and
  all of 1,000 new tasks. The lookup solves 99.9% of those, and 99.7% without the task's own episode. Seeing only the
  angles, it solves 94.5%. Random actions solve 16%.

This does not show that the models cannot plan, or that they memorise. But full torque and copying each solve all 1,000
tasks here. Under the stricter test, heading for the goal and braking still solves all of them, and copying 99.9%. So a
score on LeWM's Reacher, strict or not, cannot show that a model plans. The full reports are in
[reports/reacher.md](https://github.com/plouis01/wmaudit/blob/main/reports/reacher.md) and
[reports/reacher-strict.md](https://github.com/plouis01/wmaudit/blob/main/reports/reacher-strict.md).

## CLEAR-LeWM's protocols

[CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM) makes LeWM's evaluation stricter. Its moderate protocol leaves
out the tasks that start solved, and cuts each task from another episode. In Two-Room, every goal is in the other room,
and the whole agent has to fit through the door, not just its centre. In Reacher, success is checked only when an action
ends. Its strict protocol asks for more: in Two-Room, the agent within 8 pixels of the goal, not 16, and in the goal's
room; in Push-T, the block alone within 10 pixels and 10 degrees, three steps in a row; in Reacher, the fingertip within
1 cm, two steps in a row; in Cube, the cube within 3 cm and 15 degrees, up to its symmetries, three steps in a row.
CLEAR-LeWM ran 15 models on three lists of 100 tasks for each world and protocol, and published how each task went:
LeWM's released model, twelve SADL+INTACT models (two kinds of training, three training seeds, two ways of planning),
GCBC Joint LeWM and DINOv2 No-Proprio LeWM. The last two have no Reacher model.

`wmaudit` draws the same lists with the same seeds (`pusht-strict --seeds 0 1 42` and the like), and all 24 come out
task for task. Replayed with the same random numbers, CLEAR-LeWM's random actions end the same way on 2,396 of their
2,400 tasks: the other four are Cube tasks, and CLEAR-LeWM ran another version of MuJoCo. So the 116 published scores
can be compared with the reference policies on the same tasks, task by task:

| World and protocol | Random actions | Straight to the goal | Lookup | Lookup, without the task's episode | LeWM | Best published |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-Room, moderate | 6% | 98% | 99% | 99.7% | 83% | 99.7% |
| Two-Room, strict | 1% | 97% | 99% | 99% | 51% | 99% |
| Push-T, moderate | 3% | 34% | 99.7% | 63% | 87% | 91% |
| Push-T, strict | 3% | 15% | 98% | 49% | 70% | 80% |
| Reacher, moderate | 9% | 99% | 100% | 100% | 80% | 99% |
| Reacher, strict | 12% | 100% | 100% | 100% | 87% | 99% |
| Cube, moderate | 17% | 75% | 100% | 100% | 50% | 100% |
| Cube, strict | 4% | 59% | 100% | 91% | 22% | 87% |

Each policy ran on the 300 tasks of each row, as did the models. In Push-T, the lookup without the task's episode does
without the 101 replays of its demonstration. In Reacher, heading straight for the goal brakes near it, because these
tests want an action to end at the goal. All the best published scores are SADL+INTACT's.

- **No published model is clearly better than copying.** On every protocol, the lookup solves 98% to 100%. Of the 116
  published scores, 70 are clearly below it, and none above. The lookup knows the exact state and the models see
  images, so this does not show that they memorise. But no score here can show that a model plans.
- **Two-Room takes next to no planning, though every goal is in the other room.** On 340 of the 600 tasks, the wall is
  in the way of the straight line. But an agent that heads straight for the goal slides along the wall, and nearly
  always into the door. That solves 98% and 97%, and LeWM, GCBC and DINOv2 are clearly below it. SADL+INTACT's models
  solve most of the 16 tasks where the agent gets stuck, but with so few of those, none is clearly above the straight
  line. The lookup needs no more than images here: comparing those, it solves 99.7% and 99% without the task's own
  episode.
- **Push-T's tasks take more than heading for the goal, but the replays give them away.** Heading straight for the goal
  solves 34% and 15%, and 13 of the 15 models are clearly better than that, under both protocols. Without the replays
  of the task's demonstration, the lookup solves 63% and 49%, less than the best models. But the models trained on
  those replays.
- **Reacher still takes no planning.** Heading for the goal and braking near it solves 99% and 100%, and no model is
  clearly better. Seeing only the joint angles, as images show them, the lookup still solves 96% and 92% without the
  task's own episode.
- **Cube tells the models apart.** SADL+INTACT's twelve models solve 99% to 100% of the moderate tasks and 84% to 87%
  of the strict ones, LeWM 50% and 22%. Closing the hand and moving it the way that the cube has to go solves 75% and
  59%: under both protocols, LeWM, GCBC and DINOv2 are clearly below that, and SADL+INTACT clearly above.
- **Holding out episodes hides Cube's and Reacher's tasks, but not Push-T's.** CLEAR-LeWM's older protocols
  `clear-standard` and `clear-hard` cut every task from the fifth of the episodes that they hold out of training. They
  hold out episodes one by one, so every Push-T task keeps 67 to 92 of the other 100 replays of its demonstration in
  training, and the lookup still solves 91% of both. In Reacher, these protocols keep LeWM's test: the lookup still
  solves all of their tasks, and heading for the goal at full torque 100% and 99.7%. In Cube, where they want the cube
  within 4 cm and 15 degrees of the goal for five steps in a row, the lookup solves 69% and 67%, and heading straight
  for it 59% and 57%. No model has published scores on these protocols.

The full reports are in [reports/clear-lewm.md](https://github.com/plouis01/wmaudit/blob/main/reports/clear-lewm.md) and
[reports/clear-lewm-held-out.md](https://github.com/plouis01/wmaudit/blob/main/reports/clear-lewm-held-out.md).

## Grid9

Grid9 is a suite of six 9x9 grid worlds from [CleanJepa](https://github.com/HappyFox001/CleanJepa). Seven models have
[published scores](https://huggingface.co/datasets/CleanJepa/results/tree/main/grid9/2026-12-06) on it, one of them with
two planners, which makes eight scores per level. On five of the six levels, none of those scores is clearly better than
a lookup that copies recorded moves by comparing images:

| Level | Random moves | Lookup, images | Lookup, true state | Lookup with planning, images | Best model | Scores clearly below / above the image lookup |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| L0 empty | 12% | 100% | 100% | 100% | 88% (DINO-WM) | 8 / 0 |
| L1 maze | 19% | 99.6% | 100% | 100% | 72% (INTACT, CEM) | 8 / 0 |
| L2 distractors | 19% | 24% | 100% | 19% | 62% (DINO-WM) | 1 / 1 |
| L3 pushing | 5% | 69% | 88% | 98% | 56% (INTACT, CEM) | 7 / 0 |
| L4 random slips | 10% | 90% | 91% | 100% | 86% (LpWM; INTACT, direct) | 2 / 0 |
| L5 hidden wind | 29% | 99.9% | 99.9% | 100% | 100% (INTACT, direct) | 7 / 0 |

Random moves and lookups ran on 1,000 fresh tasks per level, the models on CleanJepa's 50. "Clearly" means p < 0.05 in
an exact test, corrected for all 48 comparisons. The 10% for random moves on L4 is an unlucky draw: the exact chance on
those tasks is 13%.

- **Memory is enough because the worlds are small and the goals are near.** A board has at most 81 cells, goals are 12
  random moves away, and the training data has 60,000 frames. It contains a solution to over 99% of tasks on every level
  except L3 (61%).
- **Less data would not fix that.** With 10 episodes instead of 1,000, the true-state lookup still solves 65% to 88% on
  every level except L3, where it falls from 88% to 16%.
- **Planning on the recorded moves solves nearly all the rest.** A [lookup that also plans](#the-lookup) joins moves
  from different episodes. Comparing images, it solves 98% on L3 and every task on L0, L1, L4 and L5, and 40 of the 48
  scores are clearly below it. On L0, L1 and L4, it needs only 100 of the 1,000 episodes for that.
- **L2 is the exception.** Its flicker and drifting square defeat both image lookups: no two of its 60,000 recorded
  frames are alike. DINO-WM clearly beats them, and is the only model there that is clearly better than random moves.
- **50 tasks are few.** Two models must differ by about 28 points to be told apart reliably. Seeing a 10-point
  difference takes 392 tasks each.

Distant goals defeat the lookup that copies from images, but not the one that plans. Since version 0.7.0, CleanJepa has
a setting for them: `eval_plan.py --far` puts every goal 200 random moves from its start and at least 12 cells away,
with a budget of 16 moves instead of 25 on L0. These tasks are `grid9-far` here. Of 1,000 per level, the policies that
learn nothing solve:

| Level | Lookup, images | Lookup, true state | Lookup with planning, images | Lookup with planning, true state | Best possible |
| --- | ---: | ---: | ---: | ---: | ---: |
| L0 empty | 18.5% | 99.7% | 100% | 100% | 100% |
| L1 maze | 10.1% | 31.3% | 97.5% | 97.5% | 97.5% |
| L2 distractors | 0% | 31.9% | 0% | 97.5% | 97.5% |
| L4 random slips | 19.0% | 33.4% | 97.4% | 97.4% | 97.8% |

- **On L0, L1 and L4, memory is still enough for a policy that plans.** The training data has every move from every
  cell, so planning on those does as well as the exact solver. On L1 and L2, the other goals are more than 25 moves
  away. L0 does not even take planning: nothing is in the way, so moving toward the goal at every step is enough.
- **L2 takes more than that: seeing where the agent is.** No two of its images are alike, so neither image lookup has
  anything to go by. With the true state, planning on the recorded moves is enough there too, so the audit flags L2 as
  well.

CleanJepa leaves out L3, where a random walk rarely moves the block 12 cells, and L5, where the lookup still solves
almost every task. The full report is in
[reports/grid9-far.md](https://github.com/plouis01/wmaudit/blob/main/reports/grid9-far.md).

This does not show that the models memorise, or that Grid9 is a bad benchmark. Grid9 is a small diagnostic, it draws
fresh tasks, its notes say how noisy 50 tasks are, and each model was trained once per level, for 10 epochs. It does
show that a score on the near goals cannot tell planning from memory. And a score on the distant ones cannot tell a
model that has learned the rules from one that remembers every move and plans on them. The full report is in
[reports/grid9.md](https://github.com/plouis01/wmaudit/blob/main/reports/grid9.md).

The image lookup is now part of CleanJepa's own evaluation as well. Since version 0.5.1, its `eval_plan.py` [reports
it](https://github.com/HappyFox001/CleanJepa/pull/118) next to random moves if you pass the training file with `--data`.
It copies and does not plan, so with `--far` it understates what memory can do.

## Use it

You need Python 3.10 or later:

```bash
pip install wmaudit
```

```bash
wmaudit tworoom --runs 2
```

That prints a report on 100 tasks of Two-Room in about a minute. There is no data to download: LeWM's 12.8 GB of
training data fit in 3.4 MB here, because the positions and images can be computed from the actions. For other goals and
budgets, put both in the name: `tworoom-50-100` has goals 50 steps ahead and a budget of 100 steps.

Cube needs MuJoCo as well, and 4 GB of memory:

```bash
pip install "wmaudit[cube]"
```

```bash
wmaudit cube --runs 2
```

The first time, that reads 370 MB of LeWM's training data from [Hugging
Face](https://huggingface.co/datasets/galilai-group/ogb_cube_single) and keeps them in `~/.cache/wmaudit`. Then it takes
about a minute, too. Names such as `cube-50-100` work as well, and `cube-from-10` starts every task at step 10 of its
episode.

Push-T needs pymunk, and 4 GB of memory as well:

```bash
pip install "wmaudit[pusht]"
```

```bash
wmaudit pusht --runs 2
```

The first time, that reads 100 MB of LeWM's training data from [Hugging
Face](https://huggingface.co/datasets/galilai-group/lewm-pusht) and keeps 84 MB of them in `~/.cache/wmaudit`. Then it
takes about 2 minutes. Names such as `pusht-50-100` work as well.

Reacher needs MuJoCo, like Cube, and 4 GB of memory as well:

```bash
pip install "wmaudit[reacher]"
```

```bash
wmaudit reacher --runs 2
```

The first time, that reads 64 MB of LeWM's training data from [a copy on Hugging
Face](https://huggingface.co/datasets/fracapuano/lewm-reacher) and keeps 48 MB of them in `~/.cache/wmaudit`. Then it
takes about a minute and a half. Names such as `reacher-50-100` work as well.

These four worlds also take CLEAR-LeWM's protocols: `tworoom-strict`, `pusht-moderate` and the like. All but Two-Room
take its older ones too, such as `reacher-clear-hard`. Each seed draws a list of 100 tasks as CLEAR-LeWM does: seeds 0,
1 and 42 give the lists in its `manifests/v0.9` for `moderate` and `strict`, and seed 42 those of its older protocols.

Grid9 needs CleanJepa:

```bash
pip install "wmaudit[grid9]"
```

```bash
wmaudit grid9-l0
```

`grid9-l0-far`, `grid9-l1-far`, `grid9-l2-far` and `grid9-l4-far` have the distant goals of CleanJepa's `--far`, and
`grid9-far` runs all four.

These commands wrote the nine full reports. Most of them read the `scores` folder, so run them in a clone of this
repository. On an Apple M2, they take about 60, 80, 150, 120, 16, 55, 30, 13 and 11 minutes:

```bash
wmaudit tworoom tworoom-50-100 tworoom-75-150 --sizes 10 30 100 300 1000 --scores scores/tworoom-lewm-paper.json --out reports/tworoom
```

```bash
wmaudit cube cube-from-10 cube-50-100 cube-75-150 --sizes 10 30 100 300 1000 --scores scores/cube-lewm-paper.json --out reports/cube
```

```bash
wmaudit pusht pusht-50-100 pusht-75-150 --sizes 101 303 1010 3030 10100 --scores scores/pusht-lewm-paper.json --out reports/pusht
```

```bash
wmaudit reacher reacher-50-100 reacher-75-150 --sizes 10 30 100 300 1000 --scores scores/reacher-lewm-paper.json --out reports/reacher
```

```bash
wmaudit reacher-strict --runs 10 --sizes 10 30 100 300 1000 --scores scores/reacher-strict-clear-lewm.json --out reports/reacher-strict
```

```bash
wmaudit tworoom-moderate tworoom-strict pusht-moderate pusht-strict reacher-moderate reacher-strict cube-moderate cube-strict --seeds 0 1 42 --scores scores/clear-lewm-v1.json --out reports/clear-lewm
```

```bash
wmaudit pusht-clear-standard pusht-clear-hard reacher-clear-standard reacher-clear-hard cube-clear-standard cube-clear-hard --seeds 0 1 42 --out reports/clear-lewm-held-out
```

```bash
wmaudit grid9 --sizes 10 20 50 100 200 500 --scores scores/grid9-cleanjepa-2026-12-06.json --out reports/grid9
```

```bash
wmaudit grid9-far --out reports/grid9-far
```

The Cube report was made with MuJoCo 3.5.0, because its physics match the published data. To get the same numbers,
install `mujoco==3.5.0`, which needs Python 3.13 or older. From version 3.7 on, about 1 run in 200 ends differently.
The Push-T report was made with pymunk 7.3.1 for the same reason, so install `pymunk==7.3.1` to get its numbers. From
version 7.4 on, about 1 run in 8,000 ends differently. The two reports on CLEAR-LeWM's protocols were made with MuJoCo
4.1.0 and pymunk 7.4.0. CLEAR-LeWM ran MuJoCo 3.8.1 and pymunk 7.2.0, but its random runs end the same way here on all
but 4 of 2,400 tasks.

A file of published scores says how many tasks each model solved:

```json
{"tasks": 50, "solved": {"grid9-l0": {"LeWM": 16, "DINO-WM": 44}}}
```

If the benchmark can draw the published tasks, the file can also give the seeds that draw them, one run each, and for
each model a string of ones and zeros: how each task went, in the order that those seeds draw them. An audit with the
same `--seeds` then compares each model with the reference policies task by task, with McNemar's exact test.
[scores/clear-lewm-v1.json](https://github.com/plouis01/wmaudit/blob/main/scores/clear-lewm-v1.json) is such a file.

## The lookup

For every task, the lookup scans all recorded segments that fit in the steps left. It picks the one that starts closest
to the current state and ends closest to the goal, plays its first action, and looks again. It has no model and knows no
rules. It comes in one version per view of the world: `state` compares true states, which amounts to perfect perception,
and `pixels` compares images, which is what most world models get.

If the lookup scores 80%, a model that scores 70% may still understand its world, but this benchmark cannot show it.

Where recorded frames repeat exactly, as in a grid world, there is also a `lookup with planning`. It takes identical
frames as one state, counts where each recorded action led from there, and plays the action that gives the best chance
of reaching the goal within the steps left. It learns nothing either: it knows only the recorded moves, and acts at
random where they show no way to the goal. If this one scores 80%, a model that scores 70% may well be planning, but the
benchmark cannot show that it knows more than the moves in its training data.

## Audit your own benchmark

Describe the tasks and the training data in one class. This one is complete; save it as `mine.py`:

```python
import numpy as np
from wmaudit import Benchmark, Recording, View

TOLERANCE = 0.05


def record(episodes=200, frames=50):
    """Your training data: here, random walks in the unit square."""
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (episodes, frames, 2))
    positions = np.empty_like(actions)
    positions[:, 0] = rng.random((episodes, 2))
    for t in range(1, frames):
        positions[:, t] = np.clip(positions[:, t - 1] + 0.1 * actions[:, t - 1], 0, 1)
    features = positions / TOLERANCE  # A distance below 1 means "close enough to count".
    return Recording(actions, np.full(episodes, frames), {"state": View(features, features)})


class Point(Benchmark):
    """Move a point to within 0.05 of a goal in 10 steps."""

    name, budget, recording = "point", 10, record()

    def __init__(self, seed):
        self.start, self.target = np.random.default_rng(seed).random((2, 50, 2))
        self.source = np.full(50, -1)  # No task was cut from the training data.

    def reset(self):
        self.position = self.start.copy()

    def state(self, view):
        return self.position / TOLERANCE

    def goal(self, view):
        return self.target / TOLERANCE

    def success(self):
        return np.linalg.norm(self.position - self.target, axis=1) < TOLERANCE

    def step(self, actions, active):
        self.position[active] = np.clip(self.position + 0.1 * actions, 0, 1)[active]

    def random_actions(self, rng):
        return rng.uniform(-1, 1, (50, 2))
```

```bash
wmaudit mine:Point
```

The audit even finds a flaw in this example: about 1% of its tasks start at their goal. Three optional methods add to
the report: `rest_actions` for a do-nothing score, `straight_actions` for walking straight at the goal and
`best_actions` for the ceiling. If some training episodes are replays of others, pass `copies` to `Recording`: hiding
the episode that a task was cut from then hides its replays too. If the frames of your world repeat exactly, as in a
grid, set `discrete = True`, and the audit also runs the [lookup with planning](#the-lookup). See
[benchmark.py](https://github.com/plouis01/wmaudit/blob/main/src/wmaudit/benchmark.py) for the interface and
[tworoom.py](https://github.com/plouis01/wmaudit/blob/main/src/wmaudit/benchmarks/tworoom.py) for a real adapter.

## Score your own model

Wrap it in a class with two methods, and it gets the same tasks as the reference policies. This one does nothing yet:

```python
from functools import partial

from wmaudit import audit
from wmaudit.benchmarks.grid9 import Grid9


class MyModel:
    def start(self, bench):
        """Called once per run, after the tasks are reset."""
        self.goals = bench.tasks.goal_frames()  # (50, 3, 72, 72) uint8 images. Encode them here.

    def act(self, bench, active, steps_left):
        """Return one move per task. Tasks that are no longer `active` are ignored."""
        frames = bench.tasks.render()  # (50, 3, 72, 72) uint8 images of the current states.
        return bench.rest_actions()  # (50, 2) moves. Plan from `frames` to `self.goals` here.


result = audit(partial(Grid9, "l0"), seeds=range(1000, 21000, 1000), policies={"my model": MyModel()})
for policy in result.solved:
    print(f"{policy}: {result.rate(policy):.1%}")
```

In Two-Room, the images are `render(bench.position)` and `render(bench.target)`, with `render` from
`wmaudit.benchmarks.tworoom`. To score a model only on the 50 tasks that LeWM uses, call `rollout(TwoRoom(42),
MyModel())`.

## Limits

- The lookup is one simple kind of memory. A high score proves that memory is enough; a low score does not prove that it
  is not. Grid9's distant goals show how far off it can be: on L1, copying solves 10% from images, and planning on the
  same recorded moves 97.5%. The lookup with planning needs frames that repeat exactly, so only Grid9 has it. The
  `pixels` version compares small thumbnails (in Grid9, the mean colour of each cell; in Two-Room, the mean
  brightness of each patch of 14x14 pixels), so noise in the image defeats it.
- Cube, Push-T and Reacher have no images here: the recorded ones take another 19 GB, 14 GB and 17 GB, and `wmaudit` has
  only the parts of the worlds that matter for their physics. So there is no image lookup, and the reference policies
  know more than the published models. In Reacher, the lookup on angles only comes closest: a frame does not show how
  fast the joints turn either.
- Intervals cover the luck of drawing tasks, not the luck of training a model. Most published scores come from one
  training run.
- The limits that raise a flag are judgement calls. They are at the top of
  [audit.py](https://github.com/plouis01/wmaudit/blob/main/src/wmaudit/audit.py).
- The library behind LeWM put goals 24 steps ahead instead of 25 before its version 0.1.0, so the paper's scores
  probably belong to slightly nearer goals. That changes little: random actions then solve 27% in Two-Room, 49% in Cube,
  4% in Push-T and 12% in Reacher, and the straight line 93%, 86%, 40% and 99.9%. It matters more if every task of Cube
  starts at step 10: with the nearer goals, 5% of them start solved. LeWM's 5% were reported before that version, so
  they may be just those.
- The same library counted Reacher's success within 0.1 radians, twice today's tolerance, from 11 to 16 March 2026. The
  first version of LeWM's paper came out on 13 March. With today's tolerance, LeWM's released model solved 87 of
  CLEAR-LeWM's 100 tasks, close to the paper's 87%.

## Related work

- [wm-eval](https://github.com/omelas-tech/wm-eval) pins down evaluation protocols for LeWM on Two-Room, with a random
  floor, an expert ceiling and confidence intervals. It does not test for memory.
- [Singh](https://arxiv.org/abs/2608.10145) reproduces LeWM on Two-Room and shows how much the score depends on the way
  goals are drawn: with goals 100 steps ahead, LeWM's released model solves 14%. The paper has no baseline that walks
  straight or copies.
- [Hara and Suzuki](https://arxiv.org/abs/2610.01224) train LeWM again, and also score it on only those Cube tasks that
  do not start solved. It solves 50% of them, and 69% of all tasks. Here, the straight line solves 75% and 85%.
- [Bhosikar et al.](https://arxiv.org/abs/2611.00427) mislead LeWM with altered goal images. They report that 73% of
  Cube's tasks start solved. That is the count without the cube's height. With it, as in LeWM's evaluation, it is 37%.
- [CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM) reruns LeWM's released models and others on fixed lists of
  tasks, and publishes how each task went. It also proposes stricter tests, which `wmaudit` follows: see
  [above](#clear-lewms-protocols).
- [PushT-Pro](https://haddyalchaer.com/pusht-pro) reports that a lookup solves 90% of the 50 Push-T tasks it ran LeWM
  on, and found the 101 replays of each demonstration. It proposes harder tasks, with distant goals and training data
  from a scripted explorer. The idea for this tool comes from its lookup.

## Contribute

Is a number here wrong, or is a benchmark missing? Please open an issue. To change the code, install it from a clone and
run the tests, which take 2 minutes:

```bash
pip install -e ".[grid9,cube,pusht,reacher,test]"
```

```bash
pytest
```

## Licence

[MIT](https://github.com/plouis01/wmaudit/blob/main/LICENSE). These parts come from other projects, which are under
the MIT licence as well:

- `src/wmaudit/benchmarks/cleanjepa_grid9` and the Grid9 scores: CleanJepa
- `src/wmaudit/benchmarks/lewm_tworoom` and `tests/tworoom_images.npz`: [LeWM's data for
  Two-Room](https://huggingface.co/datasets/quentinll/lewm-tworooms)
- `tests/cube.npz`: [LeWM's data for Cube](https://huggingface.co/datasets/galilai-group/ogb_cube_single)
- `tests/pusht.npz`: [LeWM's data for Push-T](https://huggingface.co/datasets/galilai-group/lewm-pusht)
- `tests/reacher.npz`: [LeWM's data for Reacher](https://huggingface.co/datasets/quentinll/lewm-reacher), from [a
  copy](https://huggingface.co/datasets/fracapuano/lewm-reacher)
- `scores/clear-lewm-v1.json`, `scores/reacher-strict-clear-lewm.json` and `tests/clear_lewm.json`:
  [CLEAR-LeWM](https://github.com/DavidSunok/CLEAR-LeWM)
- `src/wmaudit/benchmarks/ogbench_cube`: [OGBench](https://github.com/seohongpark/ogbench). The robot in it comes from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), and is under BSD licences instead
- `src/wmaudit/benchmarks/dmcontrol_reacher`: [the DeepMind Control
  Suite](https://github.com/google-deepmind/dm_control), under the Apache licence 2.0 instead
- `tests/wm_eval`: wm-eval

The Two-Room, Cube, Push-T and Reacher scores were read from a figure in [LeWM's
paper](https://arxiv.org/abs/2603.19312).
