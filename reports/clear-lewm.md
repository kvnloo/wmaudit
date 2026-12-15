# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode and copies hidden) | Lookup (state, own episode hidden) | Lookup (pose) | Lookup (pose, own episode hidden) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| pusht-moderate | 0.0% | 3.0% | 33.7% | 99.7% | 63.3% | n/a | n/a | n/a | 99.7% | 100.0% | lookup, recorded solutions, tasks cut from training, number of tasks |
| pusht-strict | 0.3% | 3.3% | 15.0% | 98.3% | 49.0% | n/a | n/a | n/a | n/a | 88.0% | lookup, recorded solutions, tasks cut from training, number of tasks |
| reacher-moderate | 2.0% | 8.7% | 98.7% | 100.0% | n/a | 100.0% | 99.7% | 96.3% | 100.0% | 100.0% | floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| reacher-strict | 3.0% | 12.0% | 100.0% | 100.0% | n/a | 100.0% | 97.0% | 92.0% | n/a | 82.7% | floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| cube-moderate | 11.3% | 17.3% | 75.3% | 100.0% | n/a | 100.0% | n/a | n/a | 100.0% | 100.0% | floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| cube-strict | 8.0% | 4.3% | 58.7% | 100.0% | n/a | 91.0% | n/a | n/a | n/a | 87.0% | floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |

How the 86 published model scores compare with them. Better and worse mean p < 0.05 in McNemar's exact test, which compares them task by task on the same tasks, after Holm's correction for 86 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 81 | 5 | 0 |
| Against straight to the goal | 50 | 18 | 18 |
| Against lookup (state) | 0 | 24 | 62 |
| Against lookup (pose) | 0 | 17 | 9 |

## pusht-moderate

3 runs of 100 tasks, budget of 50 steps, 18,685 training episodes (2,336,736 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 1.3 |
| Random actions | 3.0% | 1.6 to 5.6 |
| Straight to the goal | 33.7% | 28.6 to 39.2 |
| Lookup (state) | 99.7% | 98.1 to 99.9 |
| Lookup (state, own episode and copies hidden) | 63.3% | 57.7 to 68.6 |
| Best possible | 99.7% | 98.1 to 99.9 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 3.0%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 33.7%. At most the other 66.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 99.7% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode and its copies, 19.7% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 99.7%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 3.0% | Against straight to the goal, 33.7% | Against lookup (state), 99.7% |
| --- | ---: | --- | --- | --- |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 91% | +88 points, better (p < 0.001) | +57 points, better (p < 0.001) | -9 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 91% | +88 points, better (p < 0.001) | +57 points, better (p < 0.001) | -9 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 90% | +87 points, better (p < 0.001) | +56 points, better (p < 0.001) | -10 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Guarded A | 89% | +86 points, better (p < 0.001) | +55 points, better (p < 0.001) | -11 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Guarded A | 88% | +85 points, better (p < 0.001) | +54 points, better (p < 0.001) | -12 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3072, Direct | 87% | +84 points, better (p < 0.001) | +54 points, better (p < 0.001) | -12 points, worse (p < 0.001) |
| LeWM | 87% | +84 points, better (p < 0.001) | +53 points, better (p < 0.001) | -13 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Direct | 87% | +84 points, better (p < 0.001) | +53 points, better (p < 0.001) | -13 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3073, Direct | 87% | +84 points, better (p < 0.001) | +53 points, better (p < 0.001) | -13 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Guarded A | 86% | +83 points, better (p < 0.001) | +52 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Direct | 86% | +83 points, better (p < 0.001) | +52 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Direct | 86% | +83 points, better (p < 0.001) | +52 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Direct | 85% | +82 points, better (p < 0.001) | +52 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| DINOv2 No-Proprio LeWM | 7% | +4 points, unclear (p = 0.096) | -26 points, worse (p < 0.001) | -92 points, worse (p < 0.001) |
| GCBC Joint LeWM | 5% | +2 points, unclear (p = 0.57) | -28 points, worse (p < 0.001) | -94 points, worse (p < 0.001) |

## pusht-strict

3 runs of 100 tasks, budget of 50 steps, 18,685 training episodes (2,336,736 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.3% | 0.1 to 1.9 |
| Random actions | 3.3% | 1.8 to 6.0 |
| Straight to the goal | 15.0% | 11.4 to 19.5 |
| Lookup (state) | 98.3% | 96.2 to 99.3 |
| Lookup (state, own episode and copies hidden) | 49.0% | 43.4 to 54.6 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 3.3%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 15.0%. At most the other 85.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 98.3% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 88.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode and its copies, 6.0% still have a recorded solution. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 3.3% | Against straight to the goal, 15.0% | Against lookup (state), 98.3% |
| --- | ---: | --- | --- | --- |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 80% | +77 points, better (p < 0.001) | +65 points, better (p < 0.001) | -18 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3072, Direct | 77% | +73 points, better (p < 0.001) | +62 points, better (p < 0.001) | -22 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 77% | +73 points, better (p < 0.001) | +62 points, better (p < 0.001) | -22 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3073, Direct | 77% | +73 points, better (p < 0.001) | +62 points, better (p < 0.001) | -22 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Guarded A | 76% | +73 points, better (p < 0.001) | +61 points, better (p < 0.001) | -22 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Direct | 76% | +72 points, better (p < 0.001) | +61 points, better (p < 0.001) | -23 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 75% | +72 points, better (p < 0.001) | +60 points, better (p < 0.001) | -23 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Direct | 75% | +71 points, better (p < 0.001) | +60 points, better (p < 0.001) | -24 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Direct | 74% | +70 points, better (p < 0.001) | +59 points, better (p < 0.001) | -25 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Guarded A | 73% | +70 points, better (p < 0.001) | +58 points, better (p < 0.001) | -25 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Direct | 72% | +69 points, better (p < 0.001) | +57 points, better (p < 0.001) | -26 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Guarded A | 71% | +68 points, better (p < 0.001) | +56 points, better (p < 0.001) | -27 points, worse (p < 0.001) |
| LeWM | 70% | +67 points, better (p < 0.001) | +55 points, better (p < 0.001) | -28 points, worse (p < 0.001) |
| DINOv2 No-Proprio LeWM | 9% | +5 points, better (p = 0.022) | -6 points, unclear (p = 0.24) | -90 points, worse (p < 0.001) |
| GCBC Joint LeWM | 7% | +4 points, unclear (p = 0.14) | -8 points, unclear (p = 0.08) | -91 points, worse (p < 0.001) |

## reacher-moderate

3 runs of 100 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 2.0% | 0.9 to 4.3 |
| Random actions | 8.7% | 6.0 to 12.4 |
| Straight to the goal | 98.7% | 96.6 to 99.5 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 98.7 to 100.0 |
| Lookup (pose) | 99.7% | 98.1 to 99.9 |
| Lookup (pose, own episode hidden) | 96.3% | 93.6 to 97.9 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 8.7%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 98.7%. At most the other 1.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 99.7% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 2.7% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 8.7% | Against straight to the goal, 98.7% | Against lookup (state), 100.0% | Against lookup (pose), 99.7% |
| --- | ---: | --- | --- | --- | --- |
| SADL+INTACT task-specific, training seed 3073, Direct | 99% | +90 points, better (p < 0.001) | +0 points, unclear (p = 1) | -1 points, unclear (p = 1) | -1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3072, Direct | 98% | +90 points, better (p < 0.001) | +0 points, unclear (p = 1) | -2 points, unclear (p = 1) | -1 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3074, Direct | 97% | +89 points, better (p < 0.001) | -1 points, unclear (p = 1) | -3 points, unclear (p = 0.18) | -2 points, unclear (p = 0.59) |
| SADL+INTACT joint, training seed 3073, Direct | 97% | +88 points, better (p < 0.001) | -2 points, unclear (p = 1) | -3 points, unclear (p = 0.094) | -3 points, unclear (p = 0.34) |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 96% | +88 points, better (p < 0.001) | -2 points, unclear (p = 0.83) | -4 points, worse (p = 0.024) | -3 points, unclear (p = 0.11) |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 96% | +87 points, better (p < 0.001) | -3 points, unclear (p = 0.49) | -4 points, worse (p = 0.0063) | -4 points, worse (p = 0.0093) |
| SADL+INTACT task-specific, training seed 3074, Direct | 95% | +86 points, better (p < 0.001) | -4 points, unclear (p = 0.24) | -5 points, worse (p = 0.0017) | -5 points, worse (p = 0.0093) |
| SADL+INTACT joint, training seed 3072, Direct | 95% | +86 points, better (p < 0.001) | -4 points, unclear (p = 0.19) | -5 points, worse (p < 0.001) | -5 points, worse (p = 0.0055) |
| SADL+INTACT joint, training seed 3072, Guarded A | 92% | +83 points, better (p < 0.001) | -7 points, worse (p = 0.0034) | -8 points, worse (p < 0.001) | -8 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Guarded A | 91% | +82 points, better (p < 0.001) | -8 points, worse (p < 0.001) | -9 points, worse (p < 0.001) | -9 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Guarded A | 90% | +81 points, better (p < 0.001) | -9 points, worse (p < 0.001) | -10 points, worse (p < 0.001) | -10 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 90% | +81 points, better (p < 0.001) | -9 points, worse (p < 0.001) | -10 points, worse (p < 0.001) | -10 points, worse (p < 0.001) |
| LeWM | 80% | +71 points, better (p < 0.001) | -19 points, worse (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) |

## reacher-strict

3 runs of 100 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 3.0% | 1.6 to 5.6 |
| Random actions | 12.0% | 8.8 to 16.2 |
| Straight to the goal | 100.0% | 98.7 to 100.0 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 98.7 to 100.0 |
| Lookup (pose) | 97.0% | 94.4 to 98.4 |
| Lookup (pose, own episode hidden) | 92.0% | 88.4 to 94.6 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 12.0%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 97.0% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 82.7% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 1.7% still have a recorded solution. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 12.0% | Against straight to the goal, 100.0% | Against lookup (state), 100.0% | Against lookup (pose), 97.0% |
| --- | ---: | --- | --- | --- | --- |
| SADL+INTACT joint, training seed 3074, Direct | 99% | +87 points, better (p < 0.001) | -1 points, unclear (p = 1) | -1 points, unclear (p = 1) | +2 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3074, Direct | 99% | +87 points, better (p < 0.001) | -1 points, unclear (p = 0.83) | -1 points, unclear (p = 1) | +2 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3072, Direct | 98% | +86 points, better (p < 0.001) | -2 points, unclear (p = 0.56) | -2 points, unclear (p = 1) | +1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3073, Direct | 98% | +86 points, better (p < 0.001) | -2 points, unclear (p = 0.56) | -2 points, unclear (p = 1) | +1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 98% | +86 points, better (p < 0.001) | -2 points, unclear (p = 0.34) | -2 points, unclear (p = 0.59) | +1 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3072, Direct | 98% | +86 points, better (p < 0.001) | -2 points, unclear (p = 0.23) | -2 points, unclear (p = 0.33) | +1 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3073, Direct | 98% | +86 points, better (p < 0.001) | -2 points, unclear (p = 0.23) | -2 points, unclear (p = 0.33) | +1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 97% | +85 points, better (p < 0.001) | -3 points, unclear (p = 0.13) | -3 points, unclear (p = 0.18) | +0 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3074, Guarded A | 95% | +83 points, better (p < 0.001) | -5 points, worse (p = 0.0024) | -5 points, worse (p = 0.0033) | -2 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3072, Guarded A | 95% | +83 points, better (p < 0.001) | -5 points, worse (p < 0.001) | -5 points, worse (p < 0.001) | -2 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3073, Guarded A | 95% | +83 points, better (p < 0.001) | -5 points, worse (p < 0.001) | -5 points, worse (p < 0.001) | -2 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 94% | +82 points, better (p < 0.001) | -6 points, worse (p < 0.001) | -6 points, worse (p < 0.001) | -3 points, unclear (p = 1) |
| LeWM | 87% | +75 points, better (p < 0.001) | -13 points, worse (p < 0.001) | -13 points, worse (p < 0.001) | -10 points, worse (p < 0.001) |

## cube-moderate

3 runs of 100 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 11.3% | 8.2 to 15.4 |
| Random actions | 17.3% | 13.5 to 22.0 |
| Straight to the goal | 75.3% | 70.2 to 79.9 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (state, own episode hidden) | 100.0% | 98.7 to 100.0 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 17.3%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 75.3%. At most the other 24.7% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 91.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 17.3% | Against straight to the goal, 75.3% | Against lookup (state), 100.0% |
| --- | ---: | --- | --- | --- |
| SADL+INTACT joint, training seed 3072, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3073, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3074, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3072, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3073, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3074, Direct | 100% | +83 points, better (p < 0.001) | +25 points, better (p < 0.001) | +0 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3073, Guarded A | 99% | +82 points, better (p < 0.001) | +24 points, better (p < 0.001) | -1 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3074, Guarded A | 99% | +82 points, better (p < 0.001) | +24 points, better (p < 0.001) | -1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 99% | +82 points, better (p < 0.001) | +24 points, better (p < 0.001) | -1 points, unclear (p = 1) |
| SADL+INTACT joint, training seed 3072, Guarded A | 99% | +82 points, better (p < 0.001) | +24 points, better (p < 0.001) | -1 points, unclear (p = 1) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 99% | +82 points, better (p < 0.001) | +24 points, better (p < 0.001) | -1 points, unclear (p = 1) |
| LeWM | 50% | +33 points, better (p < 0.001) | -25 points, worse (p < 0.001) | -50 points, worse (p < 0.001) |
| DINOv2 No-Proprio LeWM | 45% | +27 points, better (p < 0.001) | -31 points, worse (p < 0.001) | -55 points, worse (p < 0.001) |
| GCBC Joint LeWM | 18% | +0 points, unclear (p = 1) | -58 points, worse (p < 0.001) | -82 points, worse (p < 0.001) |

## cube-strict

3 runs of 100 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 8.0% | 5.4 to 11.6 |
| Random actions | 4.3% | 2.5 to 7.3 |
| Straight to the goal | 58.7% | 53.0 to 64.1 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (state, own episode hidden) | 91.0% | 87.2 to 93.7 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 8.0%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 58.7%. At most the other 41.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 87.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 13.3% still have a recorded solution. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

Published model scores, on the 300 tasks of this audit (seeds 0, 1 and 42), compared task by task:

| Model | Solved | Against random actions, 4.3% | Against straight to the goal, 58.7% | Against lookup (state), 100.0% |
| --- | ---: | --- | --- | --- |
| SADL+INTACT task-specific, training seed 3072, Direct | 87% | +83 points, better (p < 0.001) | +28 points, better (p < 0.001) | -13 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Direct | 87% | +82 points, better (p < 0.001) | +28 points, better (p < 0.001) | -13 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Direct | 86% | +82 points, better (p < 0.001) | +28 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3072, Guarded A | 86% | +82 points, better (p < 0.001) | +28 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3073, Direct | 86% | +82 points, better (p < 0.001) | +28 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3072, Guarded A | 86% | +82 points, better (p < 0.001) | +27 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Direct | 86% | +82 points, better (p < 0.001) | +27 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Direct | 86% | +82 points, better (p < 0.001) | +27 points, better (p < 0.001) | -14 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3073, Guarded A | 85% | +81 points, better (p < 0.001) | +27 points, better (p < 0.001) | -15 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3073, Guarded A | 85% | +81 points, better (p < 0.001) | +26 points, better (p < 0.001) | -15 points, worse (p < 0.001) |
| SADL+INTACT joint, training seed 3074, Guarded A | 85% | +80 points, better (p < 0.001) | +26 points, better (p < 0.001) | -15 points, worse (p < 0.001) |
| SADL+INTACT task-specific, training seed 3074, Guarded A | 84% | +80 points, better (p < 0.001) | +26 points, better (p < 0.001) | -16 points, worse (p < 0.001) |
| LeWM | 22% | +18 points, better (p < 0.001) | -37 points, worse (p < 0.001) | -78 points, worse (p < 0.001) |
| DINOv2 No-Proprio LeWM | 13% | +9 points, better (p = 0.0016) | -46 points, worse (p < 0.001) | -87 points, worse (p < 0.001) |
| GCBC Joint LeWM | 4% | -1 points, unclear (p = 1) | -55 points, worse (p < 0.001) | -96 points, worse (p < 0.001) |
