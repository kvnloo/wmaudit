# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode hidden) | Lookup (pose) | Lookup (pose, own episode hidden) | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| reacher-strict | 3.8% | 15.6% | 100.0% | 99.9% | 99.7% | 94.5% | 91.1% | 84.7% | floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |

How the 1 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 1 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 1 | 0 | 0 |
| Against straight to the goal | 0 | 0 | 1 |
| Against lookup (state) | 0 | 0 | 1 |
| Against lookup (pose) | 0 | 0 | 1 |

## reacher-strict

10 runs of 100 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 3.8% | 2.8 to 5.2 |
| Random actions | 15.6% | 13.5 to 18.0 |
| Straight to the goal | 100.0% | 99.6 to 100.0 |
| Lookup (state) | 99.9% | 99.4 to 100.0 |
| Lookup (state, own episode hidden) | 99.7% | 99.1 to 99.9 |
| Lookup (pose) | 94.5% | 92.9 to 95.8 |
| Lookup (pose, own episode hidden) | 91.1% | 89.2 to 92.7 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 15.6%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 99.9% (state), 94.5% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 84.7% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 2.1% still have a recorded solution. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pose) |
| ---: | ---: | ---: |
| 10 | 21.3% | 22.0% |
| 30 | 40.4% | 44.9% |
| 100 | 71.9% | 74.8% |
| 300 | 86.3% | 83.0% |
| 1,000 | 96.4% | 89.8% |
| 10,000 | 99.9% | 94.5% |

Published model scores, on 300 tasks each:

| Model | Solved | Against random actions, 15.6% | Against straight to the goal, 100.0% | Against lookup (state), 99.9% | Against lookup (pose), 94.5% |
| --- | ---: | --- | --- | --- | --- |
| LeWM | 87% | +71 points, better (p < 0.001) | -13 points, worse (p < 0.001) | -13 points, worse (p < 0.001) | -7 points, worse (p < 0.001) |
