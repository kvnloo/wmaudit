# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode hidden) | Lookup (pose) | Lookup (pose, own episode hidden) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| reacher | 1.2% | 12.4% | 100.0% | 100.0% | 99.6% | 100.0% | 97.6% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| reacher-50-100 | 0.6% | 10.2% | 100.0% | 100.0% | 99.9% | 100.0% | 99.7% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |
| reacher-75-150 | 0.5% | 11.6% | 100.0% | 100.0% | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | solved at the start, floor, straight line, lookup, recorded solutions, tasks cut from training, number of tasks |

How the 3 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 3 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 3 | 0 | 0 |
| Against straight to the goal | 0 | 0 | 3 |
| Against lookup (state) | 0 | 0 | 3 |
| Against lookup (pose) | 0 | 0 | 3 |

## reacher

20 runs of 50 tasks, budget of 50 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 1.2% | 0.7 to 2.1 |
| Random actions | 12.4% | 10.5 to 14.6 |
| Straight to the goal | 100.0% | 99.6 to 100.0 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 99.6% | 99.0 to 99.8 |
| Lookup (pose) | 100.0% | 99.6 to 100.0 |
| Lookup (pose, own episode hidden) | 97.6% | 96.5 to 98.4 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.8% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 12.4%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 2.4% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pose) |
| ---: | ---: | ---: |
| 10 | 28.3% | 31.1% |
| 30 | 52.4% | 58.6% |
| 100 | 81.3% | 81.1% |
| 300 | 93.8% | 91.7% |
| 1,000 | 98.1% | 96.9% |
| 10,000 | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 12.4% | Against straight to the goal, 100.0% | Against lookup (state), 100.0% | Against lookup (pose), 100.0% |
| --- | ---: | --- | --- | --- | --- |
| LeWM | 86% | +74 points, better (p < 0.001) | -14 points, worse (p < 0.001) | -14 points, worse (p < 0.001) | -14 points, worse (p < 0.001) |
| DINO-WM | 80% | +68 points, better (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) |
| PLDM | 78% | +66 points, better (p < 0.001) | -22 points, worse (p < 0.001) | -22 points, worse (p < 0.001) | -22 points, worse (p < 0.001) |

## reacher-50-100

20 runs of 50 tasks, budget of 100 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.6% | 0.3 to 1.3 |
| Random actions | 10.2% | 8.5 to 12.2 |
| Straight to the goal | 100.0% | 99.6 to 100.0 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 99.9% | 99.4 to 100.0 |
| Lookup (pose) | 100.0% | 99.6 to 100.0 |
| Lookup (pose, own episode hidden) | 99.7% | 99.1 to 99.9 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.2% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 10.2%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 2.1% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pose) |
| ---: | ---: | ---: |
| 10 | 31.6% | 31.3% |
| 30 | 58.3% | 61.6% |
| 100 | 88.1% | 87.6% |
| 300 | 96.1% | 95.0% |
| 1,000 | 98.5% | 97.9% |
| 10,000 | 100.0% | 100.0% |

## reacher-75-150

20 runs of 50 tasks, budget of 150 steps, 10,000 training episodes (2,010,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.5% | 0.2 to 1.2 |
| Random actions | 11.6% | 9.8 to 13.7 |
| Straight to the goal | 100.0% | 99.6 to 100.0 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (state, own episode hidden) | 99.9% | 99.4 to 100.0 |
| Lookup (pose) | 99.9% | 99.4 to 100.0 |
| Lookup (pose, own episode hidden) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | **flag** | 0.3% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 11.6%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 99.9% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | **flag** | 100.0% of tasks were cut from training episodes. Without their own episode, 2.1% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pose) |
| ---: | ---: | ---: |
| 10 | 33.4% | 32.6% |
| 30 | 63.0% | 65.9% |
| 100 | 89.6% | 88.1% |
| 300 | 97.3% | 95.7% |
| 1,000 | 99.7% | 98.3% |
| 10,000 | 100.0% | 99.9% |
