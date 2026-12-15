# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Straight to the goal | Lookup (state) | Lookup (state, own episode and copies hidden) | Lookup (pose) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| pusht-clear-standard | 0.0% | 4.3% | 36.0% | 90.7% | 61.3% | n/a | 100.0% | 80.0% | lookup, recorded solutions, held-out split, number of tasks |
| pusht-clear-hard | 0.0% | 3.3% | 36.3% | 91.0% | 64.0% | n/a | 100.0% | 81.3% | lookup, recorded solutions, held-out split, number of tasks |
| reacher-clear-standard | 0.3% | 16.3% | 100.0% | 100.0% | n/a | 96.7% | 100.0% | 1.7% | floor, straight line, lookup, number of tasks |
| reacher-clear-hard | 0.0% | 7.0% | 99.7% | 100.0% | n/a | 98.3% | 100.0% | 1.0% | straight line, lookup, number of tasks |
| cube-clear-standard | 7.3% | 3.0% | 58.7% | 69.0% | n/a | n/a | n/a | 4.7% | straight line, lookup, number of tasks |
| cube-clear-hard | 3.3% | 3.0% | 57.3% | 67.3% | n/a | n/a | n/a | 4.0% | straight line, lookup, number of tasks |

## pusht-clear-standard

3 runs of 100 tasks, budget of 50 steps, 14,948 training episodes (1,867,591 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 1.3 |
| Random actions | 4.3% | 2.5 to 7.3 |
| Straight to the goal | 36.0% | 30.8 to 41.6 |
| Lookup (state) | 90.7% | 86.8 to 93.5 |
| Lookup (state, own episode and copies hidden) | 61.3% | 55.7 to 66.7 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 4.3%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 36.0%. At most the other 64.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 90.7% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 80.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | **flag** | 100.0% of tasks were cut from the 3,737 held-out episodes, but 100.0% have copies of their episode in training. Without their own episode and its copies, 17.0% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## pusht-clear-hard

3 runs of 100 tasks, budget of 50 steps, 14,948 training episodes (1,867,591 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 1.3 |
| Random actions | 3.3% | 1.8 to 6.0 |
| Straight to the goal | 36.3% | 31.1 to 41.9 |
| Lookup (state) | 91.0% | 87.2 to 93.7 |
| Lookup (state, own episode and copies hidden) | 64.0% | 58.4 to 69.2 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 3.3%. Read scores from there, not 0. |
| Straight line | ok | Heading straight for the goal solves 36.3%. At most the other 63.7% take planning. |
| Lookup | **flag** | Copying recorded actions solves 91.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 81.3% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | **flag** | 100.0% of tasks were cut from the 3,737 held-out episodes, but 100.0% have copies of their episode in training. Without their own episode and its copies, 16.7% still have a recorded solution. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## reacher-clear-standard

3 runs of 100 tasks, budget of 50 steps, 8,000 training episodes (1,608,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.3% | 0.1 to 1.9 |
| Random actions | 16.3% | 12.6 to 20.9 |
| Straight to the goal | 100.0% | 98.7 to 100.0 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (pose) | 96.7% | 94.0 to 98.2 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 16.3%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 100.0%. At most the other 0.0% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 96.7% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 1.7% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | ok | 100.0% of tasks were cut from the 2,000 held-out episodes, which have no copies in training. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## reacher-clear-hard

3 runs of 100 tasks, budget of 50 steps, 8,000 training episodes (1,608,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 1.3 |
| Random actions | 7.0% | 4.6 to 10.5 |
| Straight to the goal | 99.7% | 98.1 to 99.9 |
| Lookup (state) | 100.0% | 98.7 to 100.0 |
| Lookup (pose) | 98.3% | 96.2 to 99.3 |
| Best possible | 100.0% | 98.7 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 7.0%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 99.7%. At most the other 0.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 98.3% (pose). Memory alone can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 1.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | ok | 100.0% of tasks were cut from the 2,000 held-out episodes, which have no copies in training. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## cube-clear-standard

3 runs of 100 tasks, budget of 50 steps, 8,000 training episodes (1,608,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 7.3% | 4.9 to 10.9 |
| Random actions | 3.0% | 1.6 to 5.6 |
| Straight to the goal | 58.7% | 53.0 to 64.1 |
| Lookup (state) | 69.0% | 63.6 to 74.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 7.3%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 58.7%. At most the other 41.3% take planning. |
| Lookup | **flag** | Copying recorded actions solves 69.0% (state). Memory alone can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 4.7% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | ok | 100.0% of tasks were cut from the 2,000 held-out episodes, which have no copies in training. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## cube-clear-hard

3 runs of 100 tasks, budget of 50 steps, 8,000 training episodes (1,608,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 3.3% | 1.8 to 6.0 |
| Random actions | 3.0% | 1.6 to 5.6 |
| Straight to the goal | 57.3% | 51.7 to 62.8 |
| Lookup (state) | 67.3% | 61.8 to 72.4 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 3.3%. Read scores from there, not 0. |
| Straight line | **flag** | Heading straight for the goal solves 57.3%. At most the other 42.7% take planning. |
| Lookup | **flag** | Copying recorded actions solves 67.3% (state). Memory alone can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 4.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Held-out split | ok | 100.0% of tasks were cut from the 2,000 held-out episodes, which have no copies in training. |
| Ceiling | ok | Not measured: the benchmark provides no best policy. |
| Number of tasks | **flag** | With 100 tasks, two models must differ by about 20 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |
