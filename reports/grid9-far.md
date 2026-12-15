# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| grid9-l0-far | 0.0% | 0.0% | 99.7% | 18.5% | 100.0% | 100.0% | 100.0% | 2.7% | lookup, number of tasks |
| grid9-l1-far | 0.0% | 0.0% | 31.3% | 10.1% | 97.5% | 97.5% | 97.5% | 3.8% | lookup, ceiling, number of tasks |
| grid9-l2-far | 0.0% | 0.0% | 31.9% | 0.0% | 97.5% | 0.0% | 97.5% | 0.0% | lookup, ceiling, number of tasks |
| grid9-l4-far | 0.0% | 0.0% | 33.4% | 19.0% | 97.4% | 97.4% | 97.8% | 21.4% | lookup, recorded solutions, ceiling, number of tasks |

## grid9-l0-far

20 runs of 50 tasks, budget of 16 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 99.7% | 99.1 to 99.9 |
| Lookup (pixels) | 18.5% | 16.2 to 21.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 99.7% (state), 18.5% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 2.7% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## grid9-l1-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 31.3% | 28.5 to 34.2 |
| Lookup (pixels) | 10.1% | 8.4 to 12.1 |
| Lookup with planning (state) | 97.5% | 96.3 to 98.3 |
| Lookup with planning (pixels) | 97.5% | 96.3 to 98.3 |
| Best possible | 97.5% | 96.3 to 98.3 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 31.3% (state), 10.1% (pixels). Planning on the recorded moves solves 97.5% (state), 97.5% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 3.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.5%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## grid9-l2-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 31.9% | 29.1 to 34.9 |
| Lookup (pixels) | 0.0% | 0.0 to 0.4 |
| Lookup with planning (state) | 97.5% | 96.3 to 98.3 |
| Lookup with planning (pixels) | 0.0% | 0.0 to 0.4 |
| Best possible | 97.5% | 96.3 to 98.3 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 31.9% (state), 0.0% (pixels). Planning on the recorded moves solves 97.5% (state), 0.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | ok | The training data contains a solution to 0.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.5%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

## grid9-l4-far

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 0.0% | 0.0 to 0.4 |
| Lookup (state) | 33.4% | 30.5 to 36.4 |
| Lookup (pixels) | 19.0% | 16.7 to 21.5 |
| Lookup with planning (state) | 97.4% | 96.2 to 98.2 |
| Lookup with planning (pixels) | 97.4% | 96.2 to 98.2 |
| Best possible | 97.8% | 96.7 to 98.5 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 0.0%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 33.4% (state), 19.0% (pixels). Planning on the recorded moves solves 97.4% (state), 97.4% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 21.4% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | **flag** | The best known policy solves 97.8%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |
