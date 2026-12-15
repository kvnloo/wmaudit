# Benchmark audit

Share of tasks solved by policies that learn nothing:

| Benchmark | Do nothing | Random actions | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) | Best possible | Solution in training data | Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| grid9-l0 | 0.0% | 12.3% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 99.8% | floor, lookup, recorded solutions, number of tasks |
| grid9-l1 | 0.0% | 18.6% | 100.0% | 99.6% | 100.0% | 100.0% | 100.0% | 99.5% | floor, lookup, recorded solutions, number of tasks |
| grid9-l2 | 0.0% | 18.6% | 100.0% | 24.1% | 100.0% | 18.6% | 100.0% | 99.9% | floor, lookup, recorded solutions, number of tasks |
| grid9-l3 | 0.0% | 5.1% | 88.0% | 68.7% | 99.8% | 97.8% | 100.0% | 61.3% | lookup, recorded solutions, number of tasks |
| grid9-l4 | 0.0% | 9.6% | 90.6% | 90.2% | 100.0% | 100.0% | 99.9% | 99.8% | floor, lookup, recorded solutions, number of tasks |
| grid9-l5 | 9.3% | 28.7% | 99.9% | 99.9% | 100.0% | 100.0% | 100.0% | 100.0% | floor, lookup, recorded solutions, number of tasks |

How the 48 published model scores compare with them. Better and worse mean p < 0.05 in an exact test, after Holm's correction for 48 comparisons:

|  | Model better | Unclear | Model worse |
| --- | ---: | ---: | ---: |
| Against random actions | 37 | 10 | 1 |
| Against lookup (state) | 0 | 5 | 43 |
| Against lookup (pixels) | 1 | 14 | 33 |
| Against lookup with planning (state) | 0 | 1 | 47 |
| Against lookup with planning (pixels) | 1 | 7 | 40 |

## grid9-l0

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 12.3% | 10.4 to 14.5 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 12.3%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 100.0% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 81.5% | 56.9% | 88.4% | 88.4% |
| 20 | 96.7% | 78.6% | 100.0% | 100.0% |
| 50 | 100.0% | 96.7% | 100.0% | 100.0% |
| 100 | 100.0% | 97.9% | 100.0% | 100.0% |
| 200 | 100.0% | 99.9% | 100.0% | 100.0% |
| 500 | 100.0% | 99.9% | 100.0% | 100.0% |
| 1,000 | 100.0% | 100.0% | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 12.3% | Against lookup (state), 100.0% | Against lookup (pixels), 100.0% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| DINO-WM | 88% | +76 points, better (p < 0.001) | -12 points, worse (p < 0.001) | -12 points, worse (p < 0.001) | -12 points, worse (p < 0.001) | -12 points, worse (p < 0.001) |
| Token WM | 84% | +72 points, better (p < 0.001) | -16 points, worse (p < 0.001) | -16 points, worse (p < 0.001) | -16 points, worse (p < 0.001) | -16 points, worse (p < 0.001) |
| VICReg WM | 42% | +30 points, better (p < 0.001) | -58 points, worse (p < 0.001) | -58 points, worse (p < 0.001) | -58 points, worse (p < 0.001) | -58 points, worse (p < 0.001) |
| SADL | 38% | +26 points, better (p < 0.001) | -62 points, worse (p < 0.001) | -62 points, worse (p < 0.001) | -62 points, worse (p < 0.001) | -62 points, worse (p < 0.001) |
| INTACT (CEM) | 34% | +22 points, better (p = 0.0018) | -66 points, worse (p < 0.001) | -66 points, worse (p < 0.001) | -66 points, worse (p < 0.001) | -66 points, worse (p < 0.001) |
| LeWM | 32% | +20 points, better (p = 0.0058) | -68 points, worse (p < 0.001) | -68 points, worse (p < 0.001) | -68 points, worse (p < 0.001) | -68 points, worse (p < 0.001) |
| INTACT (direct) | 30% | +18 points, better (p = 0.022) | -70 points, worse (p < 0.001) | -70 points, worse (p < 0.001) | -70 points, worse (p < 0.001) | -70 points, worse (p < 0.001) |
| LpWM | 22% | +10 points, unclear (p = 0.41) | -78 points, worse (p < 0.001) | -78 points, worse (p < 0.001) | -78 points, worse (p < 0.001) | -78 points, worse (p < 0.001) |

## grid9-l1

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 18.6% | 16.3 to 21.1 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 99.6% | 99.0 to 99.8 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 18.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 99.6% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.5% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 76.7% | 53.6% | 74.9% | 74.9% |
| 20 | 93.4% | 82.2% | 92.5% | 92.5% |
| 50 | 96.9% | 93.9% | 97.3% | 97.3% |
| 100 | 98.5% | 96.7% | 100.0% | 100.0% |
| 200 | 99.5% | 99.0% | 100.0% | 100.0% |
| 500 | 100.0% | 99.8% | 100.0% | 100.0% |
| 1,000 | 100.0% | 99.6% | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 18.6% | Against lookup (state), 100.0% | Against lookup (pixels), 99.6% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| INTACT (CEM) | 72% | +53 points, better (p < 0.001) | -28 points, worse (p < 0.001) | -28 points, worse (p < 0.001) | -28 points, worse (p < 0.001) | -28 points, worse (p < 0.001) |
| DINO-WM | 70% | +51 points, better (p < 0.001) | -30 points, worse (p < 0.001) | -30 points, worse (p < 0.001) | -30 points, worse (p < 0.001) | -30 points, worse (p < 0.001) |
| LeWM | 64% | +45 points, better (p < 0.001) | -36 points, worse (p < 0.001) | -36 points, worse (p < 0.001) | -36 points, worse (p < 0.001) | -36 points, worse (p < 0.001) |
| Token WM | 52% | +33 points, better (p < 0.001) | -48 points, worse (p < 0.001) | -48 points, worse (p < 0.001) | -48 points, worse (p < 0.001) | -48 points, worse (p < 0.001) |
| LpWM | 50% | +31 points, better (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) |
| VICReg WM | 50% | +31 points, better (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) |
| SADL | 48% | +29 points, better (p < 0.001) | -52 points, worse (p < 0.001) | -52 points, worse (p < 0.001) | -52 points, worse (p < 0.001) | -52 points, worse (p < 0.001) |
| INTACT (direct) | 36% | +17 points, unclear (p = 0.051) | -64 points, worse (p < 0.001) | -64 points, worse (p < 0.001) | -64 points, worse (p < 0.001) | -64 points, worse (p < 0.001) |

## grid9-l2

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 18.6% | 16.3 to 21.1 |
| Lookup (state) | 100.0% | 99.6 to 100.0 |
| Lookup (pixels) | 24.1% | 21.6 to 26.8 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 18.6% | 16.3 to 21.1 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 18.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 100.0% (state), 24.1% (pixels). Planning on the recorded moves solves 100.0% (state), 18.6% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.9% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 71.2% | 19.3% | 73.0% | 18.6% |
| 20 | 87.7% | 21.2% | 88.7% | 18.6% |
| 50 | 97.9% | 21.7% | 100.0% | 18.6% |
| 100 | 98.7% | 21.4% | 100.0% | 18.6% |
| 200 | 99.6% | 20.5% | 100.0% | 18.6% |
| 500 | 99.9% | 22.4% | 100.0% | 18.6% |
| 1,000 | 100.0% | 24.1% | 100.0% | 18.6% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 18.6% | Against lookup (state), 100.0% | Against lookup (pixels), 24.1% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 18.6% |
| --- | ---: | --- | --- | --- | --- | --- |
| DINO-WM | 62% | +43 points, better (p < 0.001) | -38 points, worse (p < 0.001) | +38 points, better (p < 0.001) | -38 points, worse (p < 0.001) | +43 points, better (p < 0.001) |
| LeWM | 34% | +15 points, unclear (p = 0.14) | -66 points, worse (p < 0.001) | +10 points, unclear (p = 1) | -66 points, worse (p < 0.001) | +15 points, unclear (p = 0.11) |
| LpWM | 26% | +7 points, unclear (p = 1) | -74 points, worse (p < 0.001) | +2 points, unclear (p = 1) | -74 points, worse (p < 0.001) | +7 points, unclear (p = 1) |
| VICReg WM | 24% | +5 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +0 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +5 points, unclear (p = 1) |
| SADL | 24% | +5 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +0 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +5 points, unclear (p = 1) |
| INTACT (CEM) | 24% | +5 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +0 points, unclear (p = 1) | -76 points, worse (p < 0.001) | +5 points, unclear (p = 1) |
| Token WM | 16% | -3 points, unclear (p = 1) | -84 points, worse (p < 0.001) | -8 points, unclear (p = 1) | -84 points, worse (p < 0.001) | -3 points, unclear (p = 1) |
| INTACT (direct) | 2% | -17 points, worse (p = 0.013) | -98 points, worse (p < 0.001) | -22 points, worse (p < 0.001) | -98 points, worse (p < 0.001) | -17 points, worse (p = 0.0076) |

## grid9-l3

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 5.1% | 3.9 to 6.6 |
| Lookup (state) | 88.0% | 85.8 to 89.9 |
| Lookup (pixels) | 68.7% | 65.8 to 71.5 |
| Lookup with planning (state) | 99.8% | 99.3 to 99.9 |
| Lookup with planning (pixels) | 97.8% | 96.7 to 98.5 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | ok | Doing nothing or acting at random solves 5.1%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 88.0% (state), 68.7% (pixels). Planning on the recorded moves solves 99.8% (state), 97.8% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 61.3% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 15.5% | 9.9% | 11.9% | 7.0% |
| 20 | 20.9% | 12.2% | 17.0% | 8.7% |
| 50 | 32.0% | 22.2% | 35.1% | 17.0% |
| 100 | 48.1% | 32.9% | 74.1% | 43.7% |
| 200 | 62.0% | 42.7% | 93.4% | 70.4% |
| 500 | 78.2% | 59.4% | 99.8% | 92.2% |
| 1,000 | 88.0% | 68.7% | 99.8% | 97.8% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 5.1% | Against lookup (state), 88.0% | Against lookup (pixels), 68.7% | Against lookup with planning (state), 99.8% | Against lookup with planning (pixels), 97.8% |
| --- | ---: | --- | --- | --- | --- | --- |
| INTACT (CEM) | 56% | +51 points, better (p < 0.001) | -32 points, worse (p < 0.001) | -13 points, unclear (p = 0.64) | -44 points, worse (p < 0.001) | -42 points, worse (p < 0.001) |
| LpWM | 26% | +21 points, better (p < 0.001) | -62 points, worse (p < 0.001) | -43 points, worse (p < 0.001) | -74 points, worse (p < 0.001) | -72 points, worse (p < 0.001) |
| LeWM | 24% | +19 points, better (p < 0.001) | -64 points, worse (p < 0.001) | -45 points, worse (p < 0.001) | -76 points, worse (p < 0.001) | -74 points, worse (p < 0.001) |
| DINO-WM | 20% | +15 points, better (p = 0.0058) | -68 points, worse (p < 0.001) | -49 points, worse (p < 0.001) | -80 points, worse (p < 0.001) | -78 points, worse (p < 0.001) |
| VICReg WM | 20% | +15 points, better (p = 0.0058) | -68 points, worse (p < 0.001) | -49 points, worse (p < 0.001) | -80 points, worse (p < 0.001) | -78 points, worse (p < 0.001) |
| SADL | 18% | +13 points, better (p = 0.018) | -70 points, worse (p < 0.001) | -51 points, worse (p < 0.001) | -82 points, worse (p < 0.001) | -80 points, worse (p < 0.001) |
| INTACT (direct) | 8% | +3 points, unclear (p = 1) | -80 points, worse (p < 0.001) | -61 points, worse (p < 0.001) | -92 points, worse (p < 0.001) | -90 points, worse (p < 0.001) |
| Token WM | 6% | +1 points, unclear (p = 1) | -82 points, worse (p < 0.001) | -63 points, worse (p < 0.001) | -94 points, worse (p < 0.001) | -92 points, worse (p < 0.001) |

## grid9-l4

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 0.0% | 0.0 to 0.4 |
| Random actions | 9.6% | 7.9 to 11.6 |
| Lookup (state) | 90.6% | 88.6 to 92.3 |
| Lookup (pixels) | 90.2% | 88.2 to 91.9 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 99.9% | 99.4 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 9.6%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 90.6% (state), 90.2% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 99.8% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 99.9%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 65.3% | 38.2% | 76.2% | 76.2% |
| 20 | 82.4% | 56.9% | 94.7% | 94.7% |
| 50 | 83.4% | 73.9% | 99.2% | 99.2% |
| 100 | 89.0% | 81.8% | 100.0% | 100.0% |
| 200 | 85.6% | 85.2% | 99.9% | 99.9% |
| 500 | 89.3% | 89.4% | 99.9% | 99.9% |
| 1,000 | 90.6% | 90.2% | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 9.6% | Against lookup (state), 90.6% | Against lookup (pixels), 90.2% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| LpWM | 86% | +76 points, better (p < 0.001) | -5 points, unclear (p = 0.96) | -4 points, unclear (p = 1) | -14 points, worse (p < 0.001) | -14 points, worse (p < 0.001) |
| INTACT (direct) | 86% | +76 points, better (p < 0.001) | -5 points, unclear (p = 0.96) | -4 points, unclear (p = 1) | -14 points, worse (p < 0.001) | -14 points, worse (p < 0.001) |
| Token WM | 78% | +68 points, better (p < 0.001) | -13 points, unclear (p = 0.061) | -12 points, unclear (p = 0.17) | -22 points, worse (p < 0.001) | -22 points, worse (p < 0.001) |
| INTACT (CEM) | 78% | +68 points, better (p < 0.001) | -13 points, unclear (p = 0.061) | -12 points, unclear (p = 0.17) | -22 points, worse (p < 0.001) | -22 points, worse (p < 0.001) |
| LeWM | 76% | +66 points, better (p < 0.001) | -15 points, worse (p = 0.019) | -14 points, unclear (p = 0.052) | -24 points, worse (p < 0.001) | -24 points, worse (p < 0.001) |
| DINO-WM | 76% | +66 points, better (p < 0.001) | -15 points, worse (p = 0.019) | -14 points, unclear (p = 0.052) | -24 points, worse (p < 0.001) | -24 points, worse (p < 0.001) |
| VICReg WM | 64% | +54 points, better (p < 0.001) | -27 points, worse (p < 0.001) | -26 points, worse (p < 0.001) | -36 points, worse (p < 0.001) | -36 points, worse (p < 0.001) |
| SADL | 52% | +42 points, better (p < 0.001) | -39 points, worse (p < 0.001) | -38 points, worse (p < 0.001) | -48 points, worse (p < 0.001) | -48 points, worse (p < 0.001) |

## grid9-l5

20 runs of 50 tasks, budget of 25 steps, 1,000 training episodes (60,000 frames).

| Policy | Solved | 95% interval |
| --- | ---: | ---: |
| Do nothing | 9.3% | 7.7 to 11.3 |
| Random actions | 28.7% | 26.0 to 31.6 |
| Lookup (state) | 99.9% | 99.4 to 100.0 |
| Lookup (pixels) | 99.9% | 99.4 to 100.0 |
| Lookup with planning (state) | 100.0% | 99.6 to 100.0 |
| Lookup with planning (pixels) | 100.0% | 99.6 to 100.0 |
| Best possible | 100.0% | 99.6 to 100.0 |

| Check | Verdict | Finding |
| --- | --- | --- |
| Solved at the start | ok | 0.0% of tasks start at their goal. |
| Floor | **flag** | Doing nothing or acting at random solves 28.7%. Read scores from there, not 0. |
| Lookup | **flag** | Copying recorded actions solves 99.9% (state), 99.9% (pixels). Planning on the recorded moves solves 100.0% (state), 100.0% (pixels). Memory and planning can explain a score up to that. |
| Recorded solutions | **flag** | The training data contains a solution to 100.0% of tasks. |
| Tasks cut from training | ok | 0.0% of tasks were cut from training episodes. |
| Ceiling | ok | The best known policy solves 100.0%. |
| Number of tasks | **flag** | With 50 tasks, two models must differ by about 28 points to be told apart reliably (80% power). Seeing a 10-point difference takes 392 tasks. |

With fewer training episodes:

| Episodes | Lookup (state) | Lookup (pixels) | Lookup with planning (state) | Lookup with planning (pixels) |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 88.2% | 72.7% | 88.5% | 88.5% |
| 20 | 96.1% | 92.5% | 98.3% | 98.3% |
| 50 | 99.2% | 98.9% | 97.4% | 97.4% |
| 100 | 99.7% | 99.5% | 98.5% | 98.5% |
| 200 | 99.6% | 99.5% | 99.4% | 99.4% |
| 500 | 99.4% | 99.4% | 100.0% | 100.0% |
| 1,000 | 99.9% | 99.9% | 100.0% | 100.0% |

Published model scores, on 50 tasks each:

| Model | Solved | Against random actions, 28.7% | Against lookup (state), 99.9% | Against lookup (pixels), 99.9% | Against lookup with planning (state), 100.0% | Against lookup with planning (pixels), 100.0% |
| --- | ---: | --- | --- | --- | --- | --- |
| INTACT (direct) | 100% | +71 points, better (p < 0.001) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) | +0 points, unclear (p = 1) |
| DINO-WM | 80% | +51 points, better (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) | -20 points, worse (p < 0.001) |
| LpWM | 68% | +39 points, better (p < 0.001) | -32 points, worse (p < 0.001) | -32 points, worse (p < 0.001) | -32 points, worse (p < 0.001) | -32 points, worse (p < 0.001) |
| LeWM | 66% | +37 points, better (p < 0.001) | -34 points, worse (p < 0.001) | -34 points, worse (p < 0.001) | -34 points, worse (p < 0.001) | -34 points, worse (p < 0.001) |
| SADL | 62% | +33 points, better (p < 0.001) | -38 points, worse (p < 0.001) | -38 points, worse (p < 0.001) | -38 points, worse (p < 0.001) | -38 points, worse (p < 0.001) |
| VICReg WM | 60% | +31 points, better (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) |
| INTACT (CEM) | 60% | +31 points, better (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) | -40 points, worse (p < 0.001) |
| Token WM | 50% | +21 points, better (p = 0.025) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) | -50 points, worse (p < 0.001) |
