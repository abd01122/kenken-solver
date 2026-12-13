# Discussion experiments

One factor changes per row; all other factors stay at the baseline.
Fisher p-value: two-sided exact test of success counts against the baseline row of the same experiment.
Each setting runs with seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and the same evaluation budget (4x4: 20000, 6x6: 100000); time limit 30 s.

## GA on 4x4_easy

| Experiment | Setting | Success rate | Fisher p vs baseline | Avg final best fitness | Avg evaluations | Avg evaluations (solved runs) | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Parent selection | Tournament k=3 (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.013 |
| Parent selection | Tournament k=2 | 100% | 1.0 | 1.000 | 700 | 700 | 0.014 |
| Parent selection | Roulette wheel | 100% | 1.0 | 1.000 | 780 | 780 | 0.024 |
| Crossover | Row-wise uniform (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.012 |
| Crossover | One-point on rows | 100% | 1.0 | 1.000 | 540 | 540 | 0.011 |
| Mutation | Swap, guided (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.011 |
| Mutation | Swap, uniform | 100% | 1.0 | 1.000 | 600 | 600 | 0.007 |
| Mutation | Inversion inside a row | 90% | 1.0 | 0.975 | 2480 | 533.3 | 0.025 |
| Mutation rate | Rate 0.15 (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.012 |
| Mutation rate | Rate 0.05 | 100% | 1.0 | 1.000 | 640 | 640 | 0.012 |
| Mutation rate | Rate 0.30 | 100% | 1.0 | 1.000 | 540 | 540 | 0.012 |
| Population size | Population 100 (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.011 |
| Population size | Population 50 | 90% | 1.0 | 0.975 | 2315 | 350 | 0.041 |
| Population size | Population 200 | 100% | 1.0 | 1.000 | 820 | 820 | 0.017 |
| Elitism / survivors | Elitism 2 (baseline) | 100% | baseline | 1.000 | 580 | 580 | 0.012 |
| Elitism / survivors | Elitism 0 | 100% | 1.0 | 1.000 | 730 | 730 | 0.015 |
| Elitism / survivors | Elitism 10 | 100% | 1.0 | 1.000 | 520 | 520 | 0.010 |
| Elitism / survivors | Mu + lambda survivors | 100% | 1.0 | 1.000 | 1650 | 1649.6 | 0.016 |

## MA on 4x4_easy

| Experiment | Setting | Success rate | Fisher p vs baseline | Avg final best fitness | Avg evaluations | Avg evaluations (solved runs) | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Parent selection | Tournament k=3 (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Parent selection | Tournament k=2 | 100% | 1.0 | 1.000 | 466 | 465.5 | 0.005 |
| Parent selection | Roulette wheel | 100% | 1.0 | 1.000 | 489 | 489.3 | 0.006 |
| Crossover | Row-wise uniform (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Crossover | One-point on rows | 100% | 1.0 | 1.000 | 466 | 465.7 | 0.005 |
| Mutation | Swap, uniform (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Mutation | Swap, guided | 100% | 1.0 | 1.000 | 442 | 442.4 | 0.008 |
| Mutation | Inversion inside a row | 100% | 1.0 | 1.000 | 390 | 389.5 | 0.004 |
| Mutation rate | Rate 0.15 (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Mutation rate | Rate 0.05 | 100% | 1.0 | 1.000 | 419 | 418.9 | 0.005 |
| Mutation rate | Rate 0.30 | 100% | 1.0 | 1.000 | 408 | 408.5 | 0.005 |
| Population size | Population 50 (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Population size | Population 30 | 100% | 1.0 | 1.000 | 313 | 312.6 | 0.004 |
| Population size | Population 100 | 100% | 1.0 | 1.000 | 667 | 666.6 | 0.008 |
| Elitism / survivors | Elitism 2 (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Elitism / survivors | Elitism 0 | 100% | 1.0 | 1.000 | 476 | 476.3 | 0.005 |
| Elitism / survivors | Elitism 10 | 100% | 1.0 | 1.000 | 441 | 440.8 | 0.005 |
| Local search | Local search rate 0.2 (baseline) | 100% | baseline | 1.000 | 419 | 419.1 | 0.005 |
| Local search | Local search off (rate 0) | 80% | 0.4737 | 0.950 | 4290 | 362.5 | 0.046 |
| Local search | Local search on every child (rate 1.0) | 100% | 1.0 | 1.000 | 1234 | 1234.4 | 0.013 |
| Local search | Local search 20 steps | 100% | 1.0 | 1.000 | 384 | 383.6 | 0.005 |

## GA on 6x6_medium

| Experiment | Setting | Success rate | Fisher p vs baseline | Avg final best fitness | Avg evaluations | Avg evaluations (solved runs) | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Parent selection | Tournament k=3 (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.971 |
| Parent selection | Tournament k=2 | 40% | 1.0 | 0.951 | 33760 | 9400 | 1.067 |
| Parent selection | Roulette wheel | 20% | 0.6285 | 0.926 | 41260 | 6300 | 1.706 |
| Crossover | Row-wise uniform (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.980 |
| Crossover | One-point on rows | 50% | 1.0 | 0.956 | 29780 | 9560 | 0.930 |
| Mutation | Swap, guided (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.976 |
| Mutation | Swap, uniform | 40% | 1.0 | 0.933 | 31400 | 3500 | 0.541 |
| Mutation | Inversion inside a row | 10% | 0.3034 | 0.904 | 45320 | 3200 | 0.725 |
| Mutation rate | Rate 0.15 (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.967 |
| Mutation rate | Rate 0.05 | 10% | 0.3034 | 0.913 | 46380 | 13800 | 1.325 |
| Mutation rate | Rate 0.30 | 20% | 0.6285 | 0.927 | 40690 | 3450 | 1.433 |
| Population size | Population 100 (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.974 |
| Population size | Population 50 | 10% | 0.3034 | 0.918 | 22680 | 1800 | 0.685 |
| Population size | Population 200 | 0% | 0.0867 | 0.919 | 100000 | - | 3.056 |
| Elitism / survivors | Elitism 2 (baseline) | 40% | baseline | 0.933 | 31150 | 2875 | 0.975 |
| Elitism / survivors | Elitism 0 | 10% | 0.3034 | 0.909 | 46750 | 17500 | 1.476 |
| Elitism / survivors | Elitism 10 | 30% | 1.0 | 0.912 | 40290 | 17633.3 | 1.181 |
| Elitism / survivors | Mu + lambda survivors | 30% | 1.0 | 0.932 | 75017 | 16192 | 1.135 |

## MA on 6x6_medium

| Experiment | Setting | Success rate | Fisher p vs baseline | Avg final best fitness | Avg evaluations | Avg evaluations (solved runs) | Avg time (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Parent selection | Tournament k=3 (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.655 |
| Parent selection | Tournament k=2 | 60% | 1.0 | 0.973 | 55779 | 26274.8 | 0.823 |
| Parent selection | Roulette wheel | 50% | 1.0 | 0.968 | 57670 | 15316.4 | 0.871 |
| Crossover | Row-wise uniform (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.653 |
| Crossover | One-point on rows | 80% | 0.6285 | 0.987 | 30685 | 13349.4 | 0.462 |
| Mutation | Swap, uniform (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.659 |
| Mutation | Swap, guided | 60% | 1.0 | 0.973 | 49772 | 20473.8 | 0.921 |
| Mutation | Inversion inside a row | 50% | 1.0 | 0.967 | 46857 | 7750.2 | 0.712 |
| Mutation rate | Rate 0.15 (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.651 |
| Mutation rate | Rate 0.05 | 40% | 0.4421 | 0.960 | 48612 | 3946.2 | 0.726 |
| Mutation rate | Rate 0.30 | 40% | 0.4421 | 0.960 | 61636 | 4041.8 | 0.922 |
| Population size | Population 50 (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.649 |
| Population size | Population 30 | 40% | 0.6563 | 0.960 | 41019 | 3037 | 0.631 |
| Population size | Population 100 | 90% | 0.3034 | 0.993 | 18106 | 8996.2 | 0.274 |
| Elitism / survivors | Elitism 2 (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.653 |
| Elitism / survivors | Elitism 0 | 40% | 0.4421 | 0.961 | 61864 | 4606.8 | 0.925 |
| Elitism / survivors | Elitism 10 | 60% | 1.0 | 0.973 | 55058 | 27067 | 0.810 |
| Local search | Local search rate 0.2 (baseline) | 60% | baseline | 0.973 | 43820 | 6343 | 0.650 |
| Local search | Local search off (rate 0) | 30% | 0.3698 | 0.930 | 18120 | 2066.7 | 0.322 |
| Local search | Local search on every child (rate 1.0) | 80% | 0.6285 | 0.987 | 28690 | 10857.4 | 0.401 |
| Local search | Local search 20 steps | 80% | 0.6285 | 0.987 | 23119 | 3887.9 | 0.337 |
