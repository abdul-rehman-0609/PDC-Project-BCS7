# Benchmark summary

Images whose output differed from the serial reference: **0**

## Strong scaling (fixed batch)

| Images | Mode | Proc. time mean (s) | SD | Total time mean (s) | SD | Speedup | Efficiency | Speedup incl. I/O | Karp-Flatt e |
|---|---|---|---|---|---|---|---|---|---|
| 100 | Serial | 27.939 | 0.263 | 39.324 | 0.684 | 1.00 | 1.00 | 1.00 |  |
| 100 | OpenMP 1T | 28.695 | 0.713 | 40.095 | 1.053 | 0.97 | 0.97 | 0.98 |  |
| 100 | OpenMP 2T | 14.807 | 0.161 | 25.961 | 0.207 | 1.89 | 0.94 | 1.51 | 0.060 |
| 100 | OpenMP 4T | 8.652 | 0.063 | 20.065 | 0.061 | 3.23 | 0.81 | 1.96 | 0.080 |
| 400 | Serial | 110.973 | 0.589 | 179.326 | 4.669 | 1.00 | 1.00 | 1.00 |  |
| 400 | OpenMP 1T | 110.461 | 0.141 | 177.715 | 4.707 | 1.00 | 1.00 | 1.01 |  |
| 400 | OpenMP 2T | 58.586 | 0.279 | 121.022 | 1.354 | 1.89 | 0.95 | 1.48 | 0.056 |
| 400 | OpenMP 4T | 34.847 | 0.100 | 98.401 | 0.285 | 3.18 | 0.80 | 1.82 | 0.085 |
| 800 | Serial | 222.784 | 0.333 | 350.035 | 5.235 | 1.00 | 1.00 | 1.00 |  |
| 800 | OpenMP 1T | 222.699 | 0.410 | 358.905 | 1.619 | 1.00 | 1.00 | 0.98 |  |
| 800 | OpenMP 2T | 118.773 | 0.281 | 242.649 | 0.461 | 1.88 | 0.94 | 1.44 | 0.066 |
| 800 | OpenMP 4T | 69.592 | 0.136 | 194.166 | 1.116 | 3.20 | 0.80 | 1.80 | 0.083 |

Estimated serial fraction f (mean Karp-Flatt, 800-image batch) = **0.075**. Amdahl limit 1/f = 13.4x.
OpenMP with 1 thread vs serial shows the pure runtime overhead (fork/join, barriers).

## Weak scaling (work grows with threads)

| Threads | Images | Megapixels | MP per thread | Proc. time mean (s) | SD | Weak efficiency T1/Tp | Scaled speedup | Gustafson prediction |
|---|---|---|---|---|---|---|---|---|
| 1 | 100 | 279.8 | 279.8 | 28.291 | 0.144 | 1.00 | 1.00 | 1.00 |
| 2 | 200 | 556.9 | 278.4 | 29.715 | 0.093 | 0.95 | 1.89 | 1.93 |
| 4 | 400 | 1108.7 | 277.2 | 34.639 | 0.213 | 0.82 | 3.24 | 3.78 |

