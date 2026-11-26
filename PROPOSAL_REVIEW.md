# Proposal review: what is implemented, what to watch

Each promise in the proposal (Project No. 21, OpenMP, BCS-7E, Fall 2026) and where it is met.

## Checklist against the proposal

| Proposal says | Status | Where |
|---|---|---|
| Brightness and contrast adjustment | Done | `rowBrightnessContrast`, `--contrast`, `--brightness` |
| Weighted RGB-to-grayscale | Done (0.299/0.587/0.114, fixed point) | `rowGray` |
| Threshold black-and-white | Done | `rowGray` with a threshold, `--threshold` |
| 5×5 Gaussian smoothing | Done, direct 25-tap loop | `rowConvolve` with `GAUSS5` |
| 3×3 sharpening | Done | `rowConvolve` with `SHARP3` |
| Main pixel and convolution loops written by us | Done; OpenCV is used only for imread/imwrite/preview | `src/filters.cpp` |
| Users select operations and settings | Done: GUI sliders (`--gui`) and command-line options | `src/gui.cpp`, `--ops`, `--contrast`, `--brightness`, `--threshold` |
| Save processed images | Done | `data/output/` |
| Before/after previews | Done (live in the GUI; saved JPGs and `--show` in batch mode) | `savePreview` |
| Report progress | Done (`[k/N] name` per image) | `runDemo` |
| Skip unreadable files with an error message | Done | `load()` |
| Load → process → save sequence, one image at a time (bounded RAM) | Done | `runDemo`, `runBatch` |
| `omp parallel for`, `schedule(static)`, contiguous row blocks | Done (`omp for` inside one `omp parallel` per image) | `processParallel` |
| Shared input, separate output rows, separate buffers, barrier between stages | Done | ping-pong `buf[2]` + `#pragma omp barrier` |
| Load, save and progress stay serial | Done | `main.cpp` |
| C++, g++ -O2 -fopenmp, OpenCV, `omp_get_wtime()` | Done | `build.sh` |
| OpenCV threading disabled in benchmarks | Done | `cv::setNumThreads(0)` in `main` |
| Batches 100/400/800, serial + OMP 1/2/4, 3 runs, warm-up = 36 runs | Reduced to 100/200 (24 runs); 100/400/800 still possible with BATCHES | `scripts/run_benchmarks.sh` |
| Processing time and total batch time (incl. I/O) measured separately | Done | CSV `proc_time`, `total_time` |
| Previews and output checks outside timed regions | Done | hash/compare excluded from both timings |
| Mean and sample SD; speedup; efficiency; graphs | Done | `analysis/plot_results.py` |
| Pixel-by-pixel check vs serial with identical rounding | Done | demo: `countMismatches()`; bench: per-image hash |
| Weak scaling, ~equal pixels per thread, 3 runs, mismatches reported | Done (50 images per thread; MP per thread is in the table) | `run_benchmarks.sh`, `weak.csv` |
| Thread start-up, barrier costs, per-thread work times | Done | OMP-1T vs serial, `avg_barrier_wait`, `max/min_thread_busy` |
| Amdahl with estimated serial fraction; Gustafson with growing workload | Done (Karp-Flatt estimate of f) | `plot_results.py` |
| Task Manager, VTune cache misses | Manual, on the laptop | see README §3 |

## Things to be aware of

1. **Your workload estimate is on the low side, which helps you.** DIV2K HR images are about 2040 × 1350, roughly 2.8 megapixels, not 2. 800 images is about 2.2 billion pixels, so the 5×5 blur is about 165 billion kernel contributions. You may want to update the number in the report.
2. **The full benchmark takes a while.** Each strong-scaling run of 800 images loads and saves 800 PNGs; PNG save of a 2K image alone takes a noticeable fraction of a second. Run `BATCHES="100" RUNS=1` as the serial pilot first (week 2 in your plan) and extrapolate.
3. **Order of operations matters.** `--ops` is applied left to right. `gray,thresh` makes sense; `thresh,gray` does too but is pointless. Blur after threshold softens the black/white edges. Keep one fixed `--ops` list for all benchmarks (the script uses `bc,gray,blur,sharpen`).
4. **Grayscale/threshold keep 3 channels.** They write the same value to B, G and R so every stage works on one image format. Mention this in the report; it means blur after grayscale does 3× the minimum arithmetic.
5. **Expect less than 4× on 4 threads.** The i7-1165G7 turbo frequency drops when all 4 cores are busy, and memory bandwidth is shared. Efficiency below 1 is normal and is exactly what the report should explain. Point-wise stages (bc, gray, thresh) are memory-bound and scale worse than blur.
6. **Hyper-threading.** The laptop has 8 logical processors; the proposal tests up to 4 threads (one per physical core), which is correct. You can mention that 8 threads would share cores.
7. **Static scheduling and load balance.** Every row costs the same here, so `schedule(static)` is the right choice; the per-thread busy times will show it. If an examiner asks "why not dynamic?", that is the answer.
8. **Windows noise.** Keep the power plan fixed and the laptop plugged in, as the proposal says; the SD column will show how noisy the runs were.

## About the attached book

The text file is *Professional Issues in Information Technology* (Bott & Taylor, BCS, 3rd ed.).
It covers law, ethics, contracts, IP and data protection; it has no parallel computing content
(no mentions of OpenMP, threads or parallelism). It is not a source for this project's technical
side. It is only useful for a short "professional issues" paragraph in the report: dataset licence
(DIV2K is for academic research use) and the AI-use disclosure the proposal promises.
For the PDC theory (Amdahl, Gustafson, Karp-Flatt, speedup/efficiency), cite your course textbook
instead, typically Pacheco's *An Introduction to Parallel Programming* or Quinn's
*Parallel Programming in C with MPI and OpenMP*.
