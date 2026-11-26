# PDC Project 21: Parallel Batch Image Filtering with OpenMP

Serial vs OpenMP image processing on a folder of DIV2K photos: brightness/contrast,
weighted grayscale, threshold, 5×5 Gaussian blur, 3×3 sharpen. Both versions share the
same row kernels, outputs are checked pixel by pixel, and a benchmark mode produces the
24-run strong-scaling table, weak-scaling runs, and the graphs for the report.

## Folder structure

```
pdc-project/
├── include/filters.hpp          operations, Params, ThreadStats, serial/parallel API
├── src/filters.cpp              row kernels + processSerial() + processParallel()  <- the PDC core
├── src/main.cpp                 batch loop, CLI, previews, progress, error skip, benchmark/CSV
├── src/gui.cpp, include/gui.hpp  slider window: choose operations/settings, live serial vs OpenMP timing
├── build.sh                     g++ -O2 -fopenmp build (MSYS2 UCRT64 or Linux)
├── scripts/run_benchmarks.sh    full experiment from the proposal (strong + weak scaling)
├── scripts/make_sample_images.py  synthetic 2K test images (try the tool before DIV2K)
├── analysis/plot_results.py     mean, SD, speedup, efficiency, Karp-Flatt, Amdahl, Gustafson, graphs
├── data/input/                  put DIV2K images here
├── data/output/                 processed images + previews/
├── results/                     CSVs, summary.md, PNG graphs
└── .vscode/tasks.json           Ctrl+Shift+B builds through MSYS2
```

## 1. Setup on the laptop (Windows 10, MSYS2 UCRT64)

Open the **MSYS2 UCRT64** terminal and install the toolchain, OpenCV and Python plotting libs:

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-pkgconf \
  mingw-w64-ucrt-x86_64-opencv mingw-w64-ucrt-x86_64-qt6-base mingw-w64-ucrt-x86_64-python-numpy mingw-w64-ucrt-x86_64-python-matplotlib
```

`qt6-base` is needed by OpenCV's window module; without it the exe exits silently (missing Qt6 DLLs).

Then build (from the project folder; `cd /c/Users/<you>/...` in MSYS2):

```bash
./build.sh                       # creates bin/pdc_filters.exe
```

Run the exe from the UCRT64 terminal so the OpenCV DLLs are on the PATH (or add
`C:\msys64\ucrt64\bin` to the Windows PATH). In VS Code, Ctrl+Shift+B runs the same build.

**Dataset:** download DIV2K from Kaggle (https://www.kaggle.com/datasets/sharansmenon/div2k)
and copy the images of `DIV2K_train_HR` into `data/input/`. The benchmarks use only the first 200
(sorted by name), so copying 0001.png to 0200.png is enough; `--limit 100` takes the first 100.

## 2. Try it

```bash
python scripts/make_sample_images.py --count 8 --out data/samples     # optional quick test set
./bin/pdc_filters --input data/samples --ops bc,gray,blur,sharpen --threads 4 --preview 2
```

You get per-image progress, serial time, parallel time, speedup, "outputs match", a summary
with per-thread rows/busy/barrier-wait times, and before/after previews in
`data/output/previews/`. The broken file in the samples shows the "skip unreadable file" path.
Add `--show` to open the previews in a window during the demo.

**GUI mode** (best for the live demo):

```bash
./bin/pdc_filters --gui --input data/input --limit 20
```

A *Controls* window has on/off sliders for each operation, plus brightness, contrast,
threshold value and the OpenMP thread count. The *Before | After* window re-runs the selected
operations on the current image after every change, serially and with OpenMP, and prints both
times, the speedup and whether the outputs match. Keys (click the preview window first):
`n`/`p` next/previous image, `s` save the result to `data/output`, `b` close the GUI and process
the whole folder with these settings, `q` quit. Stages always run in the order
bc → gray → thresh → blur → sharpen. Benchmarks stay on the command line.

Options: `--ops` (any order of `bc,gray,thresh,blur,sharpen`), `--contrast 1.2`,
`--brightness 20`, `--threshold 128`, `--threads N`, `--limit N`, `--preview N`, `--no-save`.
`--help` lists everything.

## 3. Run the experiments (week 5)

Plug the laptop in, set one fixed Windows power plan, close other programs, then:

```bash
bash scripts/run_benchmarks.sh
```

This runs, with an untimed warm-up and an untimed serial reference first:

- **Strong scaling:** batches 100 / 200 × {serial, OpenMP 1, 2, 4 threads} × 3 runs = **24 runs** → `results/strong.csv`
- **Weak scaling:** 50 images per thread (50, 100, 200 images on 1, 2, 4 threads) × 3 runs → `results/weak.csv`
- `analysis/plot_results.py` → `results/summary.md`, `time.png`, `speedup.png`, `efficiency.png`, `weak_scaling.png`

Each CSV row has processing time (incl. OpenMP overhead), total batch time (incl. load/save),
the slowest and fastest thread's busy time, average barrier wait, and the number of images
whose output hash differed from the serial result. Variables `IN`, `OPS`, `BATCHES`, `BASE`,
`RUNS` override the defaults, e.g. `BATCHES="100" RUNS=1 bash scripts/run_benchmarks.sh` for a pilot.

The full run is long (roughly 5,000 image passes including PNG load/save), so run a pilot first.
While it runs, watch CPU/memory in Task Manager; run Intel VTune on a single
`--bench --configs 4 --runs 1` call for cache misses.

## 4. How the code maps to the PDC course concepts

| Course concept | Where it is in the code |
|---|---|
| Shared-memory model, fork/join | `processParallel()`: one `#pragma omp parallel` team per image (`src/filters.cpp`) |
| Domain decomposition (data parallelism) | rows of the image split across threads by `#pragma omp for` |
| Static scheduling, contiguous blocks | `schedule(static)`: each thread gets one contiguous block of about H/p rows |
| Shared vs private data | input buffer shared read-only; `y`, sums, row pointers private (declared in the loop) |
| Avoiding data races | separate input/output buffers (ping-pong `buf[2]`); each output row has exactly one writer; per-thread stats slots |
| Synchronisation, barriers | `nowait` + explicit `#pragma omp barrier` between stages (blur needs neighbours' rows) |
| Stencil / convolution, halo rows | `rowConvolve`: blur reads rows y-2..y+2, sharpen y-1..y+1, replicate borders |
| Serial fraction (Amdahl) | load/save/progress stay serial in `main.cpp`; "speedup incl. I/O" column shows its effect |
| Speedup, efficiency | `plot_results.py`: S = T_serial / T_p, E = S / p |
| Karp-Flatt metric | experimentally measured serial fraction `e` per run, used for the Amdahl curve |
| Strong vs weak scaling, Gustafson | fixed batch vs 50 images per thread; Gustafson prediction vs measured scaled speedup |
| Parallel overhead | OpenMP 1 thread vs plain serial; barrier wait per thread |
| Load balance | per-thread rows / busy time printed in demo mode, max vs min busy in the CSV |
| Correctness of parallel code | integer kernels, identical rounding; pixel compare (demo) and hash compare (bench) |
| Timing | `omp_get_wtime()` only; previews and checks are outside timed regions |
| Measurement discipline | warm-up, 3 runs, mean ± sample SD, OpenCV threading off (`cv::setNumThreads(0)`) |

## 5. Who owns what (for the viva)

- **M. Abdul Rehman:** `rowConvolve` (Gaussian and sharpen kernels), `processSerial`, `countMismatches()` / `hashImage()`.
- **Muhammad Ibtesam:** `processParallel`, timing in `main.cpp`, `run_benchmarks.sh`, `plot_results.py`.
- **Maaz Nizami:** `rowBrightnessContrast`, `rowGray` (grayscale and threshold), `listImages`/`load`/save, `savePreview`, `src/gui.cpp`.

## 6. Exact formulas (state these in the report)

- Brightness/contrast: `out = clamp(round(alpha·in + beta))` per channel (default alpha 1.2, beta 20).
- Grayscale: `Y = (77R + 150G + 29B + 128) >> 8` (0.299/0.587/0.114 in fixed point), written to all 3 channels.
- Threshold: `255 if Y ≥ T else 0` (default T = 128).
- Gaussian 5×5: outer product of [1 4 6 4 1], divided by 256 with rounding; 25 taps per channel, as in the proposal's estimate.
- Sharpen 3×3: [0 −1 0; −1 5 −1; 0 −1 0], clamped to 0..255.
- Borders: replicate the edge pixel. Images are processed as 8-bit BGR.
