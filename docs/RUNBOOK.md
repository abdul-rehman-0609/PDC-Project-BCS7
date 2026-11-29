# PDC Project Runbook

Step-by-step guide for running the project, testing with DIV2K, the full benchmark,
the viva demo, and cleanup. Every command runs in the **MSYS2 UCRT64** terminal
(Start menu → "MSYS2 UCRT64"), starting from the project folder:

```bash
cd /e/pdc-project
```

The project lives at `E:\pdc-project` (outside OneDrive so sync does not interfere
with builds, large outputs or timing runs; E: also has more free space for DIV2K and outputs).

---

## 1. One-time setup (already done on the project laptop)

| Item | Version on the laptop |
|---|---|
| Compiler | g++ 16.2.0 (MSYS2 UCRT64) |
| OpenCV | 5.0.0 (`pkg-config` name `opencv5`) |
| Qt6 (needed by OpenCV's window module) | `qt6-base` |
| Python | numpy 2.5.5, matplotlib 3.11.2 |

On a fresh machine:

```bash
pacman -Syu        # repeat until it says "there is nothing to do"
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-pkgconf \
  mingw-w64-ucrt-x86_64-opencv mingw-w64-ucrt-x86_64-qt6-base \
  mingw-w64-ucrt-x86_64-python-numpy mingw-w64-ucrt-x86_64-python-matplotlib
bash build.sh      # creates bin/pdc_filters.exe
```

- `build.sh` uses `opencv4` if installed, otherwise `opencv5`.
- Rebuild only after changing code or after a fresh `git clone` (`bin/` is not in git).
- If the exe exits immediately with no output (exit code 127, Windows error 0xC0000135),
  a DLL is missing: install `qt6-base` and run from the UCRT64 terminal.
- Never run two `pacman` commands at the same time (they fight over the database lock).

---

## 2. Quick test without DIV2K (synthetic images)

```bash
python scripts/make_sample_images.py --count 4 --out data/samples
./bin/pdc_filters --input data/samples --ops bc,gray,blur,sharpen --threads 4 --preview 2
```

Expected: one `[skip] cannot read zz_broken.jpg` line, about 2.7x speedup on 4 threads, and
**`Pixel mismatches (serial vs parallel): 0`**. Previews go to `data/output/previews/`.

About the sample images:
- 2040 × 1356 (DIV2K size), gradients + 12 random circles + noise, saved as `.ppm`.
- Each image is seeded by its number, so the same command always produces identical images.
- Re-running only overwrites files with the same names; extra files from a larger `--count`
  stay. For a clean set: `rm -rf data/samples` first.
- `zz_broken.jpg` is a text file pretending to be an image. It demonstrates the proposal's
  "skip unreadable files with an error message" requirement. The `zz_` prefix sorts it last,
  so `--limit N` picks real images. Never copy it into `data/input`.

---

## 3. Testing with the DIV2K dataset

1. Download DIV2K from Kaggle: https://www.kaggle.com/datasets/sharansmenon/div2k
2. Copy the 800 PNGs from `DIV2K_train_HR` (`0001.png` … `0800.png`, about 3.5 GB) directly
   into `data/input/` (the files, not the folder). Check:
   ```bash
   ls data/input | wc -l        # should print 800
   ```
3. Quick check on 10 real images (about 1 minute):
   ```bash
   ./bin/pdc_filters --input data/input --limit 10 --ops bc,gray,blur,sharpen --threads 4 --preview 3
   ```
   Expect 0 mismatches; look at `data/output/previews/`.
4. Try the GUI on real photos:
   ```bash
   ./bin/pdc_filters --gui --input data/input --limit 20
   ```

---

## 4. Benchmarks (`scripts/run_benchmarks.sh`)

Defaults follow the proposal:

- **Strong scaling:** batches 100 / 400 / 800 × {serial, OpenMP 1, 2, 4 threads} × 3 runs = **36 runs** → `results/strong.csv`
- **Weak scaling:** 100 images per thread (100, 200, 400 images on 1, 2, 4 threads) × 3 runs → `results/weak.csv`
- Then `analysis/plot_results.py` writes `results/summary.md`, `time.png`, `speedup.png`,
  `efficiency.png`, `weak_scaling.png`.

Settings (put them before the command to override):

| Variable | Meaning | Default |
|---|---|---|
| `IN` | input folder | `data/input` |
| `BATCHES` | strong-scaling batch sizes | `"100 400 800"` |
| `BASE` | weak scaling: images per thread | `100` |
| `RUNS` | repeats per configuration | `3` |
| `OPS` | operations | `bc,gray,blur,sharpen` |

**RUNS** = how many times each configuration (e.g. 400 images on 4 threads) is timed. The
summary reports the mean and the sample standard deviation over those runs. 3 is what the
proposal promises; use 1 only for quick pilots. A large SD means the laptop was busy or
throttling.

### Order to run them

1. **Test on samples** (under 1 minute):
   ```bash
   IN=data/samples BATCHES="4" BASE=1 RUNS=1 bash scripts/run_benchmarks.sh
   ```
2. **Pilot on DIV2K** (about 10–15 minutes):
   ```bash
   BATCHES="100" RUNS=1 bash scripts/run_benchmarks.sh
   ```
3. **Full experiment** (about 2–2.5 hours, up to 3 if the laptop gets hot):
   ```bash
   bash scripts/run_benchmarks.sh
   ```

### Time estimate (measured on the project laptop)

Each image pass takes about 0.4 s whatever the thread count, because PNG load + save
(about 0.25 s) is serial I/O; only the filtering is parallel.

| Part | Work | Time |
|---|---|---|
| Strong scaling | (100 + 400 + 800) images × 4 configs × 3 runs = 15,600 passes | ~1 h 45 min |
| Serial reference (untimed, for the correctness check) | 1,300 passes | ~7 min |
| Weak scaling | 100 + 200 + 400 images × 3 runs + reference | ~18 min |
| Plots | | seconds |
| **Total** | | **~2 h 10 min + margin** |

The pilot's total time × about 10 gives a good estimate of the full run on real files.

### Before the full run

- Laptop plugged in, one fixed Windows power plan, sleep and screen-off disabled.
- Close browsers and other programs; do not use the laptop during the run.
- Disk: the run keeps overwriting ~800 processed PNGs in `data/output/bench` (4–5 GB).
- Optional: watch Task Manager (CPU, memory) and take screenshots for the report; run Intel
  VTune on one `--bench --configs 4 --runs 1` call for cache-miss figures.

### After the run

- `results/summary.md`: "Images whose output differed from the serial reference" must be **0**.
- Serial should not be slower than OpenMP 1 thread. If it is, the run was disturbed
  (background work, throttling): re-run.
- Commit the final results:
  ```bash
  git add results/*.csv results/summary.md && git commit -m "Benchmark results" && git push
  ```
  (The PNG graphs are ignored by git; keep copies for the report.)

---

## 5. Viva demo (about 10 minutes)

**Before the viva**
- Full benchmark results and graphs already done. Never run the full benchmark live.
- Laptop plugged in, other programs closed, UCRT64 terminal open in `/e/pdc-project`.
- Build once beforehand: `bash build.sh`.
- Backup if `data/input` is missing: `python scripts/make_sample_images.py --count 8 --out data/samples`.

**During the viva**
1. **GUI** (most visual):
   ```bash
   ./bin/pdc_filters --gui --input data/input --limit 20
   ```
   Toggle operations, move brightness/contrast/threshold, change the thread slider 1 → 2 → 4:
   times change, speedup grows, it always says "outputs match". Click the preview window first;
   keys: `n`/`p` next/previous image, `s` save, `b` run the whole folder with these settings, `q` quit.
2. **Batch demo** (progress, error handling, summary, load balance):
   ```bash
   ./bin/pdc_filters --input data/samples --ops bc,gray,blur,sharpen --threads 4 --preview 2
   ```
   Point out per-image progress, the skipped broken file, speedup, 0 mismatches, and the
   per-thread rows / busy / barrier-wait lines.
3. **Tiny live benchmark** (about 1 minute):
   ```bash
   ./bin/pdc_filters --bench --input data/input --limit 10 --no-save --configs serial,1,2,4 --runs 1 --csv results/viva.csv
   rm results/viva.csv
   ```
4. **Results:** open `results/summary.md` and the graphs. Explain Amdahl (serial fraction from
   Karp-Flatt), Gustafson (weak scaling), and why 4 threads give less than 4x (turbo frequency
   drops, shared memory bandwidth, serial PNG I/O).
5. **Code walkthrough:** `src/filters.cpp` → `processParallel()`: one parallel region per image,
   `omp for schedule(static)` over rows, ping-pong buffers (no data races), barrier between stages
   (blur needs neighbouring rows), integer kernels (bit-identical to serial).
   Cheat sheets: README section 4 ("How the code maps to the PDC course concepts") and
   `PROPOSAL_REVIEW.md` ("Things to be aware of").

---

## 6. Cleanup

You do **not** need to clean after every run: processed images and previews are overwritten
(same file names), and `run_benchmarks.sh` renames old `strong.csv` / `weak.csv` to
`*_old_<timestamp>.csv` before starting, so pilot runs never mix into the final averages.

Clean only in these cases:

| When | Command |
|---|---|
| After a manual `--bench` with your own `--csv` (it appends, never replaces) | `rm -f results/test.csv results/viva.csv` |
| Old CSVs moved aside by the script, once not needed | `rm -f results/*_old_*.csv` |
| Free disk space (several GB after a full run) | `rm -rf data/output/*` |
| You lowered the sample `--count` | `rm -rf data/samples && python scripts/make_sample_images.py --count 8 --out data/samples` |
| Rebuild from scratch | `rm -rf bin && bash build.sh` |

Reset everything except the dataset and final results, in one line:

```bash
rm -rf data/output/* data/samples results/test.csv results/viva.csv results/*_old_*.csv
```

(`data/output/.gitkeep` is hidden from `*`, so it survives; if it does get deleted, `git checkout data/output/.gitkeep` restores it.)

**Never delete:** `data/input` (the dataset), the final `results/strong.csv`, `weak.csv`,
`summary.md` and graphs, or anything in `src/`, `include/`, `scripts/`, `analysis/`, `docs/`.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Package 'opencv4' not found` | Old `build.sh`; current one picks `opencv5` automatically. |
| Exe exits silently, exit code 127 | Missing Qt6 DLLs: `pacman -S mingw-w64-ucrt-x86_64-qt6-base`; run from UCRT64. |
| `pacman` very slow / HTTP 429 errors | Mirror rate limiting; it falls back to other mirrors. Let it finish, never kill it mid-install. |
| `--threads must be at least 1` | Use 1 or more threads. |
| `invalid --configs entry` | Use `serial` or thread counts, e.g. `serial,1,2,4`. |
| Speedup above 4x on 4 threads, or negative Karp-Flatt | Timing noise (too few images/runs, laptop busy). Use more images and 3 runs. |
| "Matplotlib created a temporary cache directory" | Harmless warning. |
