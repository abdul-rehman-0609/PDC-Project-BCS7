#!/usr/bin/env bash
# Full experiment from the proposal (run in the MSYS2 UCRT64 shell from the project root).
#   Strong scaling: batches of 100 and 200 images x {serial, OMP 1, 2, 4 threads} x 3 runs = 24 runs
#   (the proposal planned 100/400/800; reduced to 100/200. Override with BATCHES="100 400 800")
#   Weak scaling:   ~equal pixels per thread: BASE images x threads, for 1, 2, 4 threads, 3 runs each
# Before running: plug in the laptop, fix the Windows power plan, close other programs.
set -e
cd "$(dirname "$0")/.."
BIN=bin/pdc_filters
IN=${IN:-data/input}            # DIV2K images
OPS=${OPS:-bc,gray,blur,sharpen}
BATCHES=${BATCHES:-"100 200"}
BASE=${BASE:-50}                # weak scaling: images per thread (50, 100, 200 images on 1, 2, 4 threads)
RUNS=${RUNS:-3}
mkdir -p results

# Start from fresh CSVs: the tool appends, and plot_results.py averages every row,
# so earlier pilot runs would otherwise be mixed into the final means. Old files are kept, renamed.
STAMP=$(date +%Y%m%d_%H%M%S)
for f in results/strong.csv results/weak.csv; do
  if [ -f "$f" ]; then mv "$f" "${f%.csv}_old_$STAMP.csv"; echo "moved old $f aside"; fi
done

for N in $BATCHES; do
  $BIN --bench --input "$IN" --output data/output/bench --ops "$OPS" --limit "$N" \
       --configs serial,1,2,4 --runs "$RUNS" --label strong --csv results/strong.csv
done

for T in 1 2 4; do
  $BIN --bench --input "$IN" --output data/output/bench --ops "$OPS" --limit $((BASE * T)) \
       --configs "$T" --runs "$RUNS" --label weak --csv results/weak.csv
done

python analysis/plot_results.py
