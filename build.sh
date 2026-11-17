#!/usr/bin/env bash
# Build with g++ -O2 -fopenmp (run inside the MSYS2 UCRT64 shell on Windows, or any Linux shell).
set -e
cd "$(dirname "$0")"
mkdir -p bin
g++ -std=c++17 -O2 -fopenmp -Wall -Iinclude src/filters.cpp src/gui.cpp src/main.cpp -o bin/pdc_filters \
    $(pkg-config --cflags --libs opencv4)
echo "Built bin/pdc_filters"
