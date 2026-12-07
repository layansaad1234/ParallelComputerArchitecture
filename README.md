# ARTI 503 – Parallel Monte Carlo VaR

## Overview
This program is the OpenMP parallel version of the Stage 1 sequential Monte Carlo
simulation for one-year Value at Risk (VaR).

The financial formulas, seed, return distribution, loss definition, VaR
nearest-rank calculation, and output metrics are retained. To preserve the exact
Stage 1 random-number sequence, annual returns are generated sequentially.
The scenario valuation and loss-aggregation loop is parallelized with OpenMP.
Sorting remains sequential.

## Requirements
- A C++ compiler with C++17 support
- OpenMP support

## Compile

### Linux / GCC
```bash
g++ -std=c++17 -O2 -fopenmp parallel_var.cpp -o parallel_var
```

### macOS
One option is to install GCC using Homebrew:
```bash
brew install gcc
```
Then use the GCC version installed on your system (for example):
```bash
g++-15 -std=c++17 -O2 -fopenmp parallel_var.cpp -o parallel_var
```
Replace `g++-15` with the version available on your Mac. Alternatively, install
`libomp` and configure Apple Clang with the include and library paths provided
by Homebrew.

## Run

Run all Stage 1 problem sizes (10,000, 100,000, and 1,000,000) using the
compiler/OpenMP default maximum thread count:
```bash
./parallel_var
```

Run one problem size with a selected number of threads:
```bash
./parallel_var 100000 4
```

General format:
```bash
./parallel_var [N] [number_of_threads]
```

Examples:
```bash
./parallel_var 10000 1
./parallel_var 10000 2
./parallel_var 10000 4
./parallel_var 10000 8
./parallel_var 1000000 8
```

Each configuration is executed three times, and the average execution time is
reported. Use the same N and thread counts as the sequential benchmark when
comparing performance.

## Parallelization details
- `schedule(static)` divides the loop iterations into approximately equal,
  contiguous chunks among the OpenMP threads.
- Each iteration writes to a unique `losses[i]` location.
- `reduction(+:totalLoss, lossCount)` combines each thread's local sum and
  loss count safely, avoiding race conditions.
- Random-number generation and `std::sort` remain sequential.
