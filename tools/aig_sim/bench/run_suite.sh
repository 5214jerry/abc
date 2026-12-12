#!/usr/bin/env bash
# Sweeps the GPU kernels and the interim CPU baselines over a subset of the
# benchmark suite, then summarizes. Arguments are gpu_benchmark filters
# (default: --subset core), e.g.
#   bash tools/aig_sim/bench/run_suite.sh --subset core --size-class large,huge
# Set SKIP_CPU=1 to run only the GPU sweep.
set -euo pipefail

cd "$(dirname "$0")/../../.."
manifest="$PWD/build/aig_bench/manifest.csv"
results="${RESULTS:-$PWD/build/aig_bench/results}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
runner="$results/gpu_benchmark"
filters=("$@")
if [[ ${#filters[@]} -eq 0 ]]; then
    filters=(--subset core)
fi
if [[ ! -f "$manifest" ]]; then
    echo "Missing $manifest: run make_suite.py and characterize.py first (see tools/aig_sim/bench/README.md)" >&2
    exit 1
fi
mkdir -p "$results"

{
    date --iso-8601=seconds
    echo "filters: ${filters[*]}"
    sha256sum "$manifest"
    uname -sr
    lscpu | awk -F: '/^Model name:/ {print $0}'
    "$cuda_home/bin/nvcc" --version | tail -n 1
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
} | tee "$results/environment.txt"

"$cuda_home/bin/nvcc" -std=c++17 -O3 -arch="${CUDA_ARCH:-native}" -lineinfo -Isrc \
    tools/aig_sim/gpu_sim.cu tools/aig_sim/benchmark.cpp -o "$runner"
cp "$manifest" "$results/manifest.csv"  # the circuit features these results belong to
"$runner" sweep "$manifest" "${filters[@]}" > "$results/timings.csv" 2> >(tee "$results/sweep.log" >&2)
if [[ "${SKIP_CPU:-0}" != 1 ]]; then
    "$runner" cpu "$manifest" "${filters[@]}" > "$results/cpu_timings.csv" 2> >(tee "$results/cpu.log" >&2)
else
    rm -f "$results/cpu_timings.csv"
fi
python3 tools/aig_sim/summarize_epfl.py "$results"
