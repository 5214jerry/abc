#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
results="$PWD/build/epfl_gpu"
dataset="$results/epfl"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
runner="$results/gpu_benchmark"
mkdir -p "$results/profiles"

if [[ ! -d "$dataset/.git" ]]; then
    GIT_TERMINAL_PROMPT=0 timeout 120s git clone --depth 1 --no-tags https://github.com/lsils/benchmarks.git "$dataset"
fi

{
    date --iso-8601=seconds
    git -C "$dataset" rev-parse HEAD
    uname -sr
    lscpu | awk -F: '/^Model name:/ {print $0}'
    "$cuda_home/bin/nvcc" --version
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
} | tee "$results/environment.txt"

"$cuda_home/bin/nvcc" -std=c++17 -O3 -arch="${CUDA_ARCH:-native}" -lineinfo -Isrc \
    tools/aig_sim/gpu_sim.cu tools/aig_sim/benchmark.cpp -o "$runner"
"$runner" sweep "$dataset" > "$results/timings.csv"
# Interim single-threaded CPU baselines on the same batches: V0 serial scalar, V1 bit-parallel.
"$runner" cpu "$dataset" > "$results/cpu_timings.csv"

nsys="${NSYS:-}"
if [[ -z "$nsys" ]]; then
    for candidate in /mnt/e/Nsight_Systems/target-linux-x64/nsys "$(command -v nsys || true)" \
                     "$cuda_home/bin/nsys" /opt/nvidia/nsight-systems/*/bin/nsys; do
        if [[ -x "$candidate" ]]; then
            nsys="$candidate"
            break
        fi
    done
fi

profile_systems() {
    local circuit="$1" patterns="$2" kernel="$3"
    local label="${circuit##*/}"
    local output="$results/profiles/${label}-${patterns}-${kernel}"
    echo "Nsight Systems $label / $patterns / $kernel"
    if timeout 90s "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --cuda-flush-interval=10 \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true --output="$output" \
        "$runner" profile "$dataset/$circuit.aig" "$patterns" "$kernel" 3 > "$output.log" 2>&1; then
        timeout 90s "$nsys" stats --force-export=true --force-overwrite=true --format csv \
            --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_gpu_trace \
            --output "$output" "$output.nsys-rep" >> "$output.log" 2>&1 || tail -n 12 "$output.log" >&2
    else
        tail -n 12 "$output.log" >&2
    fi
}

if [[ -n "$nsys" ]]; then
    "$nsys" --version | tee "$results/nsys_version.txt"
    for kernel in pattern gate tiled; do
        profile_systems arithmetic/bar 64 "$kernel"
        profile_systems arithmetic/div 4096 "$kernel"
        profile_systems arithmetic/multiplier 131072 "$kernel"
    done
    for kernel in gate tiled; do
        profile_systems arithmetic/hyp 4096 "$kernel"
    done
    for kernel in gate tiled tiled_pinned; do
        profile_systems random_control/mem_ctrl 131072 "$kernel"
    done
else
    echo "Nsight Systems CLI unavailable" >&2
fi

ncu="${NCU:-$(command -v ncu || true)}"
if [[ -z "$ncu" ]]; then
    for candidate in "$cuda_home/bin/ncu" "$cuda_home"/NsightCompute-*/ncu /opt/nvidia/nsight-compute/*/ncu; do
        if [[ -x "$candidate" ]]; then
            ncu="$candidate"
            break
        fi
    done
fi

profile_compute() {
    local patterns="$1" kernel="$2" function_name="$3"
    local output="$results/profiles/multiplier-${patterns}-${kernel}-ncu"
    echo "Nsight Compute multiplier / $patterns / $kernel"
    timeout 90s "$ncu" --profile-from-start off --kernel-name-base function --kernel-name "$function_name" \
        --launch-count 1 --clock-control none --cache-control none \
        --section SpeedOfLight --section Occupancy --section SchedulerStats --section WarpStateStats \
        --section LaunchStats --csv --page raw --log-file "$output.csv" \
        "$runner" profile "$dataset/arithmetic/multiplier.aig" "$patterns" "$kernel" 1 > "$output.log" 2>&1
}

if [[ -n "$ncu" ]]; then
    "$ncu" --version | tee "$results/ncu_version.txt"
    if profile_compute 131072 pattern SimulatePatterns; then
        profile_compute 4096 pattern SimulatePatterns || true
        profile_compute 131072 gate SimulateLevel || true
        profile_compute 131072 tiled SimulateTiles || true
    fi
else
    echo "Nsight Compute CLI unavailable" >&2
fi
