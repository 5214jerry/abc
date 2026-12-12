# AIG 模擬器的 CUDA backend（V3）

這個目錄是期末專題 **Workload-Aware AIG Simulation on Heterogeneous CPU-GPU Architectures** 中 Member B 的部分：組合邏輯 AIG 的 CUDA 模擬器，以及在 EPFL Combinational Benchmark Suite 上量測它的工具。

目錄內容：

- 三個 CUDA kernel：pattern-only、gate × pattern 和 tiled。
- 一個 benchmark runner，可做 EPFL sweep、Nsight profiling 和 tiled 設定窮舉。
- 兩個過渡用的單執行緒 CPU baseline：V0 serial scalar 和 V1 bit-parallel。

## 檔案

| 檔案 | 內容 |
|---|---|
| `gpu_sim.h` | 公開介面：電路與 batch 格式、`GpuSimulator`、計時欄位 |
| `gpu_sim.cu` | Kernels、tiled 程式產生、自動調校、傳輸與計時 |
| `tests/gpu_correctness.cpp` | 三個 kernel 對 CPU 參考版本的正確性測試 |
| `benchmark.cpp` | EPFL benchmark runner，以及 CPU baseline V0 和 V1 |
| `run_epfl.sh` | 下載測資、編譯、跑 GPU 和 CPU sweep、Nsight 擷取 |
| `summarize_epfl.py` | 把原始量測整理成中位數、加速比、trace 統計和圖 |
| `bench/` | 跨資料集的 AIG benchmark suite：下載、轉換、合成電路、結構特徵和 GPU 驗證（見 `bench/README.md`） |

## 共用格式（和 Member A、C 對齊）

- **電路 `AigCircuit`：**
  - Literal 是 `(node ID << 1) | complemented`。
  - Node 0 是常數 false，PI 依序佔 node 1 到 `input_count`。
  - `gates[i]` 產生 node `input_count + 1 + i`，只能讀比它前面的 nodes。
  - `outputs` 依 PO 順序排列。
- **批次 `PackedBatch`：**
  - 每個 64-bit word 帶 64 個 patterns，pattern `p` 在其所屬訊號那一列第 `p / 64` 個 word 的第 `p % 64` 個 bit。
  - 輸入是 PI-major，輸出是 PO-major，每個訊號佔 `PackedWordCount(pattern_count)` 個連續 words。
  - 輸出多出來的 padding bits 一律為 0。

```cpp
#include "gpu_sim.h"
using namespace aig_sim;

GpuSimulator sim(circuit);                                  // 驗證並上傳電路一次
GpuBatchResult result = sim.Run(inputs, GpuKernel::Tiled);  // 回傳時輸出已在 host

// 連續處理同尺寸批次時重用輸出 buffer，避免每批的 page fault
PackedBatch outputs;
GpuRunInfo info = sim.Run(inputs, GpuKernel::Tiled, outputs);

// 用 page-locked host memory，傳輸約快 2 倍
const std::size_t n = inputs.pattern_count;
PinnedWords in(inputs.words.size()), out(circuit.outputs.size() * PackedWordCount(n));
info = sim.Run(n, in.data(), out.data(), GpuKernel::Tiled);
```

`GpuTimings` 分開記錄以下時間，host 和 device 的區間可以重疊：

- `h2d_ms`、`kernel_ms`、`d2h_ms`：三個步驟各自在 CUDA stream 上的時間。
- `device_ms`：從第一次傳入到最後一次傳出的 device 區間。
- `host_launch_ms`、`host_wait_ms`：host 提交 kernel 和等待同步的時間。
- `tune_ms`：自動調校時間，只有每種批次大小的第一批會付。
- `wall_ms`：端到端時間。

另外記錄 kernel launch 次數。`GpuLaunchInfo` 記錄 device memory 用量和 tiled 的 launch 設定。

## Kernels

| Kernel | 平行方式 | 每批 launch 次數 |
|---|---|---:|
| `PatternOnly` | 每個 thread 負責一個 64-bit word，依序算完整張 AIG | 1 |
| `GatePattern` | 每個 AIG level 一次 launch，threads 分攤該 level 的 (gate, word) 組合 | depth + 1 |
| `Tiled` | 每個 block 負責一段 words（tile），block 內依 level 分攤 (gate, word)，level 之間用 `__syncthreads()` | 1 |

Tiled 是依 profile 優化後的版本，有三個重點：

- **一次 launch：** 用 block 內的 barrier 取代 gate × pattern 每個 level 的 kernel 邊界。hyp 每批從 24,802 次 launch 變成 1 次。
- **重用值槽位：** 主機端先算出每個值最後被讀取的 level，該 level 之後就釋放槽位給後面的 gates 用。槽位放得進 shared memory 就放 shared，否則放每個 block 自己的 global 區域，由 L2 快取。每個 level 的 gate 描述也會先成批搬進 shared memory。
- **自動調校：** 每種批次大小第一次執行時，在 GPU 上實測 tile 寬度、block 大小和槽位位置的候選設定，挑最快的並快取。和窮舉最佳相比，kernel 時間平均只多 2.2%，最差 1.22 倍。調校成本中位數 14 ms，最多 1.4 s（`hyp`，131,072 patterns）。`TiledOptions` 可以固定設定，跳過調校。

分段 pipeline 讓傳輸和運算重疊，但只是選用功能，用 `TiledOptions::max_chunks` 開啟，且只適用 pinned batch。原因是它在 WSL2 的 RTX 4060 Laptop GPU 上沒有變快：切段後每段的 tiles 變少，WDDM 也限制了重疊。

## 編譯與測試

在 WSL 的 repo 根目錄執行，需要 CUDA 12 和 C++17。Benchmark 用 ABC 的 MiniAIG 讀 AIGER，所以要加 `-Isrc`。

```bash
nvcc -std=c++17 -O2 -arch=native tools/aig_sim/gpu_sim.cu tools/aig_sim/tests/gpu_correctness.cpp \
    -o build/gpu_correctness && ./build/gpu_correctness

mkdir -p build/epfl_gpu
nvcc -std=c++17 -O3 -arch=native -lineinfo -Isrc tools/aig_sim/gpu_sim.cu tools/aig_sim/benchmark.cpp \
    -o build/epfl_gpu/gpu_benchmark
```

| 命令 | 作用 |
|---|---|
| `gpu_benchmark sweep EPFL_DIR` | 四種 GPU 模式 × 5 種批次大小，各暖機兩次再輪流量九次，輸出 CSV |
| `gpu_benchmark cpu EPFL_DIR` | 在同樣的批次上量 CPU V0 和 V1，輸出逐字比對 GPU |
| `gpu_benchmark profile FILE.aig PATTERNS MODE REPEATS` | 給 Nsight 用，只在 `cudaProfilerStart/Stop` 之間計時 |
| `gpu_benchmark tune FILE.aig PATTERNS` | 窮舉 tiled 設定，並和自動調校的選擇並列 |

四種 GPU 模式是 `pattern`、`gate`、`tiled` 和 `tiled_pinned`。最後一個使用 `cudaHostAlloc` 配置的 host buffers。

完整流程會下載 [EPFL 測資](https://github.com/lsils/benchmarks)、跑兩種 sweep，再用 Nsight 擷取代表性案例：

```bash
bash tools/aig_sim/run_epfl.sh
python3 tools/aig_sim/summarize_epfl.py --plot   # --plot 需要 Matplotlib
```

結果寫在 `build/epfl_gpu/`：

- **原始量測：** `timings.csv`、`cpu_timings.csv`
- **整理後的報表：**
  - `summary.csv`：中位數與四分位數
  - `speedup.csv`：tiled 對原始 GPU kernel 的加速比
  - `cpu_speedup.csv`：各 GPU 模式對 V0 和 V1 的加速比，含端到端和只看 kernel
  - `profile_summary.csv`：Nsight trace 統計
- **圖：** `latency.png`

在 Windows 上 checkout 時（`core.autocrlf=true`），`run_epfl.sh` 會是 CRLF。先轉成 LF 再執行：

```bash
tr -d '\r' < tools/aig_sim/run_epfl.sh > tools/aig_sim/.run_epfl_lf.sh && bash tools/aig_sim/.run_epfl_lf.sh
```

## 正確性

`tests/gpu_correctness.cpp` 用逐 pattern 的 CPU 參考版本比對三個 kernel，涵蓋：

- 反相 literal 和常數
- 沒有 AND gate、沒有輸入或沒有輸出的電路
- 讓 packed word 或 CUDA block 不滿的 pattern 數
- 每種 tiled 路徑：shared 和 global 槽位、block 迴圈處理多個 tiles、比批次還寬的 tile、分段 pipeline
- 重用輸出 buffer 的 `Run`

Kernel 共用 device 輸出 buffer，所以測試會先寫入錯誤值，避免漏寫的輸出剛好留著上一次的正確結果。

另以 mutation testing 確認測試會失敗，6 個注入的 tiled 錯誤都被抓到：

- 缺少 tail mask
- 槽位提早釋放
- PO 槽位隨 driver 釋放
- 忽略反相
- shared memory 中的 gate 索引錯誤
- 漏掉最後一個 phase

Benchmark 的暖機會逐字比對四種 GPU 模式的所有輸出，CPU V0 和 V1 的輸出也逐字比對 GPU。

## 結果摘要

量測環境：2026-12-08，RTX 4060 Laptop GPU（24 SM，8 GiB），Intel Core i5-13500HX，Ubuntu WSL2，CUDA 12.6，20 顆 EPFL 電路 × 64 到 131,072 patterns。

**Tiled + pinned 對兩個原始 GPU kernel 中較快的那個：**

- 端到端幾何平均快 **1.98 倍**，100 個組合中 96 個較快。
- 只看 kernel，幾何平均快 **3.54 倍**，100 個全部較快。
- Device memory 最多從 3.28 GiB 降到 597 MiB（`hyp`，131,072 patterns）。

**對 CPU baseline：** 加速比是 CPU 時間除以 GPU 端到端 `wall_ms`，GPU 時間含傳輸。表中為 20 顆電路的幾何平均，括號內是 GPU 較快的電路數。

| Patterns / batch | Pattern-only vs V0 | Gate × pattern vs V0 | Pattern-only vs V1 | Gate × pattern vs V1 | Tiled + pinned vs V1 |
|---:|---:|---:|---:|---:|---:|
| 64 | 0.27×（1） | 0.24×（4） | 0.006×（0） | 0.005×（0） | 0.01×（0） |
| 512 | 2.07×（16） | 1.96×（13） | 0.03×（0） | 0.03×（0） | 0.09×（0） |
| 4,096 | 13.9×（20） | 15.3×（20） | 0.23×（0） | 0.25×（5） | 0.71×（9） |
| 32,768 | 87.7×（20） | 93.7×（20） | 1.48×（14） | 1.58×（13） | 4.29×（17） |
| 131,072 | 279×（20） | 238×（20） | 4.61×（18） | 3.94×（17） | 10.3×（20） |

- **批次大小決定勝負：** 小批次時 GPU 的固定成本約 0.2 ms，包括傳輸、launch 和同步，這時 GPU 輸給 V1。
- **電路結構的影響：**
  - 加速比主要隨電路規模（AND 數）增加。
  - 控制規模後，level 越寬，對 CPU 的優勢越大。
  - I/O 多的電路在大批次時受傳輸限制。131,072 patterns 時，傳輸佔 `mem_ctrl` 端到端時間的 61%。

## 已知限制

- **CPU baseline 是過渡版本：** V0 和 V1 是單執行緒、沒有 SIMD 的過渡版本，等 Member A 的實作完成後替換。替換方式是在 `benchmark.cpp` 的 `kCpuModes` 加入簽名為 `void(const AigCircuit&, const PackedBatch&, PackedBatch&)` 的函式。還沒有和 SIMD + OpenMP 的 V2 比較。
- **沒有硬體計數器：** WSL2 下 Nsight Compute 回報 `ERR_NVGPUCTRPERM`，量不到 occupancy、DRAM/L2 頻寬和 coalescing 效率。
- **非常深的大電路仍慢：** `hyp` 在 131,072 patterns 時，同時存活的值遠超過 L2，每個 level 都要等 DRAM，tiled 只比原始 kernel 快 1.22 倍。
- **WDDM 的限制：**
  - 分段 pipeline 時，計時 event 會讓各 stream 序列化，所以分段時只量整體區間，`h2d_ms`、`kernel_ms` 和 `d2h_ms` 記為 0。
  - 「分段時必須等待所有段落」這項要求在 WDDM 上無法以測試驗證。
- **量測環境：** 這張 GPU 同時驅動顯示器，所以加速比一律以同一輪量測計算。
