# AIG benchmark suite

用來比較 V0 到 V5 的共同測資。蒐集公開資料集中的組合與循序電路，再加上可控制結構的合成電路，涵蓋不同的規模、深度、level 寬度和 fanin 區域性。所有電路都轉成 `benchmark.cpp`（MiniAIG reader）可直接讀取的格式：組合邏輯、已正規化、binary AIGER。

電路本身不進 git，用腳本重新產生。合成電路使用固定 seed，每次產生的結果都相同。

## 產生

在 WSL 的 repo 根目錄執行，需要 Python 3 和 NumPy，以及一個 Linux 版的 ABC（`make` 會產生 `./abc`）：

```bash
python3 -I tools/aig_sim/bench/make_suite.py --abc ./abc   # fetch + convert + generate，約 2 分鐘
python3 tools/aig_sim/bench/characterize.py                # 寫出 manifest.csv；用到 NumPy，所以不加 -I

# 用 benchmark.cpp 相同的 MiniAIG reader 讀每顆電路，並把三種 GPU kernel 和 CPU 參考版本比對
nvcc -std=c++17 -O2 -arch=native -Isrc -Itools/aig_sim tools/aig_sim/gpu_sim.cu \
    tools/aig_sim/bench/validate_suite.cpp -o build/aig_bench/validate_suite
build/aig_bench/validate_suite build/aig_bench/suite 1000
```

`make_suite.py` 用 `-I` 執行，是因為它會解壓縮下載來的檔案；`characterize.py` 只讀已轉換好的 AIGER。

也可以分段執行：`make_suite.py fetch`、`make_suite.py convert` 和 `make_suite.py generate`。已經存在的檔案會跳過，所以中斷後可以接著跑。加上 `--with-mtm` 會另外下載 EPFL MtM 的三顆電路，每顆超過一千萬個 AND，下載檔約 2 GB。

輸出位置是 `build/aig_bench/`：

| 路徑 | 內容 |
|---|---|
| `suite/<family>/<name>.aig` | 電路 |
| `manifest.csv` | 每顆電路的結構特徵，欄位見下方 |
| `conversion.csv` | 每次轉換的結果：ok、too_small、duplicate、failed 或 timeout |
| `sources.csv` | 各資料集的 URL，以及下載檔的 SHA-256 或 git commit |
| `downloads/`、`extract/` | 原始下載檔與解壓結果 |

## 轉換規則

- 讀進 ABC 後先 `strash`。循序電路再用 `comb` 在 latch 處切開：latch 輸出變成 PI，latch 輸入變成 PO，模擬的是一個 clock cycle 的組合邏輯。原本的 latch 數記在 `orig_latches` 欄位。
- 少於 100 個 AND 的電路不收。
- 輸出不含 symbol table 和註解，所以同一顆電路每次產生的位元組都相同。HWMCC 的 bad-state 和 constraint 輸出會併入一般 PO，接在原本的 PO 後面。
- 去除重複：轉換後 AIGER 內容完全相同的電路只保留一份，依 family 順序保留先出現的那一份。重複的紀錄寫在 `conversion.csv`。HWMCC'20 中同一設計只換 property 的版本（`-p038`、`-p048` 等）只轉第一顆。
- OpenABC-D 中名稱和 EPFL、ISCAS'85、MCNC 或 IWLS 2005 重複的設計不下載。

## Families

| Family | 來源 | 數量 | AND 範圍 | Depth 範圍 | 結構特色 |
|---|---|---:|---:|---:|---|
| `epfl` | EPFL Combinational Suite 原始版（arithmetic + random/control） | 20 | 174–214,335 | 3–24,801 | proposal 指定的主要比較對象 |
| `epfl_best` | EPFL best_results 的 LUT-6 最佳解（size 與 depth 兩種）strash 成 AIG | 37 | 141–4,099,146 | 6–23,912 | 同功能、不同結構；depth 版大幅變淺變寬 |
| `epfl_opt` | EPFL 原始版經 ABC `resyn2`、`dc2` 優化 | 36 | 108–211,689 | 8–24,882 | 同功能，規模略小 |
| `iscas85` | ISCAS'85（C432–C7552） | 10 | 209–2,337 | 20–120 | 經典組合電路，小型 |
| `mcnc` | MCNC / LGSynth91 組合電路 | 39 | 105–4,123 | 5–50 | 小型控制與 PLA 類 |
| `iscas89` | ISCAS'89（`comb` 切開 latch） | 31 | 103–12,310 | 9–55 | 小型循序電路 |
| `itc99` | ITC'99 b01–b22（`comb`） | 26 | 129–163,520 | 11–138 | 中大型處理器類，含 b17–b19 |
| `iwls2005` | IWLS 2005 OpenCores 與 Gaisler/Faraday 大型設計（`comb`） | 27 | 204–889,019 | 9–94 | 真實設計，含 leon2/leon3/netcard 等約 80 萬 AND |
| `openabcd` | OpenABC-D 的 IP（bench） | 19 | 1,577–245,046 | 14–818 | 真實 IP：AES、SHA、FPU、DFT、RISC-V 等 |
| `hwmcc11` | HWMCC'11 multi-property（`comb`，property 當 PO） | 23 | 118–31,613 | 6–334 | 形式驗證電路 |
| `hwmcc20` | HWMCC'20 bit-level（`comb`，同設計不同 property 只留一顆） | 166 | 136–545,028 | 17–5,004 | 形式驗證電路，種類最多 |
| `synth_abc` | ABC `gen`：ripple-carry adder、multiplier、sorter、mesh | 16 | 444–522,754 | 63–32,768 | 參數化規模；adder 是極深極窄的極端 |
| `scaled` | 6 顆 EPFL 電路用 `double` 複製 2–16 份並排 | 24 | 10,832–512,960 | 70–5,058 | depth 固定、寬度倍增，用來找 CPU/GPU 交叉點 |
| `synth_random` | 分層隨機 AIG：總 AND（16K、128K、1M）× depth（8–8192）× fanin 區域性（local、global） | 34 | 16,384–1,179,392 | 11–8,192 | 直接控制 depth、寬度與值的存活時間 |

合計 508 顆電路，約 40M 個 AND。依規模分：tiny 112、small 147、medium 178、large 58、huge 13（以 2026-12-11 產生的版本為準）。

## manifest.csv 欄位

| 欄位 | 意義 |
|---|---|
| `pis`、`pos`、`ands` | 轉換後的 PI、PO 和 AND 數 |
| `size_class` | 依 AND 數分級：tiny < 1K ≤ small < 10K ≤ medium < 100K ≤ large < 1M ≤ huge |
| `depth` | PO 的最大 level，PI 的 level 為 0 |
| `avg_width`、`max_width`、`median_width` | 每個 level 的 AND 數 |
| `width_cv` | level 寬度的變異係數；越大代表寬度越不平均 |
| `max_width_frac` | 最寬那一層占全部 AND 的比例 |
| `fanout_mean`、`fanout_max` | 每個 PI 和 AND 被 AND 與 PO 參考的次數 |
| `compl_frac` | AND fanin 中反相邊的比例 |
| `edge_span_mean` | AND 和其 fanin 的 level 差平均；越大代表值要保存越久，區域性越差 |
| `edge_span1_frac` | level 差為 1 的 fanin 比例 |
| `peak_live`、`peak_live_frac` | 逐 level 計算時，同時需要保存的值的最大數量，以及它占 PI 加 AND 總數的比例。PO 的值保存到最後。這個數字對應 tiled kernel 的槽位需求 |
| `const_pos` | 接到常數的 PO 數 |
| `io_per_and` | (PI + PO) / AND；越大代表傳輸占比越高 |
| `value_bytes_per_64` | 每 64 個 patterns 存下所有值所需的位元組數，即 8 × (1 + PI + AND) |
