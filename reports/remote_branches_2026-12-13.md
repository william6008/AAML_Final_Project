# 遠端分支與工作分工

2026-12-13（台北時間）。清理前 `origin` 共 29 條分支，遠端預設分支的別名 `origin/HEAD` 不另計。`main` 為 `a0b90b6`。表格保留清理前的分支與 commit 快照。27 條來源分支都已收進 `codex/inference-workspace`，其遠端分支已移除。遠端目前保留 `main` 和 `codex/inference-workspace`。組員的實作 commit 在 `main` 的歷史中。實驗分支沿用較早的基底時，表格描述的是該分支的新增工作。

## 提交紀錄中的分工

| Git 作者 | 已進 main | 其他工作 |
|---|---|---|
| `ivanyuchen` | `bf027c1` 新增 x86 TSC 與 op profiler。`a2eded2` 新增 `x86_sw_reduce_compute/`，在 host 記憶體中重寫圖，折疊 6 層無關 score 的 QK 路徑、共用 attention 列、縮最後 [CLS] tail。 | 實作與量測在獨立 x86 runner。細節見 [Reduce Compute](../x86_sw_reduce_compute/REDUCE_COMPUTE.md)。 |
| `SyncMeow` | `02597e3` 移植 CPU frontend、pipeline/cache 並調至 75 MHz。`82a169f` 恢復課堂 GCC 10 並驗板。`3a0e148` 做 INT8 elementwise 快路徑與板上 per-op profiler。`c5b5b1f` 做 16-row FC NPU 與 .sbss 修正。`4667b2b` 做 FC bias/requant/clamp 硬體化；也負責合併與驗板紀錄。 | 原 `feat/elementwise-lut` 的合併是 `a3b82bf`，目前無獨立遠端 ref。 |
| `william6008`（我們這邊） | `96895b4` 等 commit 完成共用 INT8 GEMM NPU、BRAM/MAC pipeline、FC/BMM 串接與模擬。後續完成常數 attention 剪枝、FC/BMM/SOFTMAX 相同列重用、最後 [CLS] 尾端縮列與產物忽略規則。 | 累積 LUT、BMM block dispatch、SOFTMAX ties、FC AXI writeback/read-ahead/paired bursts、MEAN packed sum、唯讀來源 cache clean、規格稽核及交接。原本的 16-row FC/requant engine 屬 `SyncMeow`。 |

`SyncMeow` 與 `ivanyuchen` 的 commit 都保留在 `main`，清理前其餘分支都使用 `codex/` 前綴。作者歸屬來自實作 commit 和路徑，協作時未提交到 Git 的內容不在這份紀錄中。

## 清理前的遠端分支

| 分支 | 快照 commit | 狀態 | 主要工作 |
|---|---|---|---|
| `codex/add-col-pair-lut` | `db6c80e` | 已進整合分支 | ADD 的查表擴至 column broadcast。累積 LUT 約 8.5 MiB。 |
| `codex/add-pair-lut` | `ae623c2` | 已進整合分支 | Prepare 枚舉兩個 INT8 輸入的 ADD 結果，Invoke 直接查表。 |
| `codex/attention-constant-prune` | `77817c7` | 已進 main | 用量化參數枚舉 256 個輸入，證明 MUL 為常數後依圖的使用關係剪掉上游。 |
| `codex/attention-row-reuse` | `e23f743` | 已進 main | BatchMatMul 比對 query row，逐 byte 相同才重用結果。 |
| `codex/bmm-adjacent-reuse` | `66ef69d` | 獨立分支 | 相鄰列重用實驗，保留紀錄，未採用。 |
| `codex/bmm-block` | `a8ff8ad` | 已進整合分支 | BatchMatMul 使用既有 16-row NPU block。五個公開樣本的 BMM 命令從 11,750 降到 2,390。 |
| `codex/cls-only-ffn` | `ca4b163` | 已進 main | 驗證最終 slice 的消費關係後，只計算最後 FFN 的 [CLS] 列。 |
| `codex/cls-tail-row-limit` | `fc9e11e` | 已進 main | 把最終已驗證只依賴 [CLS] 的 tail 擴到更多節點。 |
| `codex/fc-nonadjacent-reuse` | `a08efa0` | 獨立分支 | 非相鄰 FC 列 hash 搜尋加逐 byte 驗證。只少 42 次命令，未採用。 |
| `codex/fc-row-reuse` | `404270f` | 已進 main | FC 確認輸入列完全相同後複製輸出。 |
| `codex/gemm-kernel` | `e7450a5` | 已進 main | FC/BMM 共用 INT8 GEMM NPU，含 BRAM、MAC pipeline 與常數 attention 剪枝。 |
| `codex/gemm-readonly-cache-clean` | `e0c424b` | 獨立分支 | 唯讀 weights/bias 的完整 cache lines 略過 clean。QEMU 驗證 guard，板上 coherence 待驗。 |
| `codex/gemm-workspace` | `2a201e2` | 獨立分支 | 舊整合分支。與 main 共有 GEMM 和剪枝，分支新增單列結果 burst 與驗證紀錄。 |
| `codex/history-spec-audit` | `eea5e34` | 已進整合分支 | 以助教基準 5ace82f 比對 RTL ports、時鐘、AXI、平台評測流程與 TFLM 變更。 |
| `codex/mean-packed-sum` | `f5888cf` | 獨立分支 | 512-byte 對齊 INT8 MEAN 以字載入做 packed sum。RV32 微基準少 32.2% 指令，十組 host A/B 一致。 |
| `codex/mul-broadcast-pair-lut` | `ea24ac2` | 已進整合分支 | MUL 的 pair LUT 擴至 row broadcast。 |
| `codex/mul-pair-lut` | `8a219f7` | 已進整合分支 | Prepare 產生精確的 INT8 MUL pair LUT。 |
| `codex/npu-burst-results` | `f44d2f4` | 獨立分支 | 在舊單列 GEMM NPU 把 INT32 結果緩衝後用 AXI burst 寫回。 |
| `codex/npu-paired-weight-bursts` | `3aaedf3` | 獨立分支 | 合併 K=512 的兩列 FC 權重進單一 burst，另整合換列時提前發 AR。Vivado signoff 待驗。 |
| `codex/npu-requant-writeback` | `3972b68` | 已進整合分支 | FC block requant 連續送 W beat。75 MHz WNS +0.075 ns、WHS +0.010 ns。 |
| `codex/npu-weight-read-ahead` | `f9d443d` | 獨立分支 | FC 等 MAC drain 時先發下一列讀取。固定延遲測試從 79,768 降為 78,235 cycles。 |
| `codex/npu-write-prime` | `1453224` | 獨立分支 | 試在 AW 握手時讀第一個 BRAM word，代表性測量沒有額外改善。 |
| `codex/npu-write-stream` | `a1c715f` | 獨立分支 | 舊單列 NPU 的連續 W beat 實驗。75 MHz 通過實作，適用於舊 RTL 系列。 |
| `codex/softmax-max-ties` | `5d167c4` | 已進整合分支 | 零 cutoff 時只對 ties 正規化。五組公開輸入的 host SOFTMAX ticks median 下降 92.7%。 |
| `codex/softmax-row-reuse` | `b567f23` | 已進 main | 逐 byte 比對 INT8 SOFTMAX 的輸入列，相同時重用輸出。 |
| `codex/sqdiff-pair-lut` | `e1b5cf1` | 已進整合分支 | Prepare 產生精確的 INT8 SQUARED_DIFFERENCE pair LUT。 |
| `codex/sub-pair-lut` | `bd403a3` | 已進整合分支 | Prepare 產生精確的 INT8 SUB pair LUT。 |
| `codex/inference-workspace` | 本報告所在分支 | 整合 | 目前整合分支。累積 pair LUT、BMM block、SOFTMAX ties、FC writeback 與交接紀錄。 |
| `main` | `a0b90b6` | 上板基準 | 目前上板基準。五組公開測資全過，合計 3,553,764,650 cycles。 |
