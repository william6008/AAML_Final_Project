# AAML Final Project 最終優化與分工報告

更新日期為 2026-12-18。`6880a33` 整合 75 MHz 算子硬體與 BMM，最後再納入 `70530a7` 的唯讀 GEMM cache clean 優化。執行平台是 Arty A7-100T、TinyRISC-V RV32IM、TensorFlow Lite Micro，模型為課程原版 BERT-Medium INT8，sequence length 125，輸出兩個分類分數。最終版本採用 75 MHz、8 MB tensor arena，五筆公開測資的 Invoke 總耗時以三輪中位數計，為 **828,455,379 cycles，11.046 秒**，平均每筆約 **2.209 秒**，三輪各五筆 golden 全部通過。

本報告以 Git 作者、實作 commit、逐項實驗報告及最終板測為依據。姓名沿用 repository 的帳號。`36c0b5b` 完成乾淨建置與板測，`70530a7` 沿用同一份 75 MHz bitstream 完成最後的韌體板測。原始量測與建置方式記錄在 [最終驗證紀錄](final_submission_validation.md)。

## 1. 每個人的實際分工

| 成員 | 最終版本內的主要工作 | 實作依據 |
| --- | --- | --- |
| william6008／William，使用 Codex 協作 | FC／BMM 共用 INT8 GEMM NPU、BRAM 與 MAC pipeline、常數 attention 剪枝、FC／BMM／SOFTMAX 相同列重用、最後 CLS tail 縮列、BMM 16-row 軟體派送、唯讀 GEMM cache clean、75 MHz 最終整合與驗證 | `96895b4`、`75ab586`、`36a5b89`、`77817c7`、`e23f743`、`b567f23`、`404270f`、`ca4b163`、`fc9e11e`、`a8ff8ad`、`36c0b5b`、`ba74379`、`e0c424b`、`70530a7` |
| SyncMeow | CPU frontend／pipeline／cache 移植與 75 MHz CPU、GCC 10 建置與早期板測、O1 elementwise 快路徑、原始 16-row FC 硬體、bias／requant／clamp 硬體化、BSS 初始化修正 | `02597e3`、`82a169f`、`3a0e148`、`c5b5b1f`、`4667b2b` |
| ivanyuchen | x86 TSC 與算子 profiler、15 條新增算子硬體路徑及 TFLM 串接、Softmax 定點硬體、小型 RESHAPE 由 CPU 複製的門檻 | `bf027c1`、`25883ed`、`d05c8f7`，整合提交為 `0e33318`、`fdfeccf` |

BMM 16-row 派送由 William 實作，使用 SyncMeow 先前完成的 block engine。ivanyuchen 的算子硬體延續既有 GEMM engine，再擴充 elementwise、資料搬移、row reduction、lookup 和 scalar conversion。最終成果結合三人的實作。各階段在不同版本上量測，以下列出累積成效，個別成員的加速倍率會受既有優化影響。

## 2. William 的優化

### 共用 GEMM NPU 與時序處理

把 FullyConnected 和 BatchMatMul 的 INT8 dot product 送進同一個 NPU，以 INT32 累加。早期硬體每拍平行處理四組 INT8 乘加。將向量緩衝改為同步 BRAM 讀取，再把乘法、加總與累加拆成 pipeline，改善暫存器面積與 setup timing。FC 與 BMM 的 TFLM patch、軟硬體介面、cache clean／invalidate 及 fallback 也在這個階段串接。後來的 16-row engine 在此介面上擴充。[初期進度](progress_2026-12-10.md)

### 以量化參數證明 attention 路徑可剪枝

Prepare 階段枚舉 INT8 MUL 的 256 種可能輸入。量化結果若始終相同，推論時直接填常數，再依 tensor 使用關係跳過失去使用者的上游 FC／BMM。此模型八條 attention scale 路徑中有六條符合條件，另有一條 mask MUL 符合。判斷依據是模型的量化參數與圖依賴。[常數剪枝](attention_prune_2026-12-11.md)

### 相同列重用與 CLS tail

BMM 和 Softmax 將輸入列與第 0 列逐 byte 比較，FC 與相鄰列逐 byte 比較。相同時重用先前輸出，其他情況照常計算。Prepare 同時檢查最後的 slice、residual、LayerNorm 與 FFN 依賴，只在確認最後輸出僅需要 CLS 列時縮減尾端工作。早期累積實驗讓五筆 host GEMM 命令由 **110,010 降至 29,285，減少 73.4%**。該命令數屬早期四路 NPU 與 host emulation 階段。[累積實驗](optimization_summary_2026-12-11.md)

### BMM 使用既有 16-row block command

把符合 depth、offset、alignment 和 stride 條件的 query 列分組，每組最多 16 列，共用一次矩陣讀取。CPU 仍用原本的 TFLM 算式重新量化 INT32 結果，相同列重用與單列 fallback 繼續生效。

75 MHz、原模型的整合前五筆加速推論為 **1,028,690,560 cycles／13.715 秒**。加入 BMM dispatch 後，乾淨建置重測為 **859,576,126 cycles／11.461 秒**，cycles 減少 **16.44%**。單筆 profile 中，BMM GEMM 命令從 **2,321 降至 449**，對應 matrix bytes 從 **18,629,632 降至 3,653,632**。profile 有額外 counter 開銷，因此另列於完整 Invoke 延遲之外。[最終驗證](final_submission_validation.md)

### 唯讀矩陣與 bias 的 cache clean

當完整的 cache line 落在連結器的 `.rodata` 範圍內，GEMM 可略過該來源的 clean。可寫 buffer 與跨區段邊界照常清除，fence 及輸出的 clean／invalidate 照原有流程。最終板測的 t 中位數由 **859,576,126 降至 828,455,379 cycles**，減少 **3.62%**。三輪 logits 都與上一版逐位元組一致。[實作與量測](gemm_readonly_clean.md)

### 最終整合與時脈恢復

以 ivanyuchen 已上板的 70 MHz 算子硬體為起點，先完成五筆驗證，再以同一套 RTL 試 75 MHz。75 MHz 完成布線與板測後，加入 BMM dispatch。最後使用原 WSL 專案中的乾淨追蹤檔快照，從空 build 目錄跑原版 make prog、單工 make sw_build 與原版 make run，完成重現驗證。[75 MHz 基準](board_75mhz_validation.md)

## 3. SyncMeow 的優化

### CPU 與建置環境

移植 decoupled frontend、pipeline 和 cache，將 CPU 調到 75 MHz。恢復課程使用的 SiFive GCC 10.1 工具鏈並完成早期板測。另將 `.sbss`／`.scommon` 收進 crt0 的 BSS 清零範圍，讓快路徑的零初始化狀態能正確運作。

### O1 elementwise 快路徑

ADD／SUB／SQUARED_DIFFERENCE 對各 INT8 operand 建立 256-entry rescale 表，MUL 針對模型的 broadcast 方式執行精確算式，單一值 operand 可轉為 256-entry output lookup。MEAN 對最後一軸直接整數加總，再沿用原本的 finalization。

當時板上單筆 elementwise 合計由 **1.929G 降至 0.484G cycles**。五筆完整 Invoke 由 **16,219,660,863 降至 9,181,657,168 cycles**，累積結果減少約 **43.4%**。最終版本也保留這些軟體路徑供 CPU 執行的情境使用。[O1 板測](o1_p3_elementwise_2026-12-11.md)

### O2-A，FC 每次處理 16 列

把 16 列 activation 放入不同 BRAM banks，每個權重 word 同時供應 16 × 4 組 INT8 MAC，減少重複從 DDR 讀權重。五筆 Invoke 降至 **4,966,893,438 cycles**，比 O1 累積結果少約 **45.9%**。這個 block engine 後來也被 William 的 BMM dispatch 使用。[FC multirow](o2_p3_fc_multirow_2026-12-11.md)

### O2-B，FC bias／requant／clamp 硬體化

在 NPU 中加 bias，以與 TFLM 相同的 double-rounding 固定點算式重新量化，加 output zero point 並截限，再直接寫回 INT8。五筆 Invoke 降至 **3,553,764,650 cycles**，比 O2-A 少約 **28.5%**。最終版本仍使用這套 FC block／requant 架構。[FC requant](o2b_p3_requant_2026-12-11.md)

## 4. ivanyuchen 的優化

### Profiling 與 15 條算子硬體路徑

先建立 x86 TSC 與 per-op profiler，再把矩陣乘法以外的主要成本移到新增的向量與純量引擎。

| 算子 | 實作方式 |
| --- | --- |
| ADD／SUB／MUL／SQUARED_DIFFERENCE | INT8 算術、broadcast 位址與 TFLM requantization |
| RESHAPE／STRIDED_SLICE／TRANSPOSE／GATHER | DDR byte-strobed transfer、轉置列位址與 embedding index 搬移 |
| MEAN | Signed row sum 與精確輸出 threshold 搜尋 |
| SOFTMAX | Row maximum、exponential lookup、固定點總和、gemmlowp reciprocal 與 INT8 requantization |
| TANH／RSQRT | Prepare 依 TFLM 參數產生輸出 lookup |
| CAST／QUANTIZE／DEQUANTIZE | 模型 tensor 類型的 binary32 轉換與量化 threshold 搜尋 |

原始 70 MHz 板測，同韌體的 GEMM 搭配 CPU 模式為 **50.437 秒**，開啟新增算子硬體後為 **14.477 秒**，同頻約 **3.48 倍**。兩者五筆全過且 logits byte-identical。這套算子硬體在最終版本已重新驗證為 75 MHz。[原始實作](https://github.com/william6008/AAML_Final_Project/commit/25883ed86832f00655b2f4b92aa2bdf39d367de2)

`d05c8f7` 加入 RESHAPE 的 4 KiB 門檻，讓較小的複製使用 CPU，避免小量工作負擔硬體派送成本。其原始資料相同位址時沿用 in-place 行為。

### Reduce Compute 研究

ivanyuchen 另實作 graph rewrite，證明六個 attention block 的 score 依賴可消除後，折疊 QK、共用 attention 列，並縮減 CLS tail。host 模型節點由 **358 降至 311**，五筆測試輸出一致，TSC ticks 減少約 **32.7%**。同時研究 BMM 精確零值略過與 Softmax 指數快取。[Reduce Compute 紀錄](https://github.com/william6008/AAML_Final_Project/blob/0cd5754/x86_sw_reduce_compute/REDUCE_COMPUTE.md)

`bert-op-hardware` 的選配 reduced model 也記錄了 70 MHz 板測 **12.542 秒**。這項研究使用改寫後的模型圖。最終繳交設定選用課程原版模型，成效表以原版模型三輪板測的 **11.046 秒**中位數為準。[選配模型板測](https://github.com/william6008/AAML_Final_Project/blob/d05c8f7/README.md#reduce-compute-on-the-fpga)

## 5. 歷史實驗的保留位置

William 的 `codex/inference-workspace` 保留了完整實驗史。下表記錄其研究成果與驗證程度，方便對照最終版本的採用範圍。

| 實驗 | 量測或結論 | 最終採用範圍 |
| --- | --- | --- |
| ADD／MUL／SQDIFF／SUB pair LUT 與 broadcast 擴充 | 四類完整表累積約 8.5 MiB，host 精確比對通過 | 原始實驗保留於整合分支，最終 elementwise 使用 O1 與新增算子硬體 |
| 零 cutoff 的 Softmax ties 計數 | 五筆 host Softmax median ticks 約減少 92.7% | 最終 Softmax 使用 ivanyuchen 的硬體路徑 |
| Packed INT8 MEAN | 四列 RV32 微基準少 32.2% guest instructions | 最終 MEAN 使用算子硬體與原有 CPU fallback |
| 唯讀 GEMM cache clean guard | 模型地址分析可省約 350 萬次 clean，完成 QEMU guard 測試 | 最終版本採用，已通過 75 MHz 板測 |
| FC 連續寫回、read-ahead、兩列權重 burst | RTL 固定延遲案例約少 5.45% FC command cycles | 此組 RTL 保留於實驗分支 |
| 擴大 FC／BMM 相同列搜尋、AW priming | 省下的命令或 cycles 有限 | 實驗紀錄與來源 commit 保留於整合分支 |

上述 host、QEMU、RTL 數字各自反映該測試環境。最終板測倍率由下一節的完整 Invoke 量測計算。[實驗分工與分支盤點](https://github.com/william6008/AAML_Final_Project/blob/3102f8a/reports/remote_branches_2026-12-13.md)

## 6. 全部優化後的總成效

### 累積版本比較

下表以五筆公開輸入為量測範圍。團隊歷史板測資料取自各階段報告，秒數以 cycles／時脈計算到毫秒或沿用 UART 顯示的整數毫秒。各階段的編譯、記憶體配置與執行順序可能不同。

| 累積版本 | 時脈 | 五筆 Invoke cycles | 五筆時間 |
| --- | ---: | ---: | ---: |
| 課程公布純軟體參考 | 65 MHz | 263,170,316,212 | 4,048.774 秒 |
| William 共用 GEMM NPU、圖剪枝與列重用，搭配 75 MHz CPU | 75 MHz | 16,219,660,863 | 216.262 秒 |
| 加入 SyncMeow O1 | 75 MHz | 9,181,657,168 | 122.422 秒 |
| 加入 SyncMeow O2-A | 75 MHz | 4,966,893,438 | 66.225 秒 |
| 加入 SyncMeow O2-B | 75 MHz | 3,553,764,650 | 47.383 秒 |
| 加入 ivanyuchen 算子硬體的原始板測 | 70 MHz | 1,013,403,756 | 14.477 秒 |
| 算子硬體恢復 75 MHz，加入 BMM 前 | 75 MHz | 1,028,690,560 | 13.715 秒 |
| BMM 整合，乾淨建置重測 | 75 MHz | 859,576,126 | 11.461 秒 |
| 加入唯讀 GEMM cache clean，三輪板測中位數 | 75 MHz | **828,455,379** | **11.046 秒** |

課程純軟體數字來自公開頁面，團隊歷史階段數字來自保存的板測紀錄。最終版本在本輪重新完成乾淨建置與板測。[課程參考輸出](https://nycu-caslab.github.io/AAML2026/project/final_project.html#golden-test)

| 比較基準 | 最終成效 |
| --- | --- |
| 課程公布純軟體參考，65 MHz | 基準 cycles 為最終的 **317.66 倍**，時間約加速 **366.54 倍**，耗時由約 67 分 29 秒降到 11.046 秒 |
| 團隊第一個完整 75 MHz GEMM／剪枝版 | 時間約加速 **19.58 倍**，cycles 減少約 **94.89%** |
| O2-B 的 75 MHz 歷史板測 | 時間約加速 **4.29 倍**，cycles 減少約 **76.69%** |
| 同一個最終 75 MHz 韌體的 b／t 模式 | b 為 45.009 秒，t 中位數為 11.046 秒，新增算子硬體帶來約 **4.07 倍**時間加速 |
| 75 MHz 算子硬體版加入 BMM dispatch 前後 | Cycles 減少約 **16.44%** |
| BMM 版再加入唯讀 GEMM cache clean | Cycles 減少約 **3.62%** |

65 MHz 純軟體與 75 MHz 最終版本的時間倍率同時包含演算法、軟體、硬體與時脈改動。相同時脈的團隊階段比較及同韌體 b／t 比較，提供另外兩個可核對的依據。所有倍率均由上述累積版本計算。

### 正確性、時序與硬體用量

| 項目 | 最終結果 |
| --- | --- |
| 公開測資 | **5 PASS、0 FAIL** |
| 輸出 | b／t 及前後 BMM 版本的 logits 逐 byte 相同 |
| Vector NPU errors | **0** |
| Host GEMM emulation | **1,545 個 node outputs、0 differences、0 logit differences** |
| BMM directed tests | **72 組通過**，含 ASan／UBSan |
| 完整 RTL 回歸 | **9/9 組通過，20/20 注入錯誤被偵測** |
| 新增算子測試 | 22 組 vector command、11,582 組 scalar command、8,192 組 Softmax reciprocal／requant 案例通過 |
| Setup WNS／Hold WHS | **+0.136 ns／+0.012 ns** |
| LUT／Registers | **35,425／33,826** |
| BRAM／DSP | **38 tiles／98** |

Host A/B 的兩邊共享既有 Prepare 剪枝。新增 BMM dispatch 的算術正確性另外由 directed tests 比對。以上資料涵蓋本輪可取得的公開測資與回歸測試。[完整驗證依據](final_submission_validation.md)

## 7. 最後的耗時分布

最終版本的 public sample 1 profile，FC 約占 **38.7%**，BMM **28.8%**，ADD **10.0%**，MUL **7.2%**，Softmax **3.2%**。BMM dispatch 已大幅降低 NPU 命令與矩陣讀取成本，FC 成為最大的單一算子成本。這些百分比包含 profile instrumentation，其完整明細位於最終驗證報告。

## 8. 重現方式與版本依據

在 WSL 使用課程 SiFive GCC 10.1 與 Vivado 2024.1，從 Platform 目錄單工執行原版 make prog，接著執行原版 make run，進入選單後按 t。選單 b 可量測同韌體的 GEMM／BMM block 搭配 CPU 算子版本，l 接 o 可列出單筆 profile。模型設定由追蹤的 project.mk 指定。

乾淨建置實際使用原專案 Platform/build 內的追蹤檔快照，起始 build 目錄為空。乾淨快照的 production revision 為 `36c0b5b`，最後的 cache clean 版 `70530a7` 沿用該 bitstream 重新編譯韌體並上板。時序報告、UART、bitstream 和韌體 SHA-256 收錄於 [最終驗證報告](final_submission_validation.md)。
