# BERT Reduce Compute

這份改動套用在 `x86_sw_reduce_compute/`。runner 從原本的 `models/bert_medium_int8.tflite` 讀模型，在建立 interpreter 前用記憶體裡的副本整理運算圖。輸出比對和 TSC 量測沿用原本的 runner，模型整理在 `Invoke()` 計時外。節點編號以下皆指原模型的 subgraph 0，重建後的索引會因刪除節點而改變。

| 修改位置 | 原本功能 | 改動與原因 |
|---|---|---|
| [custom/reduce_compute.cc](custom/reduce_compute.cc#L168) | 8 層各算完整 Q、K、`Q × Kᵀ`，再以 MUL 縮放 score，經兩次 ADD 加上 mask／常數後做 Softmax。 | 讀取模型量化參數，以同一套 TFLM 整數算式枚舉 256 個可能的 int8 score。若 MUL 輸出不唯一，再檢查所有 256 個量化 mask 值是否在兩次 ADD 後都消除 score 差異。只有證明 Softmax 輸入與 score 無關的層才折疊。這份模型可折疊 QK 節點 23、107、149、233、275、317 的 6 層，其失去使用者的 Q、K FC 與相關 reshape、transpose 一併移除。65、191 保留完整 score 路徑。 |
| [custom/reduce_compute.cc](custom/reduce_compute.cc#L168) | 每層各算 8 個 head、125 個 query 的 Softmax 與 `P × V`，再對 125 列做 O projection。 | 折疊的 6 層中，所有 head 和 query 的 Softmax 輸入相同。每層改成只算一列 Softmax，沿 head 維度 broadcast 給各 head 的 V。各 head 仍用自己的 V，但只需算一個 query。O projection 也只算一列，前 5 個折疊層的 residual ADD 再把這一列 broadcast 到各 token，各 token 原本的 residual 仍分開相加。 |
| [custom/reduce_compute.cc](custom/reduce_compute.cc#L289) | 最後一層 residual、LayerNorm、兩個 FFN FC 都照 125 列執行，353 才取第 0 列。 | 在 329 前先取 residual 的第 0 列，把 329–352 的 tensor shape 改成一列。LayerNorm 只沿特徵軸計算，各列獨立，因此 340、341 和兩段 LayerNorm 都只需算 `[CLS]`。圖中剩下的節點直接使用一列 shape，避免讀取未產生的其他列。 |
| [tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc](tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc) | 先前的實驗在 Eval 裡單獨縮 341 的區域 shape 並印資料。 | 移除個別節點的 shape 特判和 debug 列印。FC 照 graph 提供的實際 shape 執行，bias、乘加和 requant 沿用原本 kernel。 |
| [tflm_patches/tensorflow/lite/kernels/internal/reference/fully_connected.h](tflm_patches/tensorflow/lite/kernels/internal/reference/fully_connected.h) | 此路徑原本應提供浮點 FullyConnected，patch 裡放了與原版 int8 header 一模一樣的內容，正常建置時找不到浮點實作。 | 放回對應的原版 reference header，讓 float 和 int8 都可由各自的 header 編譯。 |
| [tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h](tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h#L230) | 每個輸出做完整 dot product，包括乘上量化零的項。 | 對最多 256 項的 int8 向量先找出 centered value 非零的索引。非零項不超過一半時才用索引迴圈。對 `P × V` 而言，`P[k] == zero_point(P)` 的項直接略過，其餘項照原次序累加。不假設 padding 是連續的，也不把接近零當成零。 |
| [tflm_patches/tensorflow/lite/kernels/internal/reference/softmax.h](tflm_patches/tensorflow/lite/kernels/internal/reference/softmax.h#L97) | 每列先用指數算總和，再對同一個差值重算一次指數來產生輸出。 | 依 int8 差值 `x − max` 快取原始定點指數，最多 256 個項目。總和、reciprocal、捨入和 clamp 仍用原本的算式。|
| [app/tflm_runner.cc](app/tflm_runner.cc#L62) | 建立 interpreter 後跑 5 筆 public golden test。 | 建立 interpreter 前套用 Reduce Compute。提供環境變數切回基準路徑和列印輸出位元組，方便用同一支程式比較。 |

## 驗證結果

同一支 x86 程式量測，各跑完整 5 筆。兩個模式都是 5 PASS、0 FAIL，而且兩個分類分數的 8 個原始輸出位元組在每筆都完全相同。

| 指標 | 基準 | Reduce Compute |
|---|---:|---:|
| Graph op 節點 | 358 | 311 |
| 5 筆 FC 呼叫數 | 250 | 190 |
| 5 筆 BatchMatMul 呼叫數 | 80 | 50 |
| 5 筆 Softmax TSC ticks | 414,227,324 | 11,755,556 |
| 5 筆總 TSC ticks | 14,374,977,503 | 9,681,943,760 |

本次 x86 量測少約 32.7% TSC ticks，約 1.49×。從 FC 和 BMM 的矩陣形狀估算，每筆約少 9.44 億次 MAC，尚未計入零權重的額外略過。

從 repo 根目錄執行：

```sh
make -C x86_sw_reduce_compute -j6
AAML_DISABLE_REDUCE_COMPUTE=1 AAML_DUMP_OUTPUT_BYTES=1 ./x86_sw_reduce_compute/build/main
AAML_DUMP_OUTPUT_BYTES=1 ./x86_sw_reduce_compute/build/main
```

每次進入選單按 `t`，比較兩次的 `Output bytes hex`。這次驗證的是 x86 推論。Arty A7 的延遲與 NPU 搬移量尚未量測，V 的投影與 transpose 仍處理完整 key 維度，略過零權重只發生在 BMM 的乘加。
