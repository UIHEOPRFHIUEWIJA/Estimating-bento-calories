# 食材推論鏈的熱量 RMSE 後續探索

本資料夾保存延續 GitHub 上既有食材鏈調參後，在本機完成的訓練集探索。目標是檢查以熱量 RMSE 選參、食材機率門控、每餐保留前 k 個食材，以及總重量／食材比例 Ridge 正則化的影響。每輪的參數分數、外層折選擇和折外預測均保留。

## 資料與評估界線

- 使用同一組 **2,753 筆訓練餐點**、既有 512 維 ResNet-18 特徵，以及五個外層分組折；每個外層訓練集合內使用四折分組交叉驗證選參。
- 食材分類機率只由當折模型預測；scaler 只在該次訓練列擬合。選參目標為內層熱量 RMSE，單位 kcal。
- 這些是反覆模型開發後的**探索性訓練集交叉驗證結果**。專案先前已查看官方 test；本輪沒有載入 test，也不能把這些數字當作新的獨立 test 成績。
- 參數細搜是逐輪進行，後一輪沿用前一輪選出的設定，不是同一個聯合搜尋。結果可能受多輪嘗試造成的選擇偏差影響；差距很小時不應宣稱穩定提升。
- `validation_predictions.csv` 與 `calibrated_validation_predictions.csv` 含每筆訓練樣本的折外預測，方便重算指標與後續誤差分析；官方 test 樣本不在其中。

## 實驗結果

以下熱量 RMSE 以五折合併的折外預測計算。校準只作用於熱量，使用外層訓練資料的內層折外預測擬合線性斜率與截距；未校準值仍一併報告。

| 實驗 | 未校準 RMSE (kcal) | 折內校準 RMSE (kcal) | 結果 |
|---|---:|---:|---|
| 食材鏈既有固定設定（GitHub 基準） | 141.93 | — | 原始比較基準 |
| 分類器 C／總重 α／比例 α，27 組以熱量 RMSE 選參 | 141.86 | 139.86 | 校準後略低於既有基準 |
| 機率門控 γ 搜尋 | 142.10 | 140.09 | 內層多選 γ=0，沒有支持機率門控 |
| 食材數量 top-k 搜尋 | 141.87 | 140.48 | 多數外層選 k=30；未帶來改善 |
| 總重量 Ridge α 細搜 | 141.74 | 139.94 | 未校準值略降，校準後沒有勝過前一輪 |
| 總重量與比例 Ridge α 逐輪細搜 | **141.00** | **139.13** | 本次探索中最低；相對既有基準校準後低約 2.80 kcal |

分享對照時可參考既有 OOF 熱量 RMSE：直接 NN 為 132.79 kcal，分解 NN 為 140.95 kcal（見 `result/verification/summary.json`）。本次食材鏈校準後低於分解 NN 約 1.82 kcal，但仍高於直接 NN 約 6.34 kcal。這是既有 OOF 結果與後續探索的描述性比較，不是同一輪預先指定的勝負檢定，也不是獨立測試。

最後一輪外層折所選參數：

| 外層折 | Logistic C | 總重 α | 食材比例 α |
|---:|---:|---:|---:|
| 0 | 0.1 | 3000 | 2000 |
| 1 | 0.1 | 1500 | 3000 |
| 2 | 0.1 | 2000 | 10000 |
| 3 | 0.1 | 3000 | 10000 |
| 4 | 1.0 | 2000 | 5000 |

比例 α 的選擇在折間不一致，表示單一固定 α 的優勢不明確。RMSE 降低應視為待進一步驗證的訊號，不據此宣稱食材鏈已穩定勝過其他模型。

## 各輪原始紀錄

| 子資料夾 | 內容 |
|---|---|
| `rmse_grid/` | 初始 27 組搜尋的完整內層分數、外層選擇、summary 與折外預測 |
| `calibration/` | 初始設定折內校準係數與校準前後預測 |
| `probability_gate/` | γ 搜尋分數、外層選擇、summary 與預測 |
| `topk/` | top-k 搜尋分數、外層選擇、summary 與預測 |
| `mass_alpha_refinement/` | 總重 α 細搜及其校準紀錄 |
| `share_alpha_refinement/` | 食材比例 α 細搜及其校準紀錄 |

## 重現

在專案根目錄執行。需要先依專案資料流程準備訓練特徵、監督標籤和 cohort；此處不包含原圖、衍生資料快取或官方 test 特徵。

```powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_rmse_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_calibration.py
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_gate_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_topk_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/run_mass_alpha_refinement.py
uv run --extra features --extra analysis python -X utf8 scripts/run_mass_alpha_calibration.py
uv run --extra features --extra analysis python -X utf8 scripts/run_share_alpha_refinement.py
uv run --extra features --extra analysis python -X utf8 scripts/run_share_alpha_calibration.py
```

重跑程式會寫到各自的 `result/ingredient_*` 目錄；這份報告的彙整副本保存在 `result/ingredient_chain_rmse_exploration/`。所有結果僅提交本 PR，不直接推送到 `main`。
