# B 的工作起點與 A 已完成的成果

目前已完成固定資料切分、兩種 Ridge 基準與食材辨識第 0 折。B 接下來擴展其餘四折，沿用相同日期群組與五折，不重新隨機切分，再接條件重量與營養加總。

## A 已完成

| 成果 | 內容 | 位置 |
|---|---|---|
| 固定資料名單 | 建模用 train 2,753、test 506；記錄缺圖、空盤與疑似異常樣本 | docs/provenance/week1/cohort.csv、exclusions.csv |
| 固定五折 | 79 個拍攝日期群組；每個日期只在一折，五折各 552、549、551、551、550 筆 | cohort.csv 的 group_id、validation_fold |
| 直接預測 | 固定 512 維影像特徵，StandardScaler 與 Ridge；預測四項整餐營養 | src/nutrition5k/a_validation.py |
| 整餐分解 | 預測整餐重量與每克營養，再相乘 | 同上 |
| 訓練折內選參 | 每個外層訓練集合內，用四折 GroupKFold 從八個 alpha 選擇 | 同上 |
| 折外預測 | 每筆 train 餐點被預測一次，官方 test 未參與 | result/direct、result/density_mass |
| 共用評分函式 | 依餐點編號計算四項營養的 MAE、RMSE 等 | src/nutrition5k/evaluation.py |

以目前已排除異常的 2,753 筆特徵重跑，熱量折外 MAE 為中位數參照 164.55 kcal、直接預測 96.19 kcal、整餐分解 110.75 kcal。MAE 與 RMSE 四捨五入至小數點後兩位與 PR 的兩份結果一致。這些是訓練集的分組交叉驗證結果，尚非官方 test 績效。

日期是餐盤群組的代理，並非官方提供的餐盤系列 ID；論文需保留此限制。

## 本次修正

特徵讀取接受已排除異常的 2,753 筆快照，也接受僅多出 dish_1560974769 的舊版 2,754 筆快照。其他多出的編號、缺失編號或重複編號仍會拒絕。

共用評分現在要求預測表與真值表都包含 validation_fold，逐餐點對照。缺失、非整數、負數或與固定名單不符的 fold 都會拒絕。真值表的 fold 必須取自固定 cohort，不能由待評分的預測表自行填入。

目前全套測試為 37 項通過。重現指令：

~~~powershell
uv run --extra features --extra analysis pytest
uv run --extra features --extra analysis python -X utf8 scripts/run_a_validation.py
~~~

第二行會重新產生正式位置的基準預測與評估輸出。本次驗證在 .local 中的獨立產出目錄完成。

## B 的第 0 折成果與下一步

### 第一個可驗收目標已完成

已完成第 0 折食材辨識：以其餘 2,201 筆訓練，對第 0 折的 552 筆預測食材存在機率。輸入是 512 維特徵，標註是 supervision.npz 的 ingredient_presence；食材欄位依 ingredient_ids 對應。保留完整字典，預測形狀為 552×555，每個值介於 0 與 1。

入口為 scripts/run_ingredient_presence.py --fold 0。固定 C=1，192 種食材使用 Logistic，363 種訓練無正例而輸出 0；固定 0.5 門檻 micro-F1 為 0.4014。機率檔位於 data/features/ingredient_presence/fold_0.npz，模型位於 .local/models/ingredient_presence/fold_0.joblib。設定、指標與來源雜湊見 result/ingredient_presence/fold_0/summary.json。這是單折食材辨識，尚未產生鏈模型的營養預測。

ResNet-18 已在 src/nutrition5k/features.py 建立並凍結，移除原分類頭後輸出 512 維；權重位於 .local/torch/hub/checkpoints/resnet18-f37072fd.pth。本次沿用既有特徵，只訓練其後的 Logistic。

| 工作 | 完成條件 |
|---|---|
| 對齊資料（完成） | 特徵、食材標註與 cohort 皆以 dish_id 對應 |
| 建立 Logistic 模型（完成） | 標準化只用當折訓練集合擬合；單一類別食材採明確的常數回退 |
| 產生第 0 折機率（完成） | 保留 dish_id、ingredient_ids、validation_fold 與機率陣列 |
| 推廣到五折 | 每筆訓練餐點恰有一筆折外機率，日期群組不跨折 |

固定公式與折次後，再接續重量模型與營養加總。罕見食材處理及門檻選擇只能使用訓練資料。

### 接重量模型時的折外機率

在每個外層折內，先用該折的訓練資料再做內層分組交叉預測，產生重量模型訓練用的食材機率；重量模型接收「影像特徵＋這些內層折外機率」。對外層驗證資料，則使用僅在外層訓練資料擬合的分類器產生機率，再預測重量並查表加總。

整份資料的五折食材機率可作食材辨識評估，但不能直接拿來當另一個外層折內所有重量訓練列的輸入，因為那些分類器可能曾使用該外層驗證集合的標註。

### 最後交接格式

完整食材鏈輸出 validation_predictions.csv，包含 dish_id、validation_fold、model，以及 pred_calories、pred_fat_g、pred_carb_g、pred_protein_g。以相同 cohort 與共用評分函式比較；獨立的 CSV 評估命令列入口尚待補齊，共用 Python 函式已可使用。

Overleaf 資料章已更新為「官方訓練集內依拍攝日期分組五折，日期為餐盤群組代理」；食材鏈結果完成前，保留方法描述與實際結果的區分。
