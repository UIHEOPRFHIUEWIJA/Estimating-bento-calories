# 食材辨識：五折結果與第 0 折說明

目前已完成五折，2753×555 折外機率位於 data/features/ingredient_presence/oof.npz；整體 micro-F1=0.3752、micro-AP=0.3356，摘要與分折指標見同目錄 summary.json、fold_metrics.csv。重量與營養初版見 [結果與診斷](../ingredient_mass/README.md)。以下保留第 0 折的設定與檔案解釋。

已用固定五折中的其餘 2,201 筆訓練，對第 0 折 552 筆產生食材存在機率。輸入為既有 ResNet-18 的 512 維特徵；保留官方 555 種食材欄位。這是食材鏈的第一步，尚未接重量與營養加總。

## 重現

在專案根目錄執行：

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_presence.py --fold 0
~~~

程式先依 dish_id 對齊 cohort、特徵與食材標註，再依固定 validation_fold 分出訓練與驗證。StandardScaler 僅在 2,201 筆訓練資料擬合；每種食材分別訓練 L2 Logistic（C=1、lbfgs、max_iter=2000）。本版採固定設定，未用第 0 折調參或選門檻。當訓練標註全為 0／1 時，分別固定輸出 0／1。保留罕見食材，沒有利用驗證標註篩選欄位。

本次訓練含 64 個日期群組、驗證含 15 個，群組交集為 0。192 種食材訓練 Logistic；363 種在當折訓練資料未出現，因此固定輸出 0。驗證資料有 138 種正例食材，其中 5 種未出現在訓練資料。日期是餐盤系列的代理，並非官方餐盤系列 ID。

## 檔案

| 位置 | 內容 |
|---|---|
| data/features/ingredient_presence/fold_0.npz | probabilities（552×555，float32）、dish_ids、ingredient_ids、validation_fold、fit_dish_ids；本機產生，不提交 Git |
| .local/models/ingredient_presence/fold_0.joblib | 當折分類器、標準化器與 ID；本機保留 |
| result/ingredient_presence/fold_0/summary.json | 設定、指標、資料與產出 SHA-256 |
| result/ingredient_presence/fold_0/ingredient_metrics.csv | 每種食材的訓練狀態、正例數、固定門檻的混淆計數與 AP |

讀取機率：

~~~python
import numpy as np

with np.load("data/features/ingredient_presence/fold_0.npz", allow_pickle=False) as data:
    probabilities = data["probabilities"]
    dish_ids = data["dish_ids"]
    ingredient_ids = data["ingredient_ids"]
    print(probabilities.shape)  # (552, 555)
~~~

一列對應一份餐點，一欄對應一種食材。值越大代表模型越傾向判定該食材存在；不同食材可同時存在，因此同一列機率不需要加總為 1。Logistic 輸出尚未另做機率校準。

## 初步結果與使用限制

固定 0.5 門檻：micro-precision 0.4330、micro-recall 0.3741、micro-F1 0.4014。micro-AP 為 0.3561；僅納入驗證有正例食材的 macro-AP 為 0.2666，無正例食材的 AP 留空。門檻指標僅作診斷，下階段預計使用連續機率。

上述為單一外層折的食材辨識結果，不是五折平均、官方 test 成績或熱量誤差；官方 test 的特徵未載入，test 列未參與擬合或評估。supervision.npz 本身含兩種 split，程式僅選取 cohort 中的 train 列使用。

其餘四折及重量階段已完成；重量模型使用每個外層訓練集合內的內層分組交叉預測，沒有直接把全資料五折食材機率拿來訓練所有外層重量模型。外層驗證標註持續隔離。
