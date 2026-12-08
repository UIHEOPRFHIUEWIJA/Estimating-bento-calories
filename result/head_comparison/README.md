# 共同 ResNet-18 特徵下：Ridge 與 NN 的比較

本次主比較已完成。四組使用相同 2,753 筆餐點、固定 512 維 ResNet-18 特徵，以及相同日期代理群組五折。所有選參在外層訓練集合的內層四折進行，官方 test 的 506 筆未參與模型訓練、選參或評分。本次只保留本機，未 commit 或 push。

## 結果：NN 小幅改善，直接預測的熱量誤差最低

下表為完整五折折外預測的 MAE，數值越低越好。NN 使用事前固定的主種子方案（base seed=42），沒有依結果挑選最好的初始化。

| 方法 | 熱量 kcal | 蛋白質 g | 脂肪 g | 碳水化合物 g |
|---|---:|---:|---:|---:|
| Ridge：直接整餐營養 | 96.19 | 9.27 | 6.75 | 8.61 |
| NN：直接整餐營養 | 93.29 | 9.00 | 6.57 | 8.22 |
| Ridge：每克營養 × 預測總重 | 110.75 | 9.70 | 7.96 | 9.36 |
| NN：每克營養 × 預測總重 | 102.59 | 8.89 | 7.34 | 8.90 |

![四組模型的熱量誤差與訓練成本](preview.png)

- 直接預測時，NN 比 Ridge 的熱量 MAE 少 2.90 kcal，約改善 3.0%；五個外層折的熱量 MAE 都較低。這是目前資料與設定下的觀察，未做統計顯著性宣稱。
- 密度與重量分解時，NN 比 Ridge 的熱量 MAE 少 8.16 kcal，約改善 7.4%；五折中四折較低。
- 本次四組中，直接預測 NN 的熱量 MAE 最低；蛋白質 MAE 則由分解 NN 最低，不能說任何方法在所有目標全面最好。
- 後端訓練成本較低的 Ridge 仍有接近的直接營養預測表現，可作為本專案「模型複雜度與準確度取捨」的主要結果。

### RMSE 補充

| 方法 | 熱量 kcal | 蛋白質 g | 脂肪 g | 碳水化合物 g |
|---|---:|---:|---:|---:|
| Ridge：直接整餐營養 | 134.17 | 13.95 | 9.85 | 11.50 |
| NN：直接整餐營養 | 132.79 | 13.91 | 9.65 | 11.25 |
| Ridge：每克營養 × 預測總重 | 151.17 | 14.72 | 11.13 | 12.39 |
| NN：每克營養 × 預測總重 | 146.60 | 14.05 | 10.86 | 12.31 |

## 全連接預測頭做什麼

ResNet 原分類頭已移除，現在只輸出 512 維特徵。全連接層對特徵作可訓練的線性組合；加入 ReLU 非線性後，形成小型多層感知器（MLP）。它不一定是壓縮，本次為節省參數才選 64／128 個隱藏節點。

~~~mermaid
flowchart LR
    A["相同餐點圖片"] --> B["固定 ResNet-18"]
    B --> C["共同 512 維特徵"]
    C --> D["StandardScaler＋Ridge"]
    C --> E["訓練折標準化<br/>Linear 512→64或128<br/>ReLU<br/>Linear → 輸出"]
    D --> F["直接四項營養<br/>或 總重＋每克營養再相乘"]
    E --> F
~~~

直接預測輸出順序為熱量、脂肪、碳水、蛋白質。分解版輸出順序為整餐重量、每克熱量、每克脂肪、每克碳水、每克蛋白質；先將負輸出截為 0，再以預測重量乘四項預測密度。

## 比較與選參規格

| 項目 | Ridge | NN |
|---|---|---|
| 輸入 | 同一份固定特徵，訓練折內 StandardScaler | 相同特徵，訓練折內 StandardScaler |
| 預測目標 | 直接四項，或總重與四項密度 | 完全相同 |
| 模型 | 多輸出 Ridge | 一層隱藏層 MLP，ReLU，線性輸出 |
| 候選參數 | alpha：0.01、0.1、1、10、100、1000、10000、100000 | hidden：64／128；L2 weight decay：0.001／0.01，共四組 |
| 訓練 | 平方誤差＋L2 懲罰 | 訓練折標準化目標的 MSE，Adam＋L2 weight decay |
| 其他 NN 固定設定 | — | learning rate=0.001、batch size=256、最多 200 epochs、patience=20 |
| 內層選參準則 | 四項營養 MAE 除以內層訓練營養標準差，跨目標及四折平均 | 同一準則，先還原營養單位與密度乘積後評分 |

NN 的目標 StandardScaler 只擬合當次訓練列，預測時逆轉回原單位。目標標準化是為了平衡共享神經網路中的不同單位，並非使用驗證資料調整尺度。

### NN 如何決定訓練多久

每個內層折用自己的驗證日期群組監測「最終四項營養的標準化 MAE」，保留分數最好的 epoch。外層訓練選出平均表現最好的參數組後，取該組四個最佳 epoch 的中位數、四捨五入，再由頭訓練整份外層訓練資料。外層驗證列不參與 early stopping。

本次外層 refit 使用由內層選定的 8–15 個 epoch，實際每組以 selection_and_timing.csv 為準；不因外層成績修改輪數。模型、輸入與目標尺度均按折保存。

## 初始化穩定性

另用 base seeds=43、44 重訓兩種 NN；沿用主實驗選好的參數與 epoch，沒有再選參，也沒有以外層成績挑種子。下表是三個獨立初始化的「整體 OOF 熱量 MAE」平均與樣本標準差，並非信賴區間，也不是五折標準差。

| 方法 | 三次熱量 MAE（kcal） | 平均 ± 標準差（kcal） |
|---|---|---|
| NN：直接整餐營養 | 93.29、92.14、92.83 | 92.75 ± 0.58 |
| NN：密度 × 重量 | 102.59、103.16、104.57 | 103.44 ± 1.02 |

主實驗的外層訓練種子為 base seed＋100×外層折次＋50；內層為 base seed＋100×外層折次＋內層折次。每次初始化的預測皆個別保存，主表使用 base seed=42。

## 訓練時間

CPU、兩個計算執行緒，對五個外層折加總。計時另在未同時執行測試的情況下重跑，全部 OOF 預測雜湊與第一次完全一致。以下是本次執行的後端時間：不含讀圖、ResNet 特徵擷取、框架暖機、模型存檔及額外兩次初始化重訓。NN 有四組候選，Ridge 有八組，故時間包含本次具體搜尋範圍，不代表所有設定下的固定速度比。

| 方法 | 內層選參＋外層 refit（秒） | 僅外層 refit（秒） |
|---|---:|---:|
| Ridge：直接整餐營養 | 3.70 | 0.12 |
| NN：直接整餐營養 | 17.81 | 0.39 |
| Ridge：密度 × 重量 | 3.53 | 0.12 |
| NN：密度 × 重量 | 19.11 | 0.47 |

小型 NN 的絕對時間仍很短，不能將這些後端時間當作整個影像系統的端到端延遲。兩種模型的預測時間與完整選參紀錄見 timing_summary.csv、selection_and_timing.csv。

## 與原論文的關係

參考 Nutrition5k 的「直接預測」與「每克營養 × 份量」思路。原論文是 InceptionV2／JFT-300M、多層全連接預測頭與 MAE 損失；完整份量分解版本加入深度估體積的重量模型。此處為便於與統計方法比較，使用固定 ImageNet ResNet-18、俯視 RGB、較小 NN 與標準化 MSE，屬改寫版，不是原論文完整重現。[原論文 §4.2–4.4](https://arxiv.org/html/2103.03375#S4.SS2)

本次差異包含非線性共享隱藏層、正則化與訓練方式，不能把所有差距完全歸因於單一設計。日期群組仍是餐盤系列的代理，並非官方系列 ID。由於已有多次訓練集 OOF 探索，最終研究結論應在方法固定後再用保留 test 評估。

## 檢查與重現

69 項測試通過，另核對所有 20 個外層主模型與 20 個重複初始化模型的儲存結果、訓練尺度、ID、折次與營養乘積。由儲存 CSV 重算 MAE／RMSE 一致。Ridge 重跑與既有成果到小數點後兩位一致；既有資料、特徵、原基準與食材鏈實驗皆保留原雜湊。詳見 artifact_checks.json。

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_head_comparison.py
uv run --extra features --extra analysis pytest
~~~

| 檔案 | 內容 |
|---|---|
| src/nutrition5k/head_comparison.py | 訓練、內層選參、early stopping、外層 refit 與評估 |
| result/head_comparison/{ridge_direct,nn_direct,ridge_density_mass,nn_density_mass}/validation_predictions.csv | 四組主要方法各 2,753 筆預測 |
| result/head_comparison/nn_*_seed_*/validation_predictions.csv | 其餘初始化的預測 |
| result/head_comparison/validation_metrics.csv、fold_metrics.csv | 整體與各折 MAE／RMSE 等 |
| result/head_comparison/nn_inner_search.csv | 160 次 NN 內層訓練的設定、最佳 epoch 與分數 |
| result/head_comparison/selection_and_timing.csv、timing_summary.csv | 20 個主模型的選參與時間 |
| result/head_comparison/seed_stability.csv | 三個初始化的 MAE 平均與標準差 |
| data/features/head_comparison/oof.npz | 原始預測輸出、最終營養、ID、固定折次；僅本機 |
| .local/models/head_comparison/ | 每折模型、標準化器、設定與訓練 ID；僅本機 |
| result/head_comparison/summary.json、artifact_checks.json | 環境、雜湊、設定與檢查紀錄 |
