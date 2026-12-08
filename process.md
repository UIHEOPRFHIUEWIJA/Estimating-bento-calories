# 重現流程與檔案定義

## 1. 環境

套件設定支援 Python 3.11–3.13；本次實際使用 Python 3.13.11，並由 .python-version 固定為此版本。專案提供 uv 的套件設定與鎖定檔。CPU 版本 PyTorch 可完成本階段工作。

~~~powershell
uv sync --extra features --extra analysis --group dev
~~~

如使用已具備相同套件的環境，亦可直接執行 python scripts/prepare_data.py 與 python scripts/extract_features.py。各入口會自行定位專案根目錄，不依賴 shell 的目前目錄。

## 2. 將已有資料集中到本專案

本次已從 D 槽匯入；來源保留。下列指令可以重跑：已存在且雜湊相同的檔案會略過，內容不同則停止，避免覆寫其他資料版本。

~~~powershell
uv run python -X utf8 scripts/import_local_data.py --images "D:\images" --metadata "D:\metadata" --splits "D:\dish_ids\splits"
~~~

目標位置：

~~~text
data/raw/
├── images/train/*.png
├── images/test/*.png
├── metadata/dish_metadata_cafe1.csv
├── metadata/dish_metadata_cafe2.csv
├── metadata/ingredients_metadata.csv
└── dish_ids/splits/{depth,rgb}_{train,test}_ids.txt
~~~

搬至其他電腦時，只需將相同資料放入這些相對路徑。匯入程式中的命令列來源路徑可自行更改，執行模型不需要再連回 D 槽。

## 3. 建立對照表與監督標註

~~~powershell
uv run python -X utf8 scripts/prepare_data.py
~~~

程式完整解碼每張圖片、核對尺寸、依 dish_id 對應 cafe1 標註，並檢查官方切分、跨集合 ID 及相同圖片雜湊。缺少標註、無法解碼或跨集合重複將停止執行。已知缺少的官方圖片會列入摘要，不會以其他圖片替補。設定檔 excluded_dishes 記錄建模前人工判定的訓練標註異常；原始影像保留，相關監督陣列與特徵必須一併重建。目前排除 dish_1560974769，建模使用 train 2,753／test 506 張。

| 檔案 | 用途 |
|---|---|
| data/processed/manifest.csv | 圖片相對路徑、split、dish_id、SHA-256、營養與重量標註 |
| data/processed/ingredients_long.csv | 一筆食材標註一列，供檢查或後續分析 |
| data/processed/ingredient_vocabulary.json | 固定官方食材字典、ID 索引及每克營養值 |
| data/processed/supervision.npz | 對齊的整餐標註、營養密度、食材存在與重量矩陣 |
| result/preprocessing/summary.json | 完整解碼、資料對應、數量、異常標記及來源雜湊 |

supervision.npz 以 dish_ids 和 splits 對齊所有陣列：

| 鍵 | 定義 |
|---|---|
| targets | 欄位順序為 calories、mass_g、fat_g、carb_g、protein_g |
| nutrition_per_g | calories/mass、fat/mass、carb/mass、protein/mass，皆為監督標註 |
| ingredient_mass_g | 每餐 × 官方食材字典的重量矩陣；相同食材重複出現時加總 |
| ingredient_presence | 對應重量大於 0 為 1，否則為 0 |
| ingredient_ids | 食材矩陣的欄位順序，對應固定官方字典 |

固定字典包含未出現或罕見食材，尚未依資料頻率篩選。後續任何資料驅動的食材選擇或標準化，均只能由訓練資料決定。

## 4. RGB 張量與 512 維特徵

~~~powershell
uv run --extra features python -X utf8 scripts/extract_features.py
~~~

1. 載入既有 224×224 圖片並轉為 RGB。
2. ToTensor 將 H×W×C 的 8-bit 像素轉為 C×H×W 的 float32，數值除以 255。
3. 依通道套用 mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225]。
4. 使用 ImageNet-1K V1 的 ResNet-18，固定參數、切換 eval，將 fc 換成 Identity，保留全域平均池化。
5. 每張圖輸出 512 維向量；不 shuffle、不丟棄最後不足一批的圖片。

本版沒有再次縮放、中心裁切或資料增強。這與權重預設的「縮放短邊到 256，再中心裁切 224」不同，目的是維持使用者已選定的完整補邊影像，該差異已記錄。

| 產出 | 內容 |
|---|---|
| data/features/train_resnet18.npz | 訓練特徵、dish_ids、targets、target_names、target_units |
| data/features/test_resnet18.npz | 測試集合的相同欄位 |
| result/features/summary.json | 形狀、順序檢查、環境版本、設定、權重與產出 SHA-256 |
| .local/diagnostics/normalized_rgb_sample.npy | 第一張訓練圖的實際標準化張量，供本機檢查 |

讀取例子：

~~~python
import numpy as np

train = np.load("data/features/train_resnet18.npz", allow_pickle=False)
X = train["features"]
y = train["targets"]
print(X.shape, y.shape, train["target_names"])
~~~

特徵和標註應以 dish_id 對應；不可假設未經核對的其他 CSV 有相同列順序。標準化像素可以小於 0 或大於 1；0–1 是套用通道標準化之前的數值範圍。

## 5. 檢查與後續工作

~~~powershell
uv run --extra features --extra analysis pytest
~~~

檢查實際 6+7K 欄位格式、引號食材名稱、ID 補零、多階段標註對齊、跨集合相同圖片、缺失標註，以及 RGB 通道順序和數值標準化。

目前已完成資料、固定特徵、固定日期群組五折，以及直接 Ridge 與整餐分解的折外驗證。食材辨識已完成第 0 折，完整推論鏈待接續。標準化與選參在當次訓練折內完成，官方 test 不參與本次驗證。

## 6. 固定五折基準與 B 的工作交接

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_a_validation.py
~~~

此指令使用 docs/provenance/week1/cohort.csv，接受已排除異常的 2,753 筆特徵，也接受僅多出該異常樣本的舊版特徵。它重新產生 median、direct、density_mass 的折外預測，以及 result/evaluation 下的指標、選參紀錄與摘要。

共用評分函式要求預測表和可信真值表都包含 validation_fold，依 dish_id 對齊後逐筆比對；可信 fold 應取自固定 cohort，不能抄自待評分的預測檔。日期僅為餐盤群組的代理。

B 接續食材機率、條件重量與營養加總，詳細步驟見 docs/b_handoff.md。獨立讀取任意預測 CSV 的命令列入口仍待補齊。

## 7. 食材存在機率：先執行第 0 折

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_presence.py --fold 0
~~~

入口為 scripts/run_ingredient_presence.py，主要實作在 src/nutrition5k/ingredient_presence.py。讀取既有 train_resnet18.npz，依 dish_id 對齊 supervision.npz 與固定 cohort。以非第 0 折的 2,201 筆擬合 StandardScaler 與各食材 Logistic，再預測第 0 折 552 筆。C=1 固定，未以驗證集調參；訓練全無／全有的食材分別輸出 0／1。

機率存於 data/features/ingredient_presence/fold_0.npz，包含 552×555 的 probabilities、dish_ids、ingredient_ids、validation_fold 與 fit_dish_ids；模型保存在 .local/models/ingredient_presence/fold_0.joblib。兩者皆為本機檔。公開摘要與逐食材指標位於 result/ingredient_presence/fold_0；詳細解讀見 result/ingredient_presence/README.md。

ResNet-18 是前段特徵擷取器，建立、移除分類頭與凍結參數在 src/nutrition5k/features.py；權重在 .local/torch/hub/checkpoints/resnet18-f37072fd.pth。此步只訓練特徵後方的 Logistic，毋須重新擷取影像特徵。

接續其餘折可使用 --fold 1 至 --fold 4。接重量階段前，仍須在每個外層訓練集合內建立內層折外食材機率，不能直接以全資料五折機率訓練各外層重量模型。
