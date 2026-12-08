# 餐點影像營養估計：遷移學習與推論鏈比較

GitHub 儲存庫：[Estimating-bento-calories](https://github.com/shu-ming0808/Estimating-bento-calories)。

[資料與前處理](docs/data_preprocessing.md) · [完整重現指令](process.md) · [兩人兩天分工](docs/planning/notion_two_day_plan.md) · [論文 LaTeX](docs/paper/main.tex) · [原規劃與流程圖](docs/archive/overleaf_proposal_20261206/README.txt)

## 研究問題與資料

本研究源於組員的健身經驗，希望從餐點照片估計熱量、蛋白質、脂肪與碳水化合物。比較直接迴歸、整餐營養密度與重量分解，以及「食材辨識 → 食材重量 → 營養加總」推論鏈。

使用 Nutrition5k 的俯視 RGB 影像與官方食材、重量、營養標註。目前選定 **3,260 張處理後圖片**，保留已有的 224×224 等比例縮放與補邊；資料和產出集中存放於本專案。

| 項目 | 本機資料版本 |
|---|---|
| 訓練／測試圖片 | 2,754／506 張；保留官方 RGB-D 切分中實際存在的 RGB 圖片 |
| 影像 | 三通道 RGB；目前不使用深度圖 |
| 主要預測目標 | 熱量 kcal；脂肪、碳水化合物、蛋白質 g |
| 輔助標註 | 整餐重量 g、各食材種類與重量 |
| 原論文差異 | 本研究使用俯視單圖、224×224、ImageNet ResNet-18；不是原論文 InceptionV2/JFT-300M 的嚴格重現 |

官方 RGB-D 清單原有 2,758／507 筆，本機少 4／1 張。完整缺少編號列在前處理摘要。官方切分名包含 depth，不代表本機包含深度圖。同一餐盤逐次加菜可產生不同 dish_id，因此不能把所有 dish_id 都解讀成完全獨立餐盤。

## 目前流程

~~~mermaid
flowchart LR
    A["已處理 RGB<br/>224×224"] --> B["轉成 float32 張量<br/>3×224×224"]
    B --> C["像素除以 255<br/>ImageNet 通道標準化"]
    C --> D["固定 ResNet-18<br/>移除分類頭、保留平均池化"]
    D --> E["共同影像特徵<br/>每張 512 維"]
    E --> F["直接預測／整餐分解／食材鏈<br/>後續實驗"]
~~~

影像轉換在 DataLoader 載入時執行，毋須將整份資料預先展開為大型像素張量。共用特徵存成 NPZ，包含 dish_id 與標註，便於核對順序。

| 階段 | 程式與輸出 |
|---|---|
| 資料集中與雜湊核對 | scripts/import_local_data.py；本機匯入紀錄位於 .local/import_manifest.json |
| 完整解碼與標註對應 | scripts/prepare_data.py；data/processed/manifest.csv、supervision.npz |
| RGB 張量與固定特徵 | scripts/extract_features.py；data/features/train_resnet18.npz、test_resnet18.npz |
| 營養模型比較 | 尚未訓練，後續在相同圖片與特徵上進行 |

實際執行狀態與形狀請見 [前處理摘要](result/preprocessing/summary.json) 和 [特徵摘要](result/features/summary.json)。特徵擷取不等於已驗證營養預測準確度。

本次已完整執行（2026-12-08）：3,260 張影像全部成功解碼並對應標註，跨集合相同 ID 與相同圖片均為 0；9 項自動檢查通過。

| 已產生的陣列 | 形狀與型別 |
|---|---|
| 單張標準化 RGB 張量 | 3×224×224，float32 |
| 訓練共用特徵 | 2,754×512，float32 |
| 測試共用特徵 | 506×512，float32 |
| 各食材重量／存在標註 | 3,260×555；字典尚未依頻率篩選 |

本次使用 Python 3.13.11、CPU PyTorch 2.9.1、Torchvision 0.24.1；完整版本與權重雜湊保存在特徵摘要。特徵值全部有限，列順序已與 manifest 核對。

## 預計比較方法

| 方法 | 路徑 | 狀態 |
|---|---|---|
| 直接預測 | 512 維特徵 → Ridge／隨機森林 → 整餐營養 | 待實作與評估 |
| 整餐分解 | 相同特徵 → 每克營養、整餐重量 → 相乘 | 待實作與評估 |
| 食材推論鏈 | 相同特徵 → 食材存在機率 → 結合特徵估各食材重量 → 查表加總 | 待實作與評估 |

三類方法使用相同最終目標，但中間標註的使用量不同，實驗時需明確報告。測試時的食材與重量必須由模型預測。食材與重量真值僅用於訓練或另列的診斷實驗。

## 快速重現

在專案根目錄執行：

~~~powershell
uv sync --extra features --extra analysis --group dev
uv run --extra features python -X utf8 scripts/prepare_data.py
uv run --extra features python -X utf8 scripts/extract_features.py
uv run --extra features pytest
~~~

首次執行需將合法取得的官方圖片與標註放入 data/raw；[匯入指令與格式](process.md) 有完整說明。模型權重會下載到本專案 .local/torch/hub，預設使用 CPU。資料、特徵、模型權重與本機字型已由 .gitignore 排除；公開儲存庫保留程式、設定、文件和摘要。

## 專案結構

~~~text
期末專案/
├── README.md、process.md      # 研究概覽與重現程序
├── pyproject.toml、uv.lock    # 環境與套件版本
├── configs/                  # 共同前處理與特徵設定
├── src/nutrition5k/           # CSV 解析、資料載入、影像張量、特徵擷取
├── scripts/                  # 匯入、前處理與特徵擷取入口
├── data/
│   ├── raw/                  # 本機圖片、官方標註與切分
│   ├── processed/            # 對照表與多階段監督標註
│   └── features/             # ResNet-18 共用特徵
├── result/                   # 可檢查的執行摘要
├── docs/
│   ├── paper/                # 最新論文框架與已撰寫的精簡緒論
│   ├── archive/              # 先前完整規劃 LaTeX 與 Mermaid
│   └── provenance/           # 過去資料檢查紀錄
├── notebooks/                # 互動分析入口預留目錄
├── tests/                    # 標註、對應與張量轉換檢查
├── .local/                   # 本機權重、匯入清單與診斷張量
├── 分析初稿.pdf              # 原有文件，保留原檔
└── 圖/                       # 原有圖片，保留原檔
~~~

## 資料與實驗界線

- 目前僅擷取固定 ImageNet 特徵，沒有用 Nutrition5k 訓練骨幹或任何營養預測器。
- 保留官方 train/test，目前未額外建立 validation。後續需處理逐次加菜的群組關係，再設計驗證切分；不得將 test 用於選模。
- 原始 CSV 無表頭，實際格式為 6 個固定欄位，加上每種食材 7 欄。解析程式依實際檔案撰寫。
- 現有影像全部對應 cafe1。cafe2 原檔保留，但其整餐營養零值問題使它不納入本版標註。
- 食材字典提供食材名稱及每克營養；目前沒有逐食材框選或分割標註。

## 參考資料

- [Nutrition5k 官方資料與下載](https://github.com/google-research-datasets/Nutrition5k)
- [Thames et al.（2021）：Nutrition5k](https://arxiv.org/abs/2103.03375)
- [Torchvision：ResNet-18 與 ImageNet 權重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [He et al.（2016）：Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
