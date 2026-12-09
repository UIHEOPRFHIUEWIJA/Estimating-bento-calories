# 餐點影像營養估計：共同特徵下 Ridge 與神經網路比較

GitHub 儲存庫：[Estimating-bento-calories](https://github.com/shu-ming0808/Estimating-bento-calories)。

**最新：直接與分解NN的公平損失對照完成。**直接方法補足相同λ候選、25個外層折、三種子及400次內層擬合／180次重訓；分解方法重用已核對的同預算結果。兩者新增整餐MAE後，25折等權平均的整體分數為直接0.4655、分解0.4662；分解減直接差約+0.0007、近似95%CI=[−0.0068,+0.0083]，沒有足夠證據支持分解較好，亦未證明等效。142項測試通過；[完整比較](result/architecture_comparison/README.md)與[Overleaf小節](docs/paper/sections/architecture_comparison.tex)已備妥，未重評test。

**先前：新增整餐營養損失及探索性統計分析完成。**固定原分解NN，內層比較λ=0／0.1／0.3／1，完成400次內層擬合、180次三種子重訓與五次五折驗證。25折等權平均的四項營養標準化MAE由0.4869降至0.4662；近似修正差值95%CI為[−0.0316, −0.0097]。未重評test，不宣稱獨立確認；該輪133項測試通過。見 [完整結果、統計假設與圖](result/loss_alignment/README.md) 及 [調參紀錄](docs/tuning_journal.md)。

**先前：五組 Dropout／L2 局部調參完成。**固定 256→64、learning rate=0.001，比較五組正則化，共 200 次內層擬合及 150 次三種子重訓。固定設定有小幅改善，但內層選參程序的平均熱量 OOF MAE 為直接 92.63、分解 97.57 kcal，未穩定優於該輪固定基準 92.38／97.08。該輪未載入或重評 test，122 項測試通過。見 [結果與圖](result/regularization_tuning/README.md) 及 [期末報告調參紀錄](docs/tuning_journal.md)。

**先前：已完成 506 筆留出測試評估。**四個模型先在訓練資料選參、重訓並凍結後才讀取測試集。熱量 MAE：直接 Ridge 84.94、直接 NN 84.13、分解 Ridge 94.30、分解 NN 81.18 kcal；當輪未依測試結果調參。低熱量餐偏高估、高熱量餐偏低估，重量與密度兩部分都有誤差。見 [測試泛化、殘差圖與失敗案例](result/final_test/README.md)。該輪全套 113 項測試通過；以下舊實驗的「test 未用」指各該輪當時的狀態。後續探索不能當成新的獨立測試確認。

[資料與前處理](docs/data_preprocessing.md) · [完整重現指令](process.md) · [B 的下一步與 A 已完成成果](docs/b_handoff.md) · [兩人兩天分工](docs/planning/notion_two_day_plan.md) · [論文 LaTeX](docs/paper/main.tex) · [原規劃與流程圖](docs/archive/overleaf_proposal_20261206/README.txt)

[ResNet-18 與三條路徑的 TikZ 原始圖](docs/paper/figures/resnet18_three_paths.tikz) · [架構圖與公平比較的四頁預覽](output/pdf/model_architecture_and_comparison_preview.pdf)。主檔已載入圖與比較小節；圖中食材鏈為 Logistic／Ridge 延伸方法，公平 NN 比較使用前兩條路徑。

架構圖已依參考圖重畫為特徵圖堆疊、殘差捷徑與密集神經元連線；[Overleaf 圖檔包](output/overleaf/resnet18_tensor_diagram.zip)包含可獨立編譯的 TikZ、餐點與真實啟動值圖片，[向量圖](output/pdf/resnet18_tensor_architecture.pdf)可直接插入論文。補上本機 kaiu.ttf 並以 XeLaTeX 編譯；圖中通道深度與神經元數為示意。

程式、比較表與圖檔依本次授權納入GitHub；資料、特徵與權重留本機。實驗文件保留當時先留本機的紀錄，詳見 [發布範圍與歷史說明](docs/publication.md)。

## 研究問題與資料

本研究源於組員的健身經驗，希望從餐點照片估計熱量、蛋白質、脂肪與碳水化合物。主比較在相同固定 ResNet-18 特徵下，檢視 Ridge 與小型神經網路（NN）在「直接整餐營養」及「每克營養 × 預測總重」兩種設定的準確度與訓練成本。食材重量及比例推論鏈保留為延伸實驗。

使用 Nutrition5k 的俯視 RGB 影像與官方食材、重量、營養標註。原始快照包含 **3,260 張處理後圖片**，於建模前排除一筆疑似標籤異常後使用 **3,259 張**，保留已有的 224×224 等比例縮放與補邊；資料和產出集中存放於本專案。

| 項目 | 本機資料版本 |
|---|---|
| 建模用訓練／測試圖片 | 2,753／506 張；保留原歸屬並排除一筆訓練標註異常 |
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
    E --> F["Ridge 與 NN<br/>直接營養／密度×預測重量<br/>四組主比較已完成五折"]
    E --> G["Logistic 食材存在機率<br/>已完成五折"]
    G --> H["條件食材重量 → 營養加總<br/>初版完成、待調整"]
~~~

影像轉換在 DataLoader 載入時執行，毋須將整份資料預先展開為大型像素張量。共用特徵存成 NPZ，包含 dish_id 與標註，便於核對順序。

| 階段 | 程式與輸出 |
|---|---|
| 資料集中與雜湊核對 | scripts/import_local_data.py；本機匯入紀錄位於 .local/import_manifest.json |
| 完整解碼與標註對應 | scripts/prepare_data.py；data/processed/manifest.csv、supervision.npz |
| RGB 張量與固定特徵 | scripts/extract_features.py；data/features/train_resnet18.npz、test_resnet18.npz |
| 營養模型主比較 | scripts/run_head_comparison.py；Ridge／NN × 直接／分解四組，完成巢狀五折 |
| 食材鏈延伸 | 食材重量與比例版本完成固定五折，保留原結果 |
| 食材辨識 | scripts/run_ingredient_presence.py、run_ingredient_chain.py；已完成 2753×555 折外食材機率 |

實際執行狀態與形狀請見 [前處理摘要](result/preprocessing/summary.json) 和 [特徵摘要](result/features/summary.json)。特徵擷取不等於已驗證營養預測準確度。

已完整執行：3,260 張影像全部成功解碼並對應標註，跨集合相同 ID 與相同圖片均為 0；截至 2026-12-09，142 項自動檢查通過。另依建模前的影像與標註檢查，排除 dish_1560974769：白飯標為 2,991 g、整餐 3,051 g、約 3,943 kcal，與影像份量不相稱。原始檔保留，排除名單記錄於 configs/preprocessing.json。

| 已產生的陣列 | 形狀與型別 |
|---|---|
| 單張標準化 RGB 張量 | 3×224×224，float32 |
| 訓練共用特徵 | 2,753×512，float32 |
| 測試共用特徵 | 506×512，float32 |
| 各食材重量／存在標註 | 3,259×555；字典尚未依頻率篩選 |

本次使用 Python 3.13.11、CPU PyTorch 2.9.1、Torchvision 0.24.1；完整版本與權重雜湊保存在特徵摘要。特徵值全部有限，列順序已與 manifest 核對。

## 已完成的食材鏈延伸方法

| 方法 | 路徑 | 狀態 |
|---|---|---|
| 直接預測 | 512 維特徵 → Ridge → 整餐營養 | 已完成訓練集五折驗證 |
| 整餐分解 | 相同特徵 → 每克營養、整餐重量 → 相乘 | 已完成訓練集五折驗證 |
| 食材推論鏈 | 相同特徵 → 食材存在機率 → 結合特徵估各食材重量 → 查表加總 | 初版已完成五折；重量與營養偏高，待調整 |

三類方法使用相同最終目標，但中間標註的使用量不同，實驗時需明確報告。測試時的食材與重量必須由模型預測。食材與重量真值僅用於訓練或另列的診斷實驗。

## 調參邏輯與泛化診斷

前輪是有方向的網格搜尋，並非已先完成 bias／variance 診斷。讀取既有模型補算訓練與 OOF 誤差後，直接 NN 第一輪為 60.70／93.29，第二輪為 40.70／92.74 kcal。容量增加主要改善訓練擬合，因而另做下列固定設定對照；原先事後診斷保留於 [調參邏輯與原始參考資料](result/generalization_diagnostics/README.md)。三種子的波動不等於統計 variance。

2026-12-09 完成 80 次擬合的逐 epoch 與資料量曲線，沿用原固定五折，依要求不分析日期因素。固定第 100 epoch 時，相同兩層直接 NN 加入 Dropout，驗證熱量 MAE 由 94.69 降至 90.98 kcal；再將 L2 提高至 0.1 反而為 92.78。訓練量由 25% 增至 100% 時，參照設定由 101.68 降至 90.98。分解模型延長訓練則可能變差。這些是探索性診斷，未從外層曲線挑選最終模型，官方 test 未用。詳見 [完整設計、圖表與限制](result/regularization_study/README.md)。

## 第二輪全連接架構與調參

已完成16組NN架構與15組Ridge alpha的巢狀五折搜尋。NN新增128→64、256→64兩層隱藏層與Dropout=0.2，並比較更強正則化與較小學習率；原候選全部保留。第二輪熱量MAE：直接Ridge96.19、直接NN92.74、分解Ridge109.54、分解NN97.70 kcal。

直接NN三次初始化平均92.62±0.73，較第一輪92.75±0.58差異很小；分解NN平均97.54±1.17，低於第一輪103.44±1.02。多數折選256→64＋Dropout，但這是改寫版的架構搜尋，不能稱為超越原論文。詳細結果與成本見 [第二輪報告](result/head_tuning/README.md)。82項測試通過，官方test未用；程式與輕量結果納入版本控制。

## 第一輪 Ridge 與 NN 主比較

使用共同特徵、外層日期分組五折及內層四折選參；NN 為 512→64或128→ReLU→4或5 輸出，ResNet 維持固定。下表為熱量折外 MAE，尚非官方 test 成績。

| 預測方式 | Ridge（kcal） | NN（kcal） |
|---|---:|---:|
| 直接整餐營養 | 96.19 | 93.29 |
| 每克營養 × 預測總重 | 110.75 | 102.59 |

直接預測 NN 改善約 3.0%；三次初始化的熱量 MAE 平均為 92.75±0.58 kcal。五折選參與 refit 的後端 CPU 時間，直接 Ridge 約 3.70 秒、直接 NN 約 17.81 秒；不含共同特徵擷取。這是參考 Nutrition5k 思路的改寫比較，不是完整重現原論文；食材鏈保留為延伸。程式與輕量結果納入版本控制；資料與權重留本機。完整四項營養、RMSE、種子與時間定義見 [主比較結果](result/head_comparison/README.md)。

## 已驗證的基準結果

使用同一份 2,753 筆 train、固定日期群組五折及折內選參，熱量折外 MAE 如下；這些不是官方 test 成績。

| 方法 | 熱量 MAE（kcal） |
|---|---:|
| 訓練折中位數參照 | 164.55 |
| Ridge 直接預測 | 96.19 |
| Ridge 整餐分解 | 110.75 |
| 僅影像估食材重量後加總（初版） | 171.10 |
| 加入食材機率估重量後加總（食材鏈初版） | 200.20 |

## 新版總重與食材比例實驗

已完成固定 alpha=1000 的五折比較：共用總重的直接營養密度為 113.46 kcal、僅影像估食材比例 106.04、加入食材機率估比例 105.64、再用機率加權比例 142.29。以上皆為熱量 MAE，原直接 Ridge 為 96.19。新版改善舊鏈 200.20 的誤差，但食材機率本身的額外改善很小。總重平均從舊鏈 360.44 g 降至新版 217.62 g，真實平均為 217.03 g；官方 test 未用。詳見 [完整結果、限制與圖](result/ingredient_proportion/README.md)。程式與輕量結果納入版本控制，原結果保留。

## 快速重現

食材辨識五折產生 2753×555 機率，固定 C=1，0.5 門檻的整體 micro-F1 為 0.3752。重量階段用每個外層訓練集合自己的內層折外機率，固定 Ridge alpha=1000；初版食材鏈的營養誤差較高，詳見 [本機結果與診斷](result/ingredient_mass/README.md)。程式與輕量結果納入版本控制，官方 test 未使用。[設定、檔案與限制](result/ingredient_presence/README.md)。ResNet-18 的建立與凍結程式在 [features.py](src/nutrition5k/features.py)，下載權重保存在本機 .local/torch/hub/checkpoints/resnet18-f37072fd.pth。

在專案根目錄執行：

~~~powershell
uv sync --extra features --extra analysis --group dev
uv run --extra features python -X utf8 scripts/prepare_data.py
uv run --extra features python -X utf8 scripts/extract_features.py
uv run --extra features --extra analysis python -X utf8 scripts/run_head_comparison.py
uv run --extra features --extra analysis python -X utf8 scripts/run_head_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/summarize_head_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/run_regularization_study.py
uv run --extra features --extra analysis pytest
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

- 影像骨幹維持固定，已完成 Ridge／NN 直接與分解四組的交叉驗證及 506 筆留出測試。測試未用於選參、early stopping 或重訓；食材鏈仍僅作訓練集驗證的延伸。
- 保留官方 train/test；train 已依 79 個洛杉磯拍攝日期代理群組固定五折，每組只在一折。日期並非官方餐盤系列 ID；test 不參與選模。
- 原始 CSV 無表頭，實際格式為 6 個固定欄位，加上每種食材 7 欄。解析程式依實際檔案撰寫。
- 現有影像全部對應 cafe1。cafe2 原檔保留，但其整餐營養零值問題使它不納入本版標註。
- 食材字典提供食材名稱及每克營養；目前沒有逐食材框選或分割標註。

## 參考資料

- [Nutrition5k 官方資料與下載](https://github.com/google-research-datasets/Nutrition5k)
- [Thames et al.（2021）：Nutrition5k](https://arxiv.org/abs/2103.03375)
- [Torchvision：ResNet-18 與 ImageNet 權重](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [He et al.（2016）：Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
