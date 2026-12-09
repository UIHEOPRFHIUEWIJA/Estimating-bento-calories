# B 的工作起點與 A 已完成的成果

T03 與 T08 已合併並同步本機。共用入口 scripts/evaluate_predictions.py 已用最新清理版 manifest 執行，2,753 筆與固定五折核對通過，T08 三路總表與輸出在 CSV 儲存精度下完全一致。整合結果見 [T08](../result/integration/README.md)，最新核對見 [current_review.json](../result/integration/current_review.json)。原始 artifact_checks.json 保留提交時的舊環境快照，現有 CLI 與 manifest 問題已排除。

目前已完成共同特徵、Ridge／NN 四組比較、架構調參與固定設定診斷，並已首次評估 506 筆官方 test。四個預先指定模型均只在 train 選參與重擬合後才載入 test；結果待 B 複核、A 協助圖表整合。資料與權重留本機，食材鏈保留為延伸實驗。

## 最新：公平架構比較與Overleaf小節（T24）

直接方法已補足與分解方法相同的λ候選、25折與三種子預算，400次內層擬合、180次重訓；分解來源重用且雜湊核對。兩者新增整餐MAE後，25折整體分數為直接0.4655、分解0.4662，差約+0.0007、近似95%CI=[−0.0068,+0.0083]、四對照Holm p=0.8406。目前沒有足夠證據支持分解勝過直接，亦未證明等效。

142項測試通過，154份先前資料與結果不變，未重評test。B複核[方法比較及統計限制](../result/architecture_comparison/README.md)，A可整合[Overleaf小節](paper/sections/architecture_comparison.tex)及兩張圖；小節已由main.tex引用。主軸仍是有根據的調參，架構優劣按證據呈現，模型開發到此收斂，其餘論文章節待後續指示。

另已加入[ResNet-18與三條路徑的TikZ原始圖](paper/figures/resnet18_three_paths.tikz)，由共同影像特徵小節引入；主檔沿用標楷體與XeLaTeX，三條路徑為直接NN、重量×密度NN、Logistic／Ridge食材鏈。前兩條才是本輪公平NN比較。A可先看[四頁架構與比較預覽](../output/pdf/model_architecture_and_comparison_preview.pdf)，再依paper/README.md保留目錄結構上傳Overleaf。

## 先前：整餐營養損失與統計檢查完成（T23）

依訪談決策固定256→64、Dropout=0.2及L2=0.01，僅在原重量／密度MSE外增加相乘後營養MAE，內層比較λ=0／0.1／0.3／1。完成400次內層擬合、180次重訓、五次五折及三種子，133項測試通過。25折均由內層選到λ=1，但它是候選邊界，未宣稱全域最佳。

25折等權平均的主要標準化MAE為0.4869→0.4662，24/25折改善；新減原的近似修正95%CI為[−0.0316,−0.0097]，p=0.000684。熱量等權平均96.32→91.82 kcal。原固定五折按影像數加權的熱量則是97.08→91.94，兩種彙整不可混用。

B複核主要／次要指標與近似推論假設；A可整理三張圖及表格到Overleaf。熱量與脂肪通過次要Holm門檻，其餘未通過，不能寫成所有項目顯著改善。本輪未讀test，先前139份資料、結果及首次test權重未變；原test已看過，後續結果屬探索證據。見[完整報告](../result/loss_alignment/README.md)與[調參紀錄](tuning_journal.md)。

## 先前：五組正則化調參完成（T22）

固定256→64、learning rate=0.001，只調Dropout=0.1／0.2／0.3與L2=0.003／0.01／0.03，共用基準。已完成200次內層擬合及150次三種子重訓，122項測試通過。本輪只用train，不再載入test或更新首次test成績，也不分析日期效應。

三種子平均的固定基準→內層選參程序熱量OOF MAE：直接92.38→92.63、分解97.08→97.57 kcal，未穩定優於基準。固定L2=0.003平均為91.54／96.63，但不能依外層最低值事後挑選並宣稱無偏收益。每折選擇與訓練輪數均由內層決定，各候選結果全部保留。

B 複核調參邏輯、結果與限制，A 可協助整理兩張圖及比較表。期末報告將著重調參，已建立 [完整調參紀錄](tuning_journal.md)，包含每輪問題、候選理由、固定條件、選參／停止規則、種子與結果解讀；[本輪報告](../result/regularization_tuning/README.md)另有可用於報告的精簡說明。後續實驗是在首次test已查看後的探索，不是新的獨立test確認。

## 先前：官方 test 首次評估完成（T21）

已完成四個預先指定模型的首次官方 test 評估。先只用 2,753 筆 train、沿用固定 fold 0–4 選參與決定 NN 輪數，再以全部 train 重擬合；四個模型與 frozen choices 存檔後，才載入 506 筆官方 test。test 沒有參與訓練、選參、選輪數或後續調整；沒有分析日期效應。最新全套為 113 項測試通過，完整結果見 [官方 test 報告](../result/final_test/README.md)。

| 預先指定模型 | test 熱量 MAE（kcal） |
|---|---:|
| Ridge：直接預測 | 84.94 |
| NN：直接預測 | 84.13 |
| Ridge：密度 × 重量 | 94.30 |
| NN：密度 × 重量 | 81.18 |

先前 OOF 模型每折只用部分 train 擬合；本次是 train-only 交叉驗證選參後的全 train 模型，擬合樣本數與模型不同。此次 test 的最低熱量 MAE 是分解 NN，但與先前 OOF 排序不同，不能宣稱分解方法普遍較佳，也不能混用 train、OOF、test 數字。主要誤差型態是低熱量餐點高估、高熱量餐點低估；群組界線事先由 train 決定，test 誤差分析未拿來調參。

B 接續複核評估流程、結果與誤差解讀，A 整理 test 表格及圖檔供 Overleaf 使用；不根據這次 test 再挑模型或調參。以下保留歷史實驗紀錄，其中「尚未使用 test」指各階段當時的狀態，目前已完成官方 test 評估。

## 先前：固定設定學習曲線與正則化診斷（T20）

已完成 80 次固定設定訓練，每次固定 100 epochs，記錄 epoch 0–100 的 train／validation 曲線，並保留事前指定的第 20／100 epoch checkpoint。另以 25%、50%、75%、100% 巢狀訓練子集建立資料量學習曲線，並固定其他條件比較層數、Dropout 與 L2 強度。該輪全套為 97 項測試通過，詳細設定與圖見 [固定設定診斷報告](../result/regularization_study/README.md)。

在直接預測的相同兩層架構下，第 100 epoch 加入 Dropout 的熱量驗證 MAE 由 94.69 降至 90.98 kcal；L2 增強至 0.1 反而為 92.78 kcal。訓練資料由 25% 增至 100% 時，同一參考模型的誤差由 101.68 降至 90.98 kcal。分解參考模型從第 20 練至第 100 epoch，驗證誤差由 95.15 增至 98.14 kcal，表示延長訓練不一定改善泛化。

本輪是探索性診斷，沒有依外層曲線選最佳 epoch、參數或最終模型；以上數字不取代主比較的最終成績。沿用原固定 fold 以便比較，但不做日期效應分析（date_effects_analyzed=false），該輪尚未使用官方 test。程式與輕量結果供 B 複核；資料陣列與模型留本機。B 下一步核對曲線與單因素比較後再決定最終方法，A 可協助整理圖表與 Overleaf 排版。

## 先前：訓練與驗證落差診斷

已用既有模型事後補看train／OOF差距。直接NN第二輪約40.70／92.74 kcal，訓練改善遠大於驗證，不能只以更深網路作為下一步。當時的調參邏輯、吳恩達流程對照與尚未完成項目保留在 result/generalization_diagnostics/README.md；後續學習曲線與單因素檢查已於 T20 補齊，舊報告不改寫。程式與輕量結果納入版本控制，原始資料與權重仍在本機，該輪尚未使用官方test。

## 先前：全連接頭架構與調參完成

16組NN候選（含一／兩層、Dropout、正則化與學習率）及15組Ridge alpha已完成巢狀五折。直接Ridge96.19、直接NN92.74、分解Ridge109.54、分解NN97.70 kcal。直接NN三種子平均92.62±0.73，改善很小；分解NN97.54±1.17，較第一輪改善較明顯。多數折選256→64＋Dropout0.2，完整每折設定與限制見 result/head_tuning/README.md。

所有原版成果保留；該輪尚未使用test；程式與輕量結果納入版本控制，未修改Overleaf正文。固定其他因素的容量與正則化診斷已於 T20 完成；B接著複核架構選擇與誤差，再決定最終方法，A可整理調參前後及診斷圖表。

## 第一輪主比較：NN 與 Ridge

主軸已調整為共同 ResNet 特徵下的 Ridge／NN × 直接營養／密度乘重量四組比較，五折及折內選參皆完成。熱量 MAE：直接 Ridge 96.19、直接 NN 93.29、分解 Ridge 110.75、分解 NN 102.59 kcal。NN 是一層 64／128 隱藏節點加 ReLU 的改寫版，沒有微調 ResNet；該輪尚未使用官方 test。三次初始化的直接 NN MAE 平均 92.75±0.58 kcal。

結果與圖位於 result/head_comparison/README.md。B 下一步複核四組方法、尺度及損失差異，固定主比較設定後，再規劃保留 test 評估與 Overleaf 方法結果撰寫；A 可協助整理該目錄表格與圖片。先前食材鏈列為延伸結果，不刪除。程式與輕量結果納入版本控制。

## 先前比例模型實驗

已另完成「總重 × 食材比例」五折：比例非負且加總為 1，乘相同影像預測總重後加總營養。加入食材機率的比例版熱量 MAE 105.64 kcal，僅影像比例版 106.04，共用總重的密度版 113.46；再乘機率加權反而是 142.29。新版明顯改善舊鏈，但仍未超越直接營養 Ridge 96.19；食材辨識這一步目前沒有明顯額外優勢。各版固定 alpha=1000，未新調參。完整檢查與比較見 result/ingredient_proportion/README.md；原版結果保留，程式與輕量結果納入版本控制。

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

目前全套測試為 142 項通過。重現指令：

~~~powershell
uv run --extra features --extra analysis pytest
uv run --extra features --extra analysis python -X utf8 scripts/run_a_validation.py
~~~

第二行會重新產生正式位置的基準預測與評估輸出。本次驗證在 .local 中的獨立產出目錄完成。

## B 的五折初步成果與下一步

### 第 0 折與後續五折皆已完成

已完成第 0 折食材辨識：以其餘 2,201 筆訓練，對第 0 折的 552 筆預測食材存在機率。輸入是 512 維特徵，標註是 supervision.npz 的 ingredient_presence；食材欄位依 ingredient_ids 對應。保留完整字典，預測形狀為 552×555，每個值介於 0 與 1。

入口為 scripts/run_ingredient_presence.py --fold 0。固定 C=1，192 種食材使用 Logistic，363 種訓練無正例而輸出 0；固定 0.5 門檻 micro-F1 為 0.4014。機率檔位於 data/features/ingredient_presence/fold_0.npz，模型位於 .local/models/ingredient_presence/fold_0.joblib。設定、指標與來源雜湊見 result/ingredient_presence/fold_0/summary.json。這是單折食材辨識，尚未產生鏈模型的營養預測。

ResNet-18 已在 src/nutrition5k/features.py 建立並凍結，移除原分類頭後輸出 512 維；權重位於 .local/torch/hub/checkpoints/resnet18-f37072fd.pth。本次沿用既有特徵，只訓練其後的 Logistic。

| 工作 | 完成條件 |
|---|---|
| 對齊資料（完成） | 特徵、食材標註與 cohort 皆以 dish_id 對應 |
| 建立 Logistic 模型（完成） | 標準化只用當折訓練集合擬合；單一類別食材採明確的常數回退 |
| 產生第 0 折機率（完成） | 保留 dish_id、ingredient_ids、validation_fold 與機率陣列 |
| 推廣到五折（完成） | 每筆訓練餐點恰有一筆折外機率，日期群組不跨折 |

其餘四折已完成；2753×555 食材機率的整體 micro-F1 為 0.3752。已依下述內層交叉預測方式接上重量模型與營養加總，固定 alpha=1000。熱量 MAE：直接營養 96.19、整餐分解 110.75、僅影像估食材重量 171.10、加入食材機率 200.20 kcal。食材鏈平均預測重量 360.44 g，真實平均 217.03 g，存在明顯缺席食材重量累加問題。下一步優先研究食材稀疏性與重量分配；任何門檻或選參只能在訓練資料內完成。

### 接重量模型時的折外機率

在每個外層折內，先用該折的訓練資料再做內層分組交叉預測，產生重量模型訓練用的食材機率；重量模型接收「影像特徵＋這些內層折外機率」。對外層驗證資料，則使用僅在外層訓練資料擬合的分類器產生機率，再預測重量並查表加總。

整份資料的五折食材機率可作食材辨識評估，但不能直接拿來當另一個外層折內所有重量訓練列的輸入，因為那些分類器可能曾使用該外層驗證集合的標註。

### 最後交接格式

完整食材鏈輸出 validation_predictions.csv，包含 dish_id、validation_fold、model，以及 pred_calories、pred_fat_g、pred_carb_g、pred_protein_g。以相同 cohort 與共用評分函式比較；本次已輸出 result/chain/validation_predictions.csv，並以共用函式完成四種方法比較，見 result/ingredient_mass/nutrition_comparison.csv。獨立 CSV 評估入口已由 PR #2 加入，T08 三路整合另由 PR #3 合併；可執行 scripts/evaluate_predictions.py 重算。

Overleaf 資料章已更新為「官方訓練集內依拍攝日期分組五折，日期為餐盤群組代理」；食材鏈現有結果屬固定初始設定，Overleaf 方法與結果仍待 B 複核後逐段撰寫。
