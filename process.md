# 重現流程與檔案定義

截至 2026-12-09，四組主模型已完成首次 506 筆測試評估，見第14節及result/final_test。第1–13節保留各輪當時的執行範圍；其中「test未用」不代表目前尚未評估。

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

目前已完成資料、固定特徵、固定日期群組五折，以及直接 Ridge 與整餐分解的折外驗證。食材辨識五折及重量、營養加總初版已完成，效果較差、待複核調整。標準化與選參在當次訓練折內完成，官方 test 不參與本次驗證。

## 6. 固定五折基準與 B 的工作交接

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_a_validation.py
~~~

此指令使用 docs/provenance/week1/cohort.csv，接受已排除異常的 2,753 筆特徵，也接受僅多出該異常樣本的舊版特徵。它重新產生 median、direct、density_mass 的折外預測，以及 result/evaluation 下的指標、選參紀錄與摘要。

共用評分函式要求預測表和可信真值表都包含 validation_fold，依 dish_id 對齊後逐筆比對；可信 fold 應取自固定 cohort，不能抄自待評分的預測檔。日期僅為餐盤群組的代理。

B 已完成食材機率、條件重量與營養加總初版；結果與接續診斷見 docs/b_handoff.md、result/ingredient_mass/README.md。獨立讀取任意預測 CSV 的命令列入口仍待補齊。

## 7. 食材存在機率：先執行第 0 折

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_presence.py --fold 0
~~~

入口為 scripts/run_ingredient_presence.py，主要實作在 src/nutrition5k/ingredient_presence.py。讀取既有 train_resnet18.npz，依 dish_id 對齊 supervision.npz 與固定 cohort。以非第 0 折的 2,201 筆擬合 StandardScaler 與各食材 Logistic，再預測第 0 折 552 筆。C=1 固定，未以驗證集調參；訓練全無／全有的食材分別輸出 0／1。

機率存於 data/features/ingredient_presence/fold_0.npz，包含 552×555 的 probabilities、dish_ids、ingredient_ids、validation_fold 與 fit_dish_ids；模型保存在 .local/models/ingredient_presence/fold_0.joblib。兩者皆為本機檔。公開摘要與逐食材指標位於 result/ingredient_presence/fold_0；詳細解讀見 result/ingredient_presence/README.md。

ResNet-18 是前段特徵擷取器，建立、移除分類頭與凍結參數在 src/nutrition5k/features.py；權重在 .local/torch/hub/checkpoints/resnet18-f37072fd.pth。此步只訓練特徵後方的 Logistic，毋須重新擷取影像特徵。

其餘四折已由 scripts/run_ingredient_chain.py 完成；單折重跑仍可使用 --fold 1 至 --fold 4。重量模型使用每個外層訓練集合內建立的內層折外食材機率，未以全資料五折機率訓練各外層重量模型。

## 8. 五折食材重量與營養加總初版

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_ingredient_chain.py
~~~

程式沿用並核對外層分類成果，在各外層訓練集內重建內層四折機率。固定 Ridge alpha=1000，同時比較影像＋機率與僅影像兩種重量輸入；預測各食材重量後截為非負，再乘官方每克營養並加總。沒有硬性食材門檻或額外機率相乘。

程式與輕量結果納入版本控制，資料陣列與模型留本機。重量陣列位於 data/features/ingredient_mass/oof.npz；四項營養在 result/chain、result/ingredient_mass_direct；比較、檢查與診斷圖位於 result/ingredient_mass。原有基準輸出不會被這個入口覆寫。官方 test 仍保留至最終評估。

## 9. 總重與食材比例的固定設定實驗

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_proportion_validation.py
~~~

入口另建三種比例版本與共用總重的直接密度版本，全部固定 alpha=1000。比例以食材重量加總作分母，負預測截為 0 後按列正規化，再乘由影像預測的總重；各食材重量加總須等於該預測總重。食材機率的訓練仍在各外層訓練集合內做四折交叉預測，官方 test 未用。

產出位於 data/features/ingredient_proportion、result/ingredient_proportion、.local/models/ingredient_proportion 與 .local/ingredient_proportion；原有食材鏈結果不覆寫。逐版解釋與限制見 result/ingredient_proportion/README.md。程式與輕量結果納入版本控制，資料陣列與模型留本機供複核。

## 10. Ridge 與 NN 的四組主比較

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_head_comparison.py
~~~

使用同一 train_resnet18.npz 與固定 cohort，完成 Ridge／小型 NN × 直接營養／密度乘預測總重。Ridge 沿用八組 alpha 的內層四折選參。NN 比較64／128隱藏節點與兩種 weight decay，輸入及目標尺度只在各訓練折擬合；early stopping只在內層群組進行。外層 refit 的輪數取選定組四個最佳 epoch 中位數，不使用外層驗證列選輪數。

另以兩個初始化重訓選定 NN、沿用其設定與輪數。完整輸出在 result/head_comparison；快取在 data/features/head_comparison/oof.npz；每折模型及尺度在 .local/models/head_comparison。圖表、時間範圍與改寫版限制見 result/head_comparison/README.md。官方 test 未用，原有基準與食材鏈輸出不覆寫；程式與輕量結果納入版本控制。

## 11. 第二輪全連接頭架構與調參

先完成第10節的第一輪主比較，再執行：

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_head_tuning.py
uv run --extra features --extra analysis python -X utf8 scripts/summarize_head_tuning.py
~~~

16個NN候選包含原四組、較強L2正則化、較小學習率，以及128→64／256→64兩層網路與Dropout。Ridge保留原alpha並細查周邊，共15個。所有候選與停止規則先寫入 result/head_tuning/search_plan.json，沿用相同日期分組巢狀五折，仍不使用官方test。

結果、完整候選、各折架構、初始化穩定性、訓練成本與調參前後比較位於 result/head_tuning；預測陣列與模型另存 data/features/head_tuning、.local/models/head_tuning。前一輪 result/head_comparison 不覆寫。程式與輕量結果納入版本控制，資料陣列與模型留本機，Overleaf正文待另行撰寫。

## 12. 事後訓練／驗證落差與繪圖

~~~powershell
uv sync --extra features --extra analysis --extra plots --group dev
uv run --extra features --extra analysis python -X utf8 scripts/diagnose_generalization.py
uv run --extra plots python -X utf8 scripts/plots/plot_generalization.py
~~~

此項事後診斷只讀第一、二輪已擬合的本機模型，不重新訓練或選參。輸出在result/generalization_diagnostics，明確區分train／OOF gap與正式bias–variance分解；後續learning curves另見第13節。

先前四張比較圖的來源也集中在scripts/plots，可在產生相應實驗輸出後以uv run --extra plots python執行。繪圖目前沿用Windows的C:/Windows/Fonts/msjh.ttc；其他系統需提供可顯示繁體中文的字型。原始資料與模型權重不提交；各實驗文件保留執行當時的紀錄，見docs/publication.md。

## 13. 固定設定學習曲線與正則化對照

~~~powershell
uv sync --extra features --extra analysis --extra plots --group dev
uv run --extra features --extra analysis python -X utf8 scripts/run_regularization_study.py
uv run --extra plots python -X utf8 scripts/plots/plot_regularization_study.py
uv run --extra plots python -X utf8 scripts/plots/plot_regularization_study.py --metric standardized_nutrient_mae --suffix _standardized
~~~

新增實作在src/nutrition5k/regularization_study.py，不改前輪訓練入口。五組設定逐項比較深度、Dropout與L2，兩種任務均用原固定五折；參照設定另取25%、50%、75%、100%的巢狀訓練子集合。共80次擬合，各固定100 epochs，記錄epoch 0–100並保存20／100的權重與預測，不從外層曲線選epoch或設定。NNConfig繼承的max_epochs／patience欄位在此入口不啟用。

各子集合各自擬合輸入與目標尺度，驗證列不隨資料比例改變；報告誤差均關閉Dropout、不含L2懲罰。本輪不分析日期因素，不載入官方test特徵，前輪結果保留。固定epochs下資料量同時影響更新次數，且標準化誤差的尺度隨子集合改變，跨資料量解讀以kcal／g為主。完整結果與限制在result/regularization_study/README.md。

公開產出包含逐epoch指標、五折加權摘要、設定與四張圖；模型保存在.local/models/regularization_study，預測陣列在data/features/regularization_study。97項測試通過，另重載80模型及160組checkpoint獨立核對輸出與尺度，見artifact_checks.json。

## 14. 固定模型的首次測試評估與誤差分析

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_final_test.py
uv run --extra plots python -X utf8 scripts/plots/plot_test_evaluation.py
~~~

入口先沿用第二輪16個NN、15個Ridge候選與可信原五折，只在2753筆train選參和NN輪數，再以全train重訓四模型。儲存全部權重及frozen_choices.json後，才讀取506筆test，核對ID、形狀、尺度與標註。固定結果位於result/final_test，權重留在.local/models/final_test；test不參與訓練、選模或early stopping。

四張圖分別比較train／原OOF／test、真實值對預測值、signed殘差、重量與密度。OOF是原巢狀五折模型，本次train/test是全train重擬合，不能當成同模型的epoch曲線。另有按訓練四分位門檻的分組誤差、各模型前十筆失敗案例與真值替換oracle診斷，後者另表且不列為實際成績。本輪沒有分析日期效應或根據test改模型；113項測試通過。

程式拒絕覆寫首次評估。已有結果時，若要核對相同程序，指定新名稱，不改原資料或原結果：

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_final_test.py --experiment-name final_test_reproduction
uv run --extra plots python -X utf8 scripts/plots/plot_test_evaluation.py --source result/final_test_reproduction
~~~

這是同一程序的重現，不是看完test再選參。詳細方法、分組門檻與解讀範圍見result/final_test/README.md；目前尚未對一般手機照片作外部驗證。

## 15. 五組 Dropout／L2 局部調參及歷程紀錄

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_regularization_tuning.py
uv run --extra plots python -X utf8 scripts/plots/plot_regularization_tuning.py
uv run --extra features --extra analysis pytest
~~~

五組共用256→64、learning rate=0.001，Dropout在0.1／0.2／0.3比較且固定L2=0.01；L2在0.003／0.01／0.03比較且固定Dropout=0.2。基準共用，只有五個不同設定。直接與分解兩任務沿用原外層五折、內層四折，所有候選各自以內層決定停止輪數；另保留內層選出候選的OOF程序。三種子沿用選擇及輪數，不挑最幸運種子。

本輪200次內層擬合、150次重訓；122項測試通過。結果在result/regularization_tuning，完整調參理由及期末報告寫法記錄於docs/tuning_journal.md。原始資料、NPZ及模型權重留本機。首次test已被查看，本輪不再載入test特徵、不更新test分數；選模只用train，不宣稱新的獨立測試收益。

完成後不覆寫結果；核對可重現性時使用新名稱：

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_regularization_tuning.py --experiment-name regularization_tuning_reproduction
uv run --extra plots python -X utf8 scripts/plots/plot_regularization_tuning.py --source result/regularization_tuning_reproduction
~~~

逐項對照中部分固定候選略好，但不能看完外層成績後直接選最低者當無偏結果。報告同時呈現內層選參程序、各候選、訓練／OOF、三種子平均及SD，並保留沒有改善的結論。

## 16. 新增整餐營養損失與探索性配對推論

~~~powershell
uv sync --extra features --extra analysis --extra plots --group dev
uv run --extra features --extra analysis python -X utf8 scripts/run_loss_alignment.py
uv run --extra plots python -X utf8 scripts/plots/plot_loss_alignment.py
uv run --extra features --extra analysis python -X utf8 scripts/verify_loss_alignment.py
~~~

新實作src/nutrition5k/loss_alignment.py保留原訓練入口，λ=0完全委派原fit_nn；λ>0在原五個中間目標標準化MSE之外，加入相乘後四項整餐營養的標準化MAE。輸入與兩種目標尺度只在當次訓練列擬合，最終損失可回傳梯度；預測非負規則不變。SciPy納入analysis相依，版本由uv.lock固定。

λ=0／0.1／0.3／1只在內層四折選參；五次外層五折先固定原切分，再做四次群組隨機切分。原五折比較全部λ三種子；其餘只重訓基準及內層勝出者。完成400次內層擬合與180次重訓，133項測試通過。模型及完整逐筆預測留.local/models/loss_alignment、data/features/loss_alignment，公開結果在result/loss_alignment。

同折先平均三種子分數，再形成25組「選λ程序−原模型」的配對差。主要終點是四項營養標準化MAE；Nadeau–Bengio相依修正作近似推論，另報影像比例及僅隨機重分折的敏感度。次要五項指標作Holm調整。方法是近似群組應用，不保證精確涵蓋率，不把fold或種子誤當完全獨立樣本，不宣稱新的獨立test確認。

既有結果不覆寫。run_loss_alignment.py支援--experiment-name新名稱、繪圖支援--source；獨立核對腳本核對本次loss_alignment與本機.local/diagnostics的歷史雜湊，需保留先前資料／模型與本次執行前的指紋檔。完整設計、指標差異、統計假設及結果見result/loss_alignment/README.md。

## 17. 直接與分解NN的公平損失對照

~~~powershell
uv run --extra features --extra analysis python -X utf8 scripts/run_architecture_comparison.py
uv run --extra plots python -X utf8 scripts/plots/plot_architecture_comparison.py
uv run --extra features --extra analysis python -X utf8 scripts/verify_architecture_comparison.py
uv run --extra features --extra analysis pytest
~~~

先完成第16節loss_alignment。新入口核對並重用分解方法的同資料、切分、模型及指標；直接方法補做相同400次內層擬合與180次重訓，λ候選、早停、種子預算不變。fit_aligned新增kind參數，預設仍為density_mass，λ=0精確委派原fit_nn；原實驗結果不改動。

四個整體分數對照是原損失架構差、新增MAE後架構差、直接方法損失改善、兩方法損失改善差；同折先平均三種子，再用原近似修正與四對照Holm，另報敏感度。分解額外使用重量監督，不稱為純架構因果實驗。沒有重評test、沒有新獨立確認，142項測試通過。

結果在result/architecture_comparison，直接完整OOF與模型在data/features/architecture_comparison及.local/models/architecture_comparison。完成結果不覆寫；run支援--experiment-name、plot支援--source，核對腳本使用本次標準目錄與本機.local/diagnostics/architecture_comparison_prior_hashes.json。Overleaf新增sections/architecture_comparison.tex、兩張圖與Nadeau–Bengio引用，並引入sections/model_architecture.tex及figures/resnet18_three_paths.tikz；其餘框架保留。TikZ顯示固定ResNet-18及直接NN、重量×密度NN、Logistic／Ridge食材鏈；公平NN統計比較聚焦前兩者。
