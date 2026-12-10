# 論文來源

第五節實驗設計已寫入 sections/experiments.tex，由 main.tex 直接引入。內容包含四組主要模型、食材延伸、分階段候選與控制條件、內外層驗證、指標、近似配對統計及消融設計；不放預測成績。固定100輪的診斷實驗與後續採early stopping的選參實驗分開敘述，並保留首次測試後持續開發的探索性界線。若直接貼入自己的主檔，整段取代原第五節，避免重複章節標題與標籤。

架構圖已移除 a／b／c／d 標記，方法一與二標為「原論文方法」，其意義是參考 Nutrition5k 第4.3及4.4節的預測策略；固定ResNet-18、共用512維特徵與256→64預測頭是本研究改寫。方法三的標題改為「辨識食材 → 估計食材重量 → 查表加總營養」，對應Logistic機率、結合影像特徵的Ridge重量估計及固定營養係數加總。

架構圖依使用者提供的 CNN 示意圖重畫為特徵圖堆疊與密集神經元連線。骨幹紋理來自同一張餐點圖經固定模型的真實單通道啟動值，產生程式為 scripts/plots/render_resnet_activations.py；來源、通道與顯示尺度記錄於 result/architecture_figure/activation_provenance.json。堆疊深度及神經元數未依比例，該程式僅繪圖。

architecture_figure_example.tex 可獨立編譯成緊貼邊界的向量圖；main.tex 仍維持 A4 直式。可直接上傳 [Overleaf 圖檔包](../../output/overleaf/resnet18_tensor_diagram.zip)，保留資料夾結構，另補 kaiu.ttf，再選 XeLaTeX。圖碼需搭配 figures/data_eggs.png 及 figures/resnet_maps/ 下五張紋理；圖檔包已包含這些圖片。最新向量圖位於 output/pdf/resnet18_tensor_architecture.pdf，圖中符號與單位請配合正文圖說。

main.tex 整合論文框架、精簡研究背景與 sections/data.tex 資料章節，另在「不同預測架構之比較」引入 sections/architecture_comparison.tex。新增小節比較兩種方法及原／新增損失，依已完成結果說明目前未證明分解優於直接NN，也未證明等效；其餘章節仍維持框架，依後續指示逐段撰寫。

在 Overleaf 使用 XeLaTeX，將 main.tex、references.bib 與本機的 kaiu.ttf 上傳到同一層。本版使用 biblatex/biber，引用方式仍是 \cite{文獻代號}。

本機字型已複製到此資料夾，但由 .gitignore 排除。根目錄的「分析初稿.pdf」為使用者原有檔案；本次沒有覆寫，也沒有將它宣稱為由此版本編譯的成品。

先前完整規劃與 Mermaid 位於 ../archive/overleaf_proposal_20261206/。其中的日期、資料版本與方法細節屬早期規劃，與目前可執行程式的狀態分開保存。

資料與前處理章節由 B 負責。figures 內的四張資料示意圖為原資料的直接副本；描述統計使用排除異常後的 2,753 張訓練影像。

架構比較的兩張新圖與表格來自result/architecture_comparison；原固定五折的三種子描述與25折等權配對推論分開呈現，不混用先前test成績。圖表與引用經XeLaTeX／biber編譯檢查，預覽僅代表目前部分完成的論文，不是已填完所有章節的成品。

`sections/model_architecture.tex` 在「共同影像特徵與遷移學習」引入 `figures/resnet18_three_paths.tikz`。圖上半部畫固定 ResNet-18 的四個殘差群組、BasicBlock 捷徑、全域平均池化與512維特徵；下半部分成直接NN、重量×密度NN及Logistic／Ridge食材鏈。第三條是訓練集驗證的延伸方法，並非三組NN比較；本圖依本專案程式繪製，不是Nutrition5k原論文架構。

將整個本資料夾的來源上傳至Overleaf，保留 `sections/` 與 `figures/` 結構。`main.tex` 已載入 `tikz` 及 `arrows.meta,positioning,calc,fit,backgrounds`，不需要Mermaid、外部繪圖或shell escape。若搬到自己的主檔，先加入相同TikZ套件，再以 `\input{sections/model_architecture}` 引入。圖中中文字沿用主檔標楷體，節點座標單位為mm，請調整原始節點而非將整張圖縮小。

四頁架構與公平比較預覽：`../../output/pdf/model_architecture_and_comparison_preview.pdf`。整份 `main.tex` 仍包含空白框架，預覽只抽出此次已完成的內容。
