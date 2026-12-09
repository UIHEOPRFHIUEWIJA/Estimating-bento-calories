# 本次版本控制範圍

依使用者於2026-12-08的指示，將前幾輪先留本機複核的程式、測試、設定、比較表、折外預測及圖檔分批納入GitHub版本控制。

各實驗result目錄的README與檢查JSON保留實驗當時的紀錄；其中「未push」「只留本機」「test未用」描述當時執行與複核階段，不代表目前狀態。保留歷史文件，避免更動實驗來源摘要的雜湊。最新留出測試與誤差分析見result/final_test；先前診斷保留於result/regularization_study及result/generalization_diagnostics。

納入的主要內容：

- 食材辨識五折、食材重量鏈與總重×比例延伸實驗。
- Ridge與NN四組主比較、第二輪全連接架構搜尋、初始化與時間比較。
- 本次新增的訓練／驗證落差事後診斷、調參邏輯與bias／variance限制。
- 2026-12-09新增的固定設定學習曲線與正則化對照：80次擬合、逐epoch與資料量曲線、97項測試；不分析日期因素。
- 2026-12-09新增四組固定模型的506筆測試評估、train/test逐筆預測、泛化圖與誤差診斷；113項測試，不以test選模或調參。
- 可重現入口、單元測試、套件鎖定檔、公開繪圖程式與既有分工文件。

留在本機並由.gitignore排除：原始資料、處理後大型陣列、影像特徵、模型權重、.venv、.local、字型與LaTeX暫存。使用者自行解壓的output/overleaf/data_section_overleaf/副本亦不納入本次提交，正式論文來源仍在docs/paper。

官方test已用於上述四模型的留出評估與誤差分析，未用於模型訓練、選參或early stopping。此次沒有代寫Overleaf尚未要求的章節，也沒有發出GitHub評論、訊息或審查。
