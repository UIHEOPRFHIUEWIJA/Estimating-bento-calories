# 論文來源

main.tex 整合對話中最新的論文框架、精簡研究背景與 sections/data.tex 資料章節；其餘章節維持空白，依使用者後續指示逐段撰寫。沒有填入尚未執行的模型結果。

在 Overleaf 使用 XeLaTeX，將 main.tex、references.bib 與本機的 kaiu.ttf 上傳到同一層。本版使用 biblatex/biber，引用方式仍是 \cite{文獻代號}。

本機字型已複製到此資料夾，但由 .gitignore 排除。根目錄的「分析初稿.pdf」為使用者原有檔案；本次沒有覆寫，也沒有將它宣稱為由此版本編譯的成品。

先前完整規劃與 Mermaid 位於 ../archive/overleaf_proposal_20261206/。其中的日期、資料版本與方法細節屬早期規劃，與目前可執行程式的狀態分開保存。

資料與前處理章節由 B 負責。figures 內的四張資料示意圖為原資料的直接副本；描述統計使用排除異常後的 2,753 張訓練影像。
