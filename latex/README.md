# A4 研究論文

`paper.tex` 與 `references.bib` 及本資料夾 `figures/` 為可編譯來源。使用 XeLaTeX → Biber → XeLaTeX → XeLaTeX。`kaiu.ttf` 是本機可選字型，不納入 Git；若沒有，依序使用 DFKai-SB 或 TeX Live 的 FandolKai-Regular。編譯產生的 `paper.pdf` 與暫存檔不作為來源版控。

結果章包含三條路徑起始／目前版本的熱量 RMSE、食材比例鏈五外四內選參的 MAE/RMSE，以及方法與測試資料範圍的限制。調參程式及逐筆折外預測在 `scripts/run_ingredient_tuning.py` 與 `result/ingredient_tuning/`。
