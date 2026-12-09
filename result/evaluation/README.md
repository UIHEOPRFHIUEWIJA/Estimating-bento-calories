# T03：三條路徑的共用 validation 評估

使用固定的 2,753 筆訓練資料與五個 validation 折，依 dish_id 對齊原始營養標註及三份折外預測。三條路徑均以同一個 evaluate_validation 函式計算 MAE 與 RMSE；熱量單位為 kcal，其餘三項為 g。官方 506 筆 test 未參與這張表。

## 結果

| 方法 | 熱量 MAE / RMSE (kcal) | 脂肪 MAE / RMSE (g) | 碳水 MAE / RMSE (g) | 蛋白質 MAE / RMSE (g) |
|---|---:|---:|---:|---:|
| 直接 Ridge (`direct`) | 96.19 / 134.17 | 6.75 / 9.85 | 8.61 / 11.50 | 9.27 / 13.95 |
| 整餐分解 Ridge (`density_mass`) | 110.75 / 151.17 | 7.96 / 11.13 | 9.36 / 12.39 | 9.70 / 14.72 |
| 食材推論鏈初版 (`chain`) | 200.20 / 261.01 | 10.95 / 14.21 | 16.87 / 22.13 | 16.11 / 21.39 |

完整精度在 validation_comparison.csv；validation_metrics.csv 另有每項營養的中位數及第 90 百分位絕對誤差。三種模型的訓練方式及所用中間標註不同，這張表只表示相同餐點、相同最終目標和相同指標下的預測誤差。食材鏈初版誤差較高，其重量高估原因見 result/ingredient_mass/README.md；後續比例模型屬另一輪探索，不取代此初版比較。

## 重現與檢查

在專案根目錄執行：

```powershell
uv run --extra analysis python -X utf8 scripts/evaluate_predictions.py
```

程式讀取 docs/provenance/week1/cohort.csv、本機 data/processed/manifest.csv，以及 result/direct、result/density_mass、result/chain 的 validation_predictions.csv。若資料在另一個 checkout，可用 --manifest 指定其路徑。程式拒絕缺少餐點、重複 ID、錯誤折次或非有限預測值；依 ID 比對，不依檔案列順序。輸出寫入本目錄的兩份 CSV。
