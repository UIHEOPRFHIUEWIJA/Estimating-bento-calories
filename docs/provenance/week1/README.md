# A 工作的固定資料與驗證規格

`cohort.csv` 來自組員 A 的第 1 週稽核清單：官方深度子集候選 3,265 筆，排除 3 張缺圖、2 筆空盤及 1 筆目視發現白飯重量標籤極端異常的 `dish_1560974769`，最終 train 2,753、test 506。`exclusions.csv` 保留全部原因。原始標籤和圖片並未覆寫。

同學原有的 ResNet-18 特徵含 train 2,754、test 506。A 的模型按 `dish_id` 從 train 特徵排除上述 1 筆，驗證清單不依賴檔案列順序。未重新訓練 CNN。

`group_id` 是同一官方 split、同一洛杉磯當地拍攝日期的保守群組代理，**不是官方餐盤系列 ID**。`validation_fold` 為訓練集固定 5 折；每個日期群組只在一折。官方 test 沒有 validation fold，也不參與調參。相似影像抽樣檢查沒有確認跨日相同餐盤，但這不能證明完全沒有跨日相依。

各模型的 validation 預測須包含 `dish_id`、`validation_fold`、`model`、`pred_calories`、`pred_fat_g`、`pred_carb_g`、`pred_protein_g`。營養預測單位依序為 kcal、g、g、g。B 可用 `scripts/evaluate_predictions.py` 以同一批 ID 和同一套 MAE／RMSE 指標評估鏈模型；程式會拒絕缺筆、重複 ID 或 fold 不一致的預測。模型輸入不能含測試餐點的真實食材、重量或營養。

本目錄只保存小型稽核與切分清單；實際圖片、監督矩陣及 512 維特徵由 `.gitignore` 保留在各人的本機。使用本清單前，兩位組員仍應確認共同採用排除極端標籤的 3,259 筆版本。
