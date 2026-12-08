# 資料前處理

## 資料版本

本版沿用使用者已有的 224×224 圖片，原始訓練 2,754 張、測試 506 張；排除一筆訓練標註異常後，建模使用 2,753／506 張。已對照其中一張原始 640×480 RGB，確認它經 Lanczos 等比例縮放為 224×168，再於上下各補 28 像素；該張逐像素重建一致。這項縮圖來源驗證僅涵蓋該張，並不宣稱重新推定了全部原圖的處理程序。

D 槽原始 RGB 只有 2,488 張；使用者已決定以現成處理後圖片為準。本專案集中複製選用的 3,260 張圖片，模型載入不再依賴原始 RGB 或 D 槽。

## 實際 CSV 格式

餐點 CSV 沒有表頭。前六欄是 dish_id、total_calories、total_mass、total_fat、total_carb、total_protein；後續每七欄是一種食材的 id、name、grams、calories、fat、carb、protein。沒有額外的 num_ingrs 欄位。

食材字典的檔名是 ingredients_metadata.csv，表頭是 ingr,id,cal/g,fat(g),carb(g),protein(g)。後三種營養素也以每克食材的量表示。數字 id 轉成 ingr_ 加上十位補零後，才能與餐點標註對應。

## 資料品質與切分

以完整影像解碼、檔案 SHA-256 和 dish_id 核對為基礎。原始標註不覆寫；重量與營養加總差異會保留為旗標，不依模型測試誤差刪除樣本。現有影像全部來自 cafe1，cafe2 的整餐零值標註不納入本版。

官方 RGB-D 切分少四筆 train、一筆 test；具體編號由程式重新比對，記錄在 result/preprocessing/summary.json。所有方法都應使用這份同一資料版本。

不同 dish_id 仍可能來自同一餐盤的逐次加菜紀錄。保留官方 train/test 可延續官方的分組安排；自行切 validation 時仍需另行處理這些群組，不能僅以沒有相同 dish_id 就宣稱完全獨立。

## 影像與特徵

共同處理為 RGB → float32 張量 → 像素除以 255 → ImageNet mean/std → 固定 ResNet-18 → 512 維向量。各方法共用同一特徵快照，避免更換骨幹或裁切方式造成比較混淆。

ToTensor 與通道標準化在載入時完成，沒有依全體 Nutrition5k 資料估計像素統計，也沒有把營養真值作為骨幹輸入。整餐與食材標註只作為後續模型監督。

## 參考來源

- [Nutrition5k 官方資料](https://github.com/google-research-datasets/Nutrition5k)
- [Nutrition5k 原論文](https://arxiv.org/abs/2103.03375)
- [ResNet-18 的 ImageNet 預訓練權重與轉換](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

## 人工標註檢查與排除

建模前將訓練樣本 dish_1560974769 列為疑似標籤異常：CSV 標示白飯 2,991 g、整餐 3,051 g、熱量 3,943.325195 kcal，與影像份量不相稱。各食材重量及營養加總仍與整餐欄位吻合，因此先前的加總一致性檢查沒有標出這筆。

由 configs/preprocessing.json 的 excluded_dishes 明確排除該筆，保留原始圖片與 CSV，不自行更正數值。前處理會完整解碼原始快照，建模清單、監督陣列、描述統計與特徵則統一排除；測試集不變。
