# T02 整餐分解的驗證結果

`validation_predictions.csv` 含 2,753 筆官方 train 餐點的五折折外預測。模型從凍結的 512 維 ResNet-18 特徵預測整餐重量與每克營養密度，再相乘得到四項營養。官方 test 不在此檔。
