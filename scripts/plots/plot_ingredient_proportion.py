"""Plot the local fixed-setting proportion experiment using installed matplotlib."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
font = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
metrics = pd.read_csv(ROOT / "result/ingredient_proportion/nutrition_comparison.csv")
order = ["direct", "density_shared_mass", "proportion_image", "proportion_chain_features",
         "proportion_chain", "chain"]
labels = ["直接預測營養", "密度 × 共用總重", "僅影像估比例", "加入食材機率估比例",
          "比例再乘機率加權", "舊版食材重量鏈"]
values = metrics.loc[metrics.target.eq("calories")].set_index("model").loc[order, "mae"]
summary = json.loads((ROOT / "result/ingredient_proportion/summary.json").read_text(encoding="utf-8"))
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.3, 1]})
bars = left.barh(labels, values, height=.62, color=[".2", ".65", ".55", ".35", ".65", ".8"])
left.invert_yaxis()
for bar, value in zip(bars, values):
    left.text(value + 2, bar.get_y()+bar.get_height()/2, f"{value:.2f}", va="center")
left.set(xlim=(0, 230), xlabel="熱量 MAE（kcal，越低越好）")
left.set_title("相同五折：新版改善，但仍高於直接預測", pad=15)
left.grid(axis="x", color=".9", linewidth=.6)
left.set_axisbelow(True)
means = [217.0301489284417, 360.439842338305,
         summary["total_mass_metrics"]["mean_predicted_mass_g"]]
bars = right.bar(["真實平均", "舊食材鏈", "新版比例鏈"], means, width=.6, color=[".2", ".8", ".4"])
for bar, value in zip(bars, means):
    right.text(bar.get_x()+bar.get_width()/2, value+8, f"{value:.2f}", ha="center")
right.set(ylim=(0, 520), ylabel="每份餐點平均總重（g）")
right.set_title("食材比例必須在預測總重內分配", pad=15)
right.text(.5, .96, "整餐重量 MAE：154.39 → 60.38 g\n"
           "加入食材機率估比例：106.04 → 105.64 kcal\n"
           "食材辨識這一步的額外改善仍小",
           transform=right.transAxes, va="top", ha="center", fontsize=9.5, linespacing=1.6)
fig.suptitle("總重 × 食材比例：2,753 筆折外預測，官方 test 未使用", fontsize=14, y=1.02)
fig.tight_layout(w_pad=2)
destination = ROOT / "result/ingredient_proportion/preview.png"
fig.savefig(destination, dpi=160, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(destination)
