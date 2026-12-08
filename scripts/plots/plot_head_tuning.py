"""Plot the second-round search without changing preserved round-one outputs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
font = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False,
                     "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
comparison = pd.read_csv(ROOT / "result/head_tuning/before_after_metrics.csv")
order = ["ridge_direct", "nn_direct", "ridge_density_mass", "nn_density_mass"]
labels = ["Ridge：直接預測", "NN：直接預測", "Ridge：密度 × 重量", "NN：密度 × 重量"]
cal = comparison.loc[comparison.target.eq("calories")].set_index("model").loc[order]
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
locations = np.arange(4)
for offset, key, color, label in [(-.17, "mae_before", ".7", "第一輪"),
                                 (.17, "mae_after", ".25", "架構與調參後")]:
    values = cal[key].to_numpy()
    bars = left.barh(locations+offset, values, height=.32, color=color, label=label)
    for bar, value in zip(bars, values):
        left.text(value+1, bar.get_y()+bar.get_height()/2, f"{value:.2f}", va="center", fontsize=10)
left.set_yticks(locations, labels)
left.invert_yaxis()
left.set(xlim=(0, max(cal.mae_before.max(), cal.mae_after.max())+22),
         xlabel="熱量 MAE（kcal，越低越好）")
left.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.02), fontsize=10)
left.grid(axis="x", color=".9", linewidth=.6)
left.set_axisbelow(True)
for experiment, label, color, marker in [("head_comparison", "第一輪 NN", ".6", "o"),
                                         ("head_tuning", "調參後 NN", ".15", "s")]:
    metrics = pd.read_csv(ROOT / "result" / experiment / "fold_metrics.csv")
    frame = metrics.loc[metrics.model.eq("nn_direct") & metrics.target.eq("calories")].sort_values("validation_fold")
    right.plot(frame.validation_fold, frame.mae, color=color, marker=marker, linewidth=1.5, label=label)
right.set_xticks(np.arange(5))
right.set(xlabel="固定外層驗證折", ylabel="直接預測 NN：熱量 MAE（kcal）")
right.legend(frameon=False)
right.grid(axis="y", color=".9", linewidth=.6)
right.set_title("逐折比較，確認改善是否一致", pad=16)
fig.suptitle("全連接頭架構與調參：保留同一份 ResNet-18 特徵", fontsize=14, y=1.06)
fig.text(.5, -.025, "NN：16 組候選；Ridge：15 組 alpha；2,753 筆五折折外預測；官方 test 未使用",
         ha="center", fontsize=10)
fig.tight_layout(w_pad=2.5)
destination = ROOT / "result/head_tuning/preview.png"
fig.savefig(destination, dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(destination)
