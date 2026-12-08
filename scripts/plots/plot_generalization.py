"""Plot post-hoc fitting/generalization gaps for the two NN search rounds."""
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
table = pd.read_csv(ROOT / "result/generalization_diagnostics/train_validation_gaps.csv")
cal = table.loc[table.target.eq("calories")]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
for axis, model, title in [(axes[0], "nn_direct", "直接預測 NN"),
                            (axes[1], "nn_density_mass", "密度 × 重量 NN")]:
    values = cal.loc[cal.model.eq(model)].set_index("experiment").loc[["head_comparison", "head_tuning"]]
    for offset, key, label, color in [(-.17, "train_mae", "訓練誤差", ".7"),
                                     (.17, "validation_mae", "折外驗證誤差", ".25")]:
        bars = axis.bar(np.arange(2)+offset, values[key], width=.32, color=color, label=label)
        for bar, value in zip(bars, values[key]):
            axis.text(bar.get_x()+bar.get_width()/2, value+2, f"{value:.2f}",
                      ha="center", va="bottom", fontsize=10)
    axis.set_xticks([0, 1], ["第一輪", "第二輪架構搜尋"])
    axis.set_ylim(0, 125)
    axis.set_ylabel("熱量 MAE（kcal）")
    axis.set_title(title, pad=16)
    axis.legend(frameon=False, fontsize=9, ncols=2, loc="upper left")
    axis.grid(axis="y", color=".9", linewidth=.6)
    axis.set_axisbelow(True)
fig.suptitle("事後診斷：訓練更準，不等於驗證等幅改善", fontsize=14, y=1.04)
fig.text(.5, -.035, "同一批外層模型；訓練誤差依各折樣本數加權；落差也可能包含跨日期分布差異",
         ha="center", fontsize=9)
fig.tight_layout(w_pad=2)
output = ROOT / "result/generalization_diagnostics/preview.png"
fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(output)
