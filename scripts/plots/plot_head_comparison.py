"""Create the local four-method comparison figure with the installed plot environment."""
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
metrics = pd.read_csv(ROOT / "result/head_comparison/validation_metrics.csv")
calories = metrics.loc[metrics.target.eq("calories")].set_index("model").mae
times = pd.read_csv(ROOT / "result/head_comparison/timing_summary.csv").set_index("model")
positions = np.arange(2)
width = .32
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for axis, label, field, ymax in [(axes[0], "熱量 MAE（kcal，越低越好）", "error", 130),
                                (axes[1], "五折選參＋外層訓練時間（秒）", "time", 24)]:
    for offset, family, color, display in [(-width/2, "ridge", ".65", "Ridge"),
                                            (width/2, "nn", ".25", "NN")]:
        keys = [f"{family}_direct", f"{family}_density_mass"]
        values = (calories.loc[keys].to_numpy() if field == "error" else
                  times.loc[keys, "selection_plus_refit_seconds"].to_numpy())
        bars = axis.bar(positions+offset, values, width=width, color=color, label=display)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x()+bar.get_width()/2, value+ymax*.02, f"{value:.2f}",
                      ha="center", va="bottom", fontsize=11)
    axis.set_xticks(positions, ["直接預測整餐營養", "每克營養 × 預測總重"])
    axis.set_ylabel(label)
    axis.set_ylim(0, ymax)
    axis.grid(axis="y", color=".9", linewidth=.6)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="upper left", ncols=2)
axes[0].set_title("預測誤差：NN 小幅改善", pad=15)
axes[1].set_title("後端訓練成本：Ridge 較低", pad=15)
fig.suptitle("同一 ResNet-18 特徵：Ridge 與 NN 的五折比較", fontsize=14, y=1.03)
fig.text(.5, -.03, "n＝2,753；NN 主初始化 base seed＝42；CPU 兩執行緒；官方 test 未使用",
         ha="center", fontsize=10)
fig.tight_layout(w_pad=2)
output = ROOT / "result/head_comparison/preview.png"
fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(output)
