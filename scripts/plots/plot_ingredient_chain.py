"""Build the local scientific preview using the existing base plotting environment."""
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
metrics = pd.read_csv(ROOT / "result/ingredient_mass/nutrition_comparison.csv")
order = ["direct", "density_mass", "ingredient_mass_direct", "chain"]
labels = ["直接預測營養", "整餐密度 × 重量", "食材重量：僅影像", "食材重量：影像＋機率"]
cal = metrics.loc[metrics.target.eq("calories")].set_index("model").loc[order, "mae"]
with np.load(ROOT / "data/features/ingredient_mass/oof.npz", allow_pickle=False) as saved:
    ids = saved["dish_ids"]
    predicted_mass = saved["chain_mass_g"].sum(axis=1)
manifest = pd.read_csv(ROOT / "data/processed/manifest.csv").set_index("dish_id")
actual_mass = manifest.loc[ids, "mass_g"].to_numpy()
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.12]})
bars = left.barh(labels, cal, color=["0.22", "0.42", "0.62", "0.78"], height=.62)
left.invert_yaxis()
for bar, value in zip(bars, cal):
    left.text(value + 3, bar.get_y() + bar.get_height()/2, f"{value:.2f}", va="center", fontsize=11)
left.set_xlim(0, 235)
left.set_xlabel("熱量 MAE（kcal）")
left.set_title("五折折外預測：誤差越低越好", pad=15)
left.grid(axis="x", color="0.9", linewidth=.6)
left.set_axisbelow(True)
right.scatter(actual_mass, predicted_mass, s=7, alpha=.25, color="0.25", edgecolors="none", rasterized=True)
right.plot([0, 1125], [0, 1125], color="black", linestyle="--", linewidth=1, label="預測＝真值")
right.set(xlim=(0, 1125), ylim=(0, 2900), xlabel="真實整餐重量（g）", ylabel="食材鏈預測重量加總（g）")
right.set_title("食材鏈的重量高估", pad=15)
right.text(.04, .96, "每點為一份餐點（n＝2,753）\n"
           f"平均真值 {actual_mass.mean():.0f} g；預測 {predicted_mass.mean():.0f} g\n"
           f"整餐重量 MAE {np.abs(predicted_mass-actual_mass).mean():.2f} g",
           transform=right.transAxes, va="top", fontsize=10, linespacing=1.6)
right.legend(loc="lower right", frameon=False, fontsize=10)
fig.suptitle("食材重量推論鏈：固定初始設定，官方 test 未使用", fontsize=14, y=1.01)
fig.tight_layout(w_pad=2.6)
output = ROOT / "result/ingredient_mass/preview.png"
fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(output)
