"""Plot the prespecified five-setting study; never load features or fit a model."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ORDER = ["baseline", "dropout_01", "dropout_03", "l2_0003", "l2_003", "inner_selected"]
LABELS = ["基準：p=0.2，L2=0.01", "Dropout=0.1", "Dropout=0.3", "L2=0.003", "L2=0.03", "內層選參程序"]


def configure_style():
    font = Path("C:/Windows/Fonts/msjh.ttc")
    family = FontProperties(fname=str(font)).get_name() if font.exists() else "Noto Sans CJK TC"
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})


def main(source):
    data = pd.read_csv(source / "seed_stability.csv")
    keys = ["kind", "candidate", "evaluation_split", "target"]
    if data.duplicated(keys).any() or not np.isfinite(data[["mae_mean", "mae_sd"]]).all().all():
        raise ValueError("Invalid seed summary")
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4))
    for row, (kind, title) in enumerate((("direct", "直接預測"), ("density_mass", "密度 × 重量"))):
        part = data.loc[data.kind.eq(kind) & data.target.eq("calories")
                        & data.evaluation_split.eq("validation")].set_index("candidate")
        if set(part.index) != set(ORDER) or not part.initialization_runs.eq(3).all():
            raise ValueError("Expected six procedures and all three initializations")
        for column, (names, ticks, label) in enumerate((
                (["dropout_01", "baseline", "dropout_03"], [.1, .2, .3], "Dropout（固定 L2=0.01）"),
                (["l2_0003", "baseline", "l2_003"], [.003, .01, .03], "L2 weight decay（固定 Dropout=0.2）"))):
            axis = axes[row, column]
            chosen = part.loc[names]
            x = np.arange(3)
            axis.errorbar(x, chosen.mae_mean, yerr=chosen.mae_sd, color=".2", marker="o",
                          capsize=4, linewidth=1.5, markersize=5)
            for i, value in enumerate(chosen.mae_mean):
                axis.annotate(f"{value:.2f}", (i, value+chosen.mae_sd.iloc[i]),
                              xytext=(0, 7), textcoords="offset points", ha="center", fontsize=10)
            axis.set_xticks(x, [str(tick) for tick in ticks])
            axis.set(xlabel=label, ylabel="折外熱量 MAE（kcal）", title=title)
            axis.margins(x=.18, y=.32)
            axis.grid(axis="y", color=".9", linewidth=.6)
            axis.set_axisbelow(True)
    fig.suptitle("五組正則化對照：每次只改一個因素", fontsize=15, y=.99)
    fig.text(.5, .015, "三個初始化的平均 ± SD；不是信賴區間。相同基準重用；訓練輪數各由內層決定；本輪未重評 test。",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .96), h_pad=2, w_pad=2)
    fig.savefig(source / "factor_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), sharex=True)
    for axis, kind, title in zip(axes, ("direct", "density_mass"), ("直接預測", "密度 × 重量")):
        for offset, split, color, label in ((-.18, "train", ".73", "訓練 MAE"),
                                           (.18, "validation", ".2", "折外 MAE")):
            part = data.loc[data.kind.eq(kind) & data.target.eq("calories")
                            & data.evaluation_split.eq(split)].set_index("candidate").loc[ORDER]
            bars = axis.barh(np.arange(6)+offset, part.mae_mean, height=.34,
                             xerr=part.mae_sd, color=color, error_kw={"elinewidth": .8, "capsize": 2}, label=label)
            for bar, value, sd in zip(bars, part.mae_mean, part.mae_sd):
                axis.text(value+sd+1, bar.get_y()+bar.get_height()/2, f"{value:.2f}", va="center", fontsize=9)
        axis.set_yticks(np.arange(6), LABELS)
        axis.invert_yaxis()
        axis.set(xlabel="熱量 MAE（kcal）", title=title)
        axis.grid(axis="x", color=".9", linewidth=.6)
        axis.set_axisbelow(True)
        axis.margins(x=.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc="upper center", bbox_to_anchor=(.5, .935), frameon=False)
    fig.suptitle("同時檢查訓練擬合與泛化落差", fontsize=15, y=.995)
    fig.text(.5, .015, "三個初始化的平均 ± SD；內層選參程序每個外層折可選不同設定；沒有依外層成績挑最佳設定。",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .875), w_pad=2)
    fig.savefig(source / "train_oof_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(source / "factor_comparison.png")
    print(source / "train_oof_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "result/regularization_tuning")
    main(parser.parse_args().source)
