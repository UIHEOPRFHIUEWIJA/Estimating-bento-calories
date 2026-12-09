"""Plot fixed-setting epoch and training-size curves from the regularization study."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "result/regularization_study/curve_summary.csv"
METRIC_LABELS = {
    "calories_mae": "熱量 MAE（kcal）",
    "fat_g_mae": "脂肪 MAE（g）",
    "carb_g_mae": "碳水化合物 MAE（g）",
    "protein_g_mae": "蛋白質 MAE（g）",
    "standardized_nutrient_mae": "四項營養標準化 MAE",
    "standardized_mse": "標準化 MSE",
}
KINDS = (("direct", "直接預測"), ("density_mass", "密度 × 重量"))
VARIANT_STYLES = (
    ("deep128_64", "兩層，無 Dropout", "0.58", "--"),
    ("deep_dropout", "兩層＋Dropout", "0.12", "-"),
    ("deep_dropout_l2strong", "兩層＋Dropout＋較強 L2", "0.35", ":"),
)
FRACTIONS = np.asarray([.25, .5, .75, 1.0])
EPOCHS = np.arange(101)


def configure_style():
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    if font_path.is_file():
        family = FontProperties(fname=str(font_path)).get_name()
    else:
        family = ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def read_curves(source: Path, metric: str) -> pd.DataFrame:
    if not source.is_file():
        raise FileNotFoundError(f"Regularization study summary not found: {source}")
    frame = pd.read_csv(source)
    keys = ["kind", "variant", "training_fraction", "epoch", "evaluation_split"]
    required = {*keys, "mean_fit_count", "n_dishes", metric}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing curve columns: {sorted(missing)}")
    if frame.empty or frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Curve rows must be nonempty and have unique, nonmissing identifiers")
    for column in ("training_fraction", "epoch", "mean_fit_count", "n_dishes", metric):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite curve values in {column}")
    if (not frame.evaluation_split.isin(["train", "validation"]).all()
            or not frame.kind.isin([name for name, _ in KINDS]).all()
            or (frame.training_fraction <= 0).any() or (frame.training_fraction > 1).any()
            or (frame.epoch < 0).any() or (frame.epoch % 1 != 0).any()
            or (frame.mean_fit_count <= 0).any() or (frame.n_dishes <= 0).any()
            or (frame[metric] < 0).any()):
        raise ValueError("Invalid curve split, kind, fraction, epoch, sample count or error")
    return frame


def plot_epoch_curves(frame: pd.DataFrame, metric: str, destination: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), sharex=True, sharey="row")
    for row, (kind, title) in enumerate(KINDS):
        for column, (split, split_label) in enumerate((("train", "訓練誤差"),
                                                       ("validation", "驗證誤差"))):
            axis = axes[row, column]
            for variant, label, color, style in VARIANT_STYLES:
                subset = frame.loc[
                    frame.kind.eq(kind) & frame.variant.eq(variant)
                    & frame.evaluation_split.eq(split)
                    & np.isclose(frame.training_fraction, 1.0, rtol=0, atol=1e-8)
                ].sort_values("epoch")
                if not np.array_equal(subset.epoch.to_numpy(), EPOCHS):
                    plt.close(fig)
                    raise ValueError(f"Expected epochs 0–100: {kind}/{variant}/{split}, fraction=1")
                axis.plot(subset.epoch, subset[metric], color=color, linestyle=style,
                          linewidth=1.8, label=label)
            axis.set_title(f"{title}：{split_label}", pad=11)
            axis.set_xlabel("訓練 epoch（0 為訓練前）")
            axis.set_ylabel(METRIC_LABELS[metric])
            axis.set_xlim(0, 100)
            axis.grid(axis="y", color="0.9", linewidth=.6)
            axis.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("固定設定的訓練／驗證曲線", fontsize=15, y=.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .948),
               ncols=3, frameon=False, fontsize=10)
    fig.text(.5, .015, "各折使用完整訓練資料；五折彙整；固定訓練至 100 epochs；官方 test 未使用",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .045, 1, .89), h_pad=2.4, w_pad=2.4)
    fig.savefig(destination, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_size_curves(frame: pd.DataFrame, metric: str, destination: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for axis, (kind, title) in zip(axes, KINDS):
        selected = frame.loc[frame.kind.eq(kind) & frame.variant.eq("deep_dropout")
                             & frame.epoch.eq(100)]
        curves = {}
        for split in ("train", "validation"):
            part = selected.loc[selected.evaluation_split.eq(split)].sort_values("training_fraction")
            if (len(part) != len(FRACTIONS)
                    or not np.allclose(part.training_fraction.to_numpy(), FRACTIONS, rtol=0, atol=1e-8)):
                plt.close(fig)
                raise ValueError(f"Expected four training fractions at epoch 100: {kind}/{split}")
            curves[split] = part
        counts = curves["train"].mean_fit_count.to_numpy()
        if (not np.allclose(counts, curves["validation"].mean_fit_count, rtol=0, atol=1e-8)
                or not (np.diff(counts) > 0).all()):
            plt.close(fig)
            raise ValueError(f"Training and validation must use the same increasing fit sizes: {kind}")
        for split, label, color, style, marker in (
                ("train", "訓練誤差", "0.55", "--", "o"),
                ("validation", "驗證誤差", "0.12", "-", "s")):
            axis.plot(counts, curves[split][metric], color=color, linestyle=style,
                      marker=marker, markersize=5, linewidth=1.8, label=label)
        axis.set_xticks(counts, [f"{count:.0f}\n({fraction:.0%})"
                                for count, fraction in zip(counts, FRACTIONS)])
        axis.set_title(title, pad=12)
        axis.set_xlabel("平均訓練筆數（括號為每折訓練集合比例）", fontsize=10)
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.legend(frameon=False, loc="best")
        axis.grid(axis="y", color="0.9", linewidth=.6)
        axis.set_axisbelow(True)
    fig.suptitle("固定兩層＋Dropout 模型：資料量學習曲線", fontsize=15, y=.99)
    fig.text(.5, .015, "各比例沿用相同設定，取 epoch 100；五折彙整；官方 test 未使用",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .91), w_pad=2.5)
    fig.savefig(destination, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SOURCE.parent)
    parser.add_argument("--metric", choices=tuple(METRIC_LABELS), default="calories_mae")
    parser.add_argument("--suffix", default="", help="Optional filename suffix, e.g. _standardized")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]*", args.suffix):
        parser.error("--suffix may contain only letters, digits, underscores or hyphens")
    configure_style()
    frame = read_curves(args.input, args.metric)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    epoch_output = args.output_dir / f"epoch_curves{args.suffix}.png"
    size_output = args.output_dir / f"size_curves{args.suffix}.png"
    plot_epoch_curves(frame, args.metric, epoch_output)
    plot_size_curves(frame, args.metric, size_output)
    print(epoch_output.resolve())
    print(size_output.resolve())


if __name__ == "__main__":
    main()
