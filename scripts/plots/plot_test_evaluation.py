"""Plot locked-model test results and error diagnostics without fitting models."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "result/final_test"
MODEL_LABELS = {
    "ridge_direct": "Ridge：直接預測",
    "nn_direct": "NN：直接預測",
    "ridge_density_mass": "Ridge：密度 × 重量",
    "nn_density_mass": "NN：密度 × 重量",
}
MODELS = tuple(MODEL_LABELS)


def configure_style():
    font_path = Path("C:/Windows/Fonts/msjh.ttc")
    family = (FontProperties(fname=str(font_path)).get_name() if font_path.is_file()
              else ["Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans CJK SC", "DejaVu Sans"])
    plt.rcParams.update({
        "font.family": family, "axes.unicode_minus": False, "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def finite_columns(frame, columns, *, label):
    if missing := set(columns) - set(frame):
        raise ValueError(f"{label}: missing columns {sorted(missing)}")
    if frame.empty or frame[list(columns)].isna().any().any():
        raise ValueError(f"{label}: empty or missing numeric values")
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: nonfinite {column}")


def read_inputs(source):
    paths = {name: source / name for name in
             ("metrics.csv", "predictions.csv", "prior_oof_metrics.csv")}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Run the final test evaluation first; missing: " + ", ".join(missing))
    metrics = pd.read_csv(paths["metrics.csv"])
    predictions = pd.read_csv(paths["predictions.csv"])
    prior = pd.read_csv(paths["prior_oof_metrics.csv"])
    for frame, keys, label in (
            (metrics, ["model", "split", "target"], "metrics"),
            (predictions, ["model", "split", "dish_id"], "predictions"),
            (prior, ["model", "target"], "prior OOF")):
        if not set(keys) <= set(frame) or frame.empty:
            raise ValueError(f"{label}: missing identifiers or empty table")
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f"{label}: missing or duplicate identifiers")
    finite_columns(metrics, ["mae", "rmse", "mean_error"], label="metrics")
    finite_columns(prior, ["mae", "rmse"], label="prior OOF")
    finite_columns(predictions, ["true_calories", "pred_calories"], label="predictions")
    for model in MODELS:
        for split in ("train", "test"):
            rows = predictions.loc[predictions.model.eq(model) & predictions.split.eq(split)]
            measured = metrics.loc[metrics.model.eq(model) & metrics.split.eq(split)
                                   & metrics.target.eq("calories")]
            if rows.empty or len(measured) != 1:
                raise ValueError(f"Need one calorie metric and predictions for {model}/{split}")
            error = rows.pred_calories.to_numpy() - rows.true_calories.to_numpy()
            for name, value in (("mae", np.abs(error).mean()),
                                ("rmse", np.sqrt(np.mean(error**2))),
                                ("mean_error", error.mean())):
                if not np.isclose(measured.iloc[0][name], value, atol=2e-7, rtol=1e-8):
                    raise ValueError(f"Metric does not match predictions: {model}/{split}/{name}")
        if len(prior.loc[prior.model.eq(model) & prior.target.eq("calories")]) != 1:
            raise ValueError(f"Need one prior OOF calorie metric for {model}")
    expected_ids = set(predictions.loc[predictions.model.eq(MODELS[0])
                                      & predictions.split.eq("test"), "dish_id"])
    for model in MODELS:
        actual_ids = set(predictions.loc[predictions.model.eq(model)
                                        & predictions.split.eq("test"), "dish_id"])
        if actual_ids != expected_ids:
            raise ValueError("Test dish IDs differ across models")
    return metrics, predictions, prior


def save_figure(fig, destination):
    fig.savefig(destination, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(destination)


def plot_generalization(metrics, prior, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), sharey=True)
    maximum = 0.0
    for axis, kind, title in zip(axes, ("direct", "density_mass"),
                                  ("直接預測整餐營養", "每克營養 × 預測總重")):
        names = [f"{family}_{kind}" for family in ("ridge", "nn")]
        x = np.arange(2)
        for offset, split, label, color in ((-.24, "train", "訓練集", ".78"),
                                           (0., "oof", "原五折驗證（OOF）", ".48"),
                                           (.24, "test", "測試集", ".15")):
            values = []
            for name in names:
                if split == "oof":
                    row = prior.loc[prior.model.eq(name) & prior.target.eq("calories")]
                else:
                    row = metrics.loc[metrics.model.eq(name) & metrics.split.eq(split)
                                      & metrics.target.eq("calories")]
                values.append(float(row.iloc[0].mae))
            maximum = max(maximum, *values)
            bars = axis.bar(x+offset, values, width=.23, label=label, color=color)
            for bar, value in zip(bars, values):
                axis.annotate(f"{value:.2f}", (bar.get_x()+bar.get_width()/2, value),
                              xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10)
        axis.set_xticks(x, ["Ridge", "NN"])
        axis.set_title(title, pad=12)
        axis.set_ylabel("熱量 MAE（kcal，越低越好）")
        axis.grid(axis="y", color=".9", linewidth=.6)
        axis.set_axisbelow(True)
    axes[0].set_ylim(0, maximum*1.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=3, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .94), fontsize=10)
    fig.suptitle("訓練、交叉驗證與最終測試的熱量誤差", fontsize=15, y=1)
    fig.text(.5, .025,
             "訓練／測試：全訓練集重新擬合的模型；OOF：先前五折各自訓練的模型\n"
             "三組數字用於泛化比較；不是同一模型隨 epoch 變化的曲線",
             ha="center", va="bottom", fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, .87), w_pad=2)
    save_figure(fig, destination)


def test_frames(predictions):
    return {model: predictions.loc[predictions.model.eq(model)
                                   & predictions.split.eq("test")].copy()
            for model in MODELS}


def plot_test_predictions(predictions, destination):
    parts = test_frames(predictions)
    maximum = max(float(part[["true_calories", "pred_calories"]].max().max())
                  for part in parts.values())
    limit = max(1., maximum)*1.06
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.6), sharex=True, sharey=True)
    for axis, (model, part) in zip(axes.flat, parts.items()):
        truth, prediction = part.true_calories.to_numpy(), part.pred_calories.to_numpy()
        error = prediction-truth
        axis.scatter(truth, prediction, s=15, color=".22", alpha=.43, edgecolors="none", rasterized=True)
        axis.plot([0, limit], [0, limit], color=".55", linestyle="--", linewidth=1)
        axis.set(xlim=(0, limit), ylim=(0, limit), xlabel="真實熱量（kcal）",
                 ylabel="預測熱量（kcal）")
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(MODEL_LABELS[model], pad=10)
        axis.text(.035, .965, f"n={len(part)}\nMAE={np.abs(error).mean():.2f} kcal\n"
                  f"平均誤差={error.mean():+.2f} kcal", transform=axis.transAxes,
                  ha="left", va="top", fontsize=10)
        axis.grid(color=".92", linewidth=.5)
        axis.set_axisbelow(True)
    fig.suptitle("最終測試集：真實值與預測值", fontsize=15, y=.995)
    fig.text(.5, .015, "虛線為預測完全正確；平均誤差＝預測值減真實值，正值為高估、負值為低估",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .965), h_pad=2, w_pad=2)
    save_figure(fig, destination)


def plot_test_residuals(predictions, destination):
    parts = test_frames(predictions)
    x_limit = max(1., max(float(part.true_calories.max()) for part in parts.values()))*1.06
    y_limit = max(1., max(float((part.pred_calories-part.true_calories).abs().max())
                         for part in parts.values()))*1.08
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True, sharey=True)
    for axis, (model, part) in zip(axes.flat, parts.items()):
        error = part.pred_calories.to_numpy()-part.true_calories.to_numpy()
        axis.scatter(part.true_calories, error, s=16, color=".22", alpha=.45,
                     edgecolors="none", rasterized=True)
        axis.axhline(0, color=".48", linestyle="--", linewidth=1)
        axis.set(xlim=(0, x_limit), ylim=(-y_limit, y_limit), xlabel="真實熱量（kcal）",
                 ylabel="預測值減真實值（kcal）")
        axis.set_title(MODEL_LABELS[model], pad=10)
        axis.grid(color=".92", linewidth=.5)
        axis.set_axisbelow(True)
    fig.suptitle("最終測試集：誤差出現在哪種餐點熱量？", fontsize=15, y=.995)
    fig.text(.5, .015, "每點為一份餐點；零線上方為高估，下方為低估；四圖使用相同座標範圍",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .96), h_pad=2, w_pad=2)
    save_figure(fig, destination)


def plot_density_components(predictions, destination):
    columns = ["true_mass_g", "pred_mass_g", "true_calories_per_g", "pred_calories_per_g"]
    models = ["ridge_density_mass", "nn_density_mass"]
    part = predictions.loc[predictions.model.isin(models) & predictions.split.eq("test")].copy()
    if not set(columns) <= set(part):
        return False
    finite_columns(part, columns, label="test density components")
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.1))
    for column, (truth_name, pred_name, title, unit) in enumerate((
            ("true_mass_g", "pred_mass_g", "整餐重量", "g"),
            ("true_calories_per_g", "pred_calories_per_g", "每克熱量", "kcal/g"))):
        limit = max(1., float(part[[truth_name, pred_name]].max().max()))*1.06
        for row, model in enumerate(models):
            axis = axes[row, column]
            frame = part.loc[part.model.eq(model)]
            error = frame[pred_name].to_numpy()-frame[truth_name].to_numpy()
            axis.scatter(frame[truth_name], frame[pred_name], s=15, color=".22", alpha=.43,
                         edgecolors="none", rasterized=True)
            axis.plot([0, limit], [0, limit], color=".55", linestyle="--", linewidth=1)
            axis.set(xlim=(0, limit), ylim=(0, limit), xlabel=f"真實{title}（{unit}）",
                     ylabel=f"預測{title}（{unit}）")
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{'Ridge' if model.startswith('ridge') else 'NN'}：{title}", pad=10)
            axis.text(.035, .965, f"MAE={np.abs(error).mean():.2f} {unit}\n"
                      f"平均誤差={error.mean():+.2f} {unit}", transform=axis.transAxes,
                      ha="left", va="top", fontsize=10)
            axis.grid(color=".92", linewidth=.5)
            axis.set_axisbelow(True)
    fig.suptitle("最終測試集：分解模型的重量與營養密度", fontsize=15, y=.995)
    fig.text(.5, .015, "測試時重量與每克熱量均由模型預測；虛線為預測完全正確",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .965), h_pad=2, w_pad=2)
    save_figure(fig, destination)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="Directory containing the three evaluation CSV files")
    parser.add_argument("--output", type=Path,
                        help="Output directory; default is the source directory")
    args = parser.parse_args()
    metrics, predictions, prior = read_inputs(args.source)
    output = args.output or args.source
    output.mkdir(parents=True, exist_ok=True)
    configure_style()
    plot_generalization(metrics, prior, output / "generalization_comparison.png")
    plot_test_predictions(predictions, output / "test_predictions.png")
    plot_test_residuals(predictions, output / "test_residuals.png")
    plot_density_components(predictions, output / "test_density_components.png")


if __name__ == "__main__":
    main()
