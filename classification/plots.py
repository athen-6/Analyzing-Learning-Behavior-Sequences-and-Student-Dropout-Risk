import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from classification.run import OUT
from utils.plots import set_style, save_figure


def draw():
    set_style()
    results = pd.read_csv(OUT / "metrics.csv")
    labels = ["Không bỏ học", "Bỏ học"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    for ax, row in zip(axes, results.itertuples()):
        cm = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                    vmin=0, vmax=results[["tn", "fp", "fn", "tp"]].to_numpy().max(),
                    ax=ax, annot_kws={"fontsize": 15}, xticklabels=labels, yticklabels=labels)
        ax.set_title(row.model, pad=12)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.tick_params(axis="y", labelrotation=0)
    save_figure(fig, "classification", "confusion")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    x = np.arange(3)
    for j, row in enumerate(results.itertuples()):
        values = [row.precision, row.recall, row.f1]
        bars = ax.bar(x + (j - 0.5) * 0.36, values, width=0.36, label=row.model)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=10)
    ax.set_xticks(x, ["Precision", "Recall", "F1"])
    ax.set_ylim(0, 0.65)
    ax.set_title("Nhận diện lớp Withdrawn ở ngưỡng mặc định", loc="left", pad=10)
    ax.legend(frameon=False, fontsize=10, ncol=2)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Decision Tree không dự đoán dương tính. Precision được quy ước bằng 0.", labelpad=12)
    save_figure(fig, "classification", "metrics")
    plt.close(fig)


if __name__ == "__main__":
    draw()
