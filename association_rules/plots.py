import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from association_rules.run import OUT
from utils.plots import set_style, save_figure


def draw():
    set_style()
    df = pd.read_csv(OUT / "benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, scope, title in zip(axes, ["4w", "full"], ["Bốn tuần đầu", "Toàn bộ nhật ký"]):
        part = df.loc[df.scope == scope]
        x = np.arange(part.min_support.nunique())
        for j, (name, rows) in enumerate(part.groupby("algorithm")):
            bars = ax.bar(x + (j - 0.5) * 0.36, rows.total_seconds, width=0.36, label=name)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
        ax.set_xticks(x, [f"{s:.0%}" for s in part.min_support.unique()])
        ax.set_xlabel("Support tối thiểu")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", pad=10)
        ax.margins(y=0.17)
    axes[0].legend(frameon=False)
    axes[0].set_ylabel("Trung vị thời gian tìm tập và sinh luật (giây)")
    save_figure(fig, "association_rules", "speed")
    plt.close(fig)

    top = pd.read_csv(OUT / "withdrawn_4w.csv").nlargest(6, "lift")
    labels = [x.replace("no_submission", "Chưa nộp bài").replace("no_vle", "không có log VLE")
              .replace("vle=", "").replace(" & ", " + ") for x in top.left]
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    y = np.arange(len(top))
    for shift, col, color, label in [
        (-0.17, "confidence", "#365DA8", "Tất cả lượt học"),
        (0.17, "eligible_confidence", "#00796B", "Đủ điều kiện ngày 28")
    ]:
        bars = ax.barh(y + shift, top[col], height=0.31, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in top[col]], padding=4, fontsize=10)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    ax.set_title("Sáu luật có lift cao nhất trong bốn tuần đầu", loc="left", pad=12)
    ax.set_xlabel("Tỷ lệ Withdrawn trong số lượt học thỏa vế trái")
    save_figure(fig, "association_rules", "withdrawn")
    plt.close(fig)


if __name__ == "__main__":
    draw()
