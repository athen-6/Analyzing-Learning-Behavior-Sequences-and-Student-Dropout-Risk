import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from clustering.run import OUT
from utils.plots import set_style, save_figure


def draw():
    set_style()
    scores = pd.read_csv(OUT / "scores.csv")
    profile = pd.read_csv(OUT / "profiles.csv")
    best = scores[scores.selected]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, key, title in zip(axes, ["inertia", "silhouette"],
                              ["Tổng bình phương khoảng cách trong cụm", "Silhouette trên toàn bộ lượt học"]):
        ax.plot(scores.k, scores[key], marker="o", linewidth=2)
        ax.scatter(best.k, best[key], s=95, color="#C34928", zorder=3,
                   label=f"k được chọn = {int(best.k.iloc[0])}")
        ax.set_xticks(scores.k)
        ax.set_xlabel("Số cụm k")
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False)
        ax.margins(y=0.15)
    save_figure(fig, "clustering", "selection")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
    labels = [f"Cụm {k}\n(n = {n})" for k, n in zip(profile.cluster, profile.rows)]
    bars = ax.bar(labels, profile.rate, width=0.55, color="#365DA8")
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in profile.rate],
                 label_type="center", color="white", fontweight="bold")
    base = profile.withdrawn.sum() / profile.rows.sum()
    ax.axhline(base, linestyle="--", color="#C34928", label=f"Chung {base:.2%}")
    ax.set_title("Tỷ lệ bỏ học trong từng cụm hành vi", loc="left", pad=10)
    ax.set_xlabel("Cụm xếp theo trung vị số lượt nhấp từ thấp đến cao")
    ax.set_ylim(0, max(profile.rate) * 1.35)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, "clustering", "withdrawn")
    plt.close(fig)


if __name__ == "__main__":
    draw()
