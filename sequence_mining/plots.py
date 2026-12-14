import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from sequence_mining.run import OUT
from utils.plots import RESULT_COLORS, save_figure, set_style


def draw():
    set_style()
    results = pd.read_csv(OUT / "benchmark.csv")
    rows = results.query("algorithm == 'PrefixSpan'")
    x = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    ax, speed = axes
    total = np.zeros(len(x))
    for i, color in enumerate(["#B4DAD5", "#35988D", "#23556A"], start=1):
        counts = rows[f"length_{i}"].to_numpy()
        ax.bar(x, counts, bottom=total, width=0.58, color=color, label=f"{i} mục")
        total += counts
    for k, n in zip(x, total):
        ax.annotate(str(int(n)), (k, n), xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_title("Số mẫu trùng khớp giữa hai thuật toán", loc="left")
    ax.set_ylabel("Số mẫu phổ biến")
    for i, (name, table) in enumerate(results.groupby("algorithm")):
        bars = speed.bar(x + (i - 0.5) * 0.36, table.seconds, width=0.36, label=name)
        speed.bar_label(bars, fmt="%.3f", padding=3, fontsize=10)
    speed.set_title("Thời gian trung vị của 3 lần chạy", loc="left")
    speed.set_ylabel("Giây")
    for a in axes:
        a.set_xticks(x, [f"{s:.0%}" for s in rows.min_support])
        a.set_xlabel("Support tối thiểu")
        a.grid(axis="x", visible=False)
        a.margins(y=0.23)
        a.legend(loc="upper right", frameon=False, ncol=3, fontsize=10)
    save_figure(fig, "sequence_mining", "benchmark")
    plt.close(fig)

    patterns = pd.read_csv(OUT / "patterns.csv")
    selected = patterns.query("days == 2 and items == 2").nlargest(7, "gap_pp")
    y = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(10.5, 5.5), layout="constrained")
    ax.hlines(y, selected.support_withdrawn, selected.support_pass_distinction,
              color="#B0C3CB", linewidth=3, zorder=1)
    ax.scatter(selected.support_withdrawn, y, label="Withdrawn", s=80,
               color=RESULT_COLORS["Withdrawn"], zorder=2)
    ax.scatter(selected.support_pass_distinction, y, label="Pass / Distinction", s=80,
               color=RESULT_COLORS["Pass"], zorder=2)
    ax.set_yticks(y, selected.pattern)
    ax.set_ylim(len(y) - 0.5, -1.3)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Bảy chuỗi hai ngày có chênh lệch support lớn nhất", loc="left", pad=12)
    ax.set_xlabel("Tỷ lệ lượt học trong mỗi nhóm có chuỗi tương ứng")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, ncol=2, loc="upper left")
    save_figure(fig, "sequence_mining", "comparison")
    plt.close(fig)


if __name__ == "__main__":
    draw()
