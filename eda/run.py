import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from utils.paths import CLEAN, REPORTS
from utils.plots import RESULT_COLORS, save_figure, set_style

OUT = REPORTS / "eda"


def number(x, pos=None):
    return f"{x:,.0f}".replace(",", ".")


def summarize():
    students = pd.read_parquet(CLEAN / "enrolments.parquet")
    labels = students.final_result.value_counts().rename_axis("result").reset_index(name="count")
    labels["share"] = labels["count"] / len(students)
    events = pd.read_parquet(CLEAN / "weekly_activity.parquet")
    weekly = events.groupby("week", as_index=False).agg(
        clicks=("clicks", "sum"), active_enrolments=("id_student", "size"),
        log_rows=("log_rows", "sum")
    )
    weekly["clicks_per_enrolment"] = weekly.clicks / len(students)
    resources = pd.read_parquet(CLEAN / "activity_totals.parquet")
    resources = resources.groupby("activity_type", as_index=False)[["clicks", "log_rows"]].sum()
    resources = resources.sort_values("clicks", ascending=False)
    resources["share"] = resources.clicks / resources.clicks.sum()
    audit = pd.read_csv(REPORTS / "preprocessing/classes.csv")
    assert labels["count"].sum() == audit.enrolments.sum()
    for col in ("clicks", "log_rows"):
        assert resources[col].sum() == weekly[col].sum() == audit[col].sum()
    for name, frame in [("labels", labels), ("weekly", weekly), ("resources", resources)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    return labels, weekly, resources


def draw(labels, weekly, resources):
    set_style()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    bars = ax.barh(labels.result, labels["count"], color=[RESULT_COLORS[x] for x in labels.result])
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[f"{number(n)}  ({p:.2%})" for n, p in zip(labels["count"], labels.share)],
                 padding=6, fontsize=11)
    ax.set_title("Kết quả học tập theo lượt đăng ký", loc="left", pad=12)
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    ax.set_xlabel("Số lượt học")
    ax.margins(x=0.32)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "eda", "outcomes")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, layout="constrained")
    for ax, col, title, color in [
        (axes[0], "clicks", "Lượt nhấp trên hệ thống học tập", "#365DA8"),
        (axes[1], "active_enrolments", "Lượt học có hoạt động", "#00796B")
    ]:
        ax.plot(weekly.week, weekly[col], marker="o", ms=4, color=color)
        ax.axvspan(0.5, 4.5, color="#F2D59C", alpha=0.43, label="Bốn tuần đầu")
        ax.set_title(title, loc="left", pad=8)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(number))
        ax.grid(axis="x", visible=False)
        ax.margins(x=0.01, y=0.16)
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].set_xticks([-3, 0, 1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39])
    axes[1].set_xlabel("Tuần so với ngày khai giảng  ·  Tuần 0 và tuần âm thuộc giai đoạn trước khóa học")
    save_figure(fig, "eda", "weekly")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 8.2), layout="constrained")
    bars = ax.barh(resources.activity_type, resources.clicks, color="#365DA8", height=0.68)
    ax.invert_yaxis()
    ax.bar_label(bars, labels=[number(x) for x in resources.clicks], padding=5, fontsize=10)
    ax.set_title("Lượt nhấp theo loại tài nguyên", loc="left", pad=10)
    ax.set_xlabel("Tổng lượt nhấp trong toàn bộ nhật ký")
    ax.xaxis.set_major_formatter(FuncFormatter(number))
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18, y=0.02)
    save_figure(fig, "eda", "resources")
    plt.close(fig)


def run():
    draw(*summarize())


if __name__ == "__main__":
    run()
