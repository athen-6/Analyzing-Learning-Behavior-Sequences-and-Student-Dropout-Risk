from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from utils.chung import ANALYSIS, CLEAN, KEY, RESULT_COLORS, set_style


def number(x, pos=None):
    return f"{x:,.0f}".replace(",", ".")


def thong_ke():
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
    assert labels["count"].sum() == len(students)
    for col in ("clicks", "log_rows"):
        assert resources[col].sum() == weekly[col].sum()
    return labels, weekly, resources


def ve_eda(labels, weekly, resources):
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
    plt.show()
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
    plt.show()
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
    plt.show()
    plt.close(fig)


SUPPORTS = (0.02, 0.05, 0.10)
CONFIDENCE = 0.30
TARGET = "result=Withdrawn"


def encode(frame):
    encoder = TransactionEncoder()
    data = encoder.fit_transform(frame["items"].tolist())
    return pd.DataFrame(data, columns=encoder.columns_)


def text(items):
    return " & ".join(sorted(items))


def rule_table(frequent, n):
    result = association_rules(frequent, num_itemsets=n, metric="confidence", min_threshold=CONFIDENCE)
    rules = result[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
    rules["left"] = rules.pop("antecedents").map(text)
    rules["right"] = rules.pop("consequents").map(text)
    return rules.sort_values(["left", "right"]).reset_index(drop=True)


def check_rules(rules, data, eligible):
    # Đếm lại cùng một luật với những người còn học đến ngày 28.
    result = []
    for rule in rules.itertuples():
        match = data[rule.left.split(" & ")].all(axis=1).to_numpy()
        label = data[TARGET].to_numpy()
        row = {"left": rule.left, "right": rule.right}
        for prefix, selected in [("", np.ones(len(match), dtype=bool)), ("eligible_", eligible)]:
            n = int(selected.sum())
            count = int((match & selected).sum())
            both = int((match & label & selected).sum())
            base = label[selected].mean()
            confidence = both / count if count else np.nan
            for field, value in {
                "n": n, "antecedent_count": count, "joint_count": both, "base_rate": base,
                "support": both / n, "confidence": confidence, "lift": confidence / base,
            }.items():
                row[prefix + field] = value
        for field in ("support", "confidence", "lift"):
            if not np.isclose(row[field], getattr(rule, field), rtol=1e-12, atol=1e-14):
                raise ValueError(f"Sai chỉ số {field}")
        result.append(row)
    return pd.DataFrame(result).sort_values(["lift", "support"], ascending=False)


def khai_pha_luat():
    bang_luat = {}
    timings, summary = [], []
    cohort = pd.read_parquet(ANALYSIS / "ngoc/cohort_4w.parquet", columns=KEY + ["eligible"])
    for scope in ("4w", "full"):
        frame = pd.read_parquet(ANALYSIS / f"thu/transactions_{scope}.parquet")
        frame = frame.merge(cohort, on=KEY, validate="1:1", how="left")
        if frame.eligible.isna().any():
            raise ValueError("Thiếu cờ xác định nhóm dự báo.")
        data = encode(frame)
        for support in SUPPORTS:
            baseline = None
            algorithms = [("Apriori", apriori), ("FP-Growth", fpgrowth)]
            for repeat in range(1, 4):
                for name, algorithm in (algorithms if repeat % 2 else algorithms[::-1]):
                    options = {"low_memory": True} if name == "Apriori" else {}
                    start = perf_counter()
                    freq = algorithm(data, min_support=support, use_colnames=True, max_len=4, **options)
                    mined = perf_counter() - start
                    rules = rule_table(freq, len(data))
                    elapsed = perf_counter() - start
                    timings.append([scope, support, name, repeat, mined, elapsed])
                    freq["items"] = freq.itemsets.map(text)
                    sets = freq[["items", "support"]].sort_values("items").reset_index(drop=True)
                    if baseline is None:
                        baseline = sets, rules
                    pd.testing.assert_frame_equal(baseline[0], sets, rtol=1e-12, atol=1e-14)
                    pd.testing.assert_frame_equal(baseline[1], rules, rtol=1e-12, atol=1e-14)

            target = rules[(rules.right == TARGET) & ~rules.left.str.contains("result=", regex=False)]
            for name, _ in algorithms:
                summary.append({
                    "scope": scope, "min_support": support, "min_confidence": CONFIDENCE,
                    "algorithm": name, "transactions": len(data), "frequent_sets": len(sets),
                    "rules": len(rules), "withdrawn_rules": len(target), "equal_results": True,
                })
            if support == min(SUPPORTS):
                target = check_rules(target, data, frame.eligible.to_numpy(dtype=bool))
                bang_luat[scope] = {"tap": sets, "luat": rules, "bo_hoc": target}
    keys = ["scope", "min_support", "algorithm"]
    times = pd.DataFrame(timings, columns=keys + ["run", "mining_seconds", "total_seconds"])
    medians = times.groupby(keys, as_index=False)[["mining_seconds", "total_seconds"]].median()
    comparison = pd.DataFrame(summary).merge(medians, on=keys)
    return comparison, times, bang_luat


def ve_thoi_gian(df):
    set_style()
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
    plt.show()
    plt.close(fig)


def ve_luat(luat):
    set_style()
    top = luat.nlargest(6, "lift")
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
    plt.show()
    plt.close(fig)
