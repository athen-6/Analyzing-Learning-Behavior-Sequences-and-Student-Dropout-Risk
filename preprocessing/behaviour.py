import pandas as pd

from preprocessing.source import KEY


def read_logs(temp, module, presentation, students, sites):
    folder = temp / f"code_module={module}" / f"code_presentation={presentation}"
    logs = pd.read_parquet(folder)
    if not logs["id_student"].isin(students["id_student"]).all():
        raise ValueError(f"Không khớp lượt học trong {module} {presentation}.")
    # sites đã được giới hạn trong đúng môn và đợt mở lớp.
    by_site = sites.set_index("id_site")["activity_type"]
    logs["activity_type"] = logs["id_site"].map(by_site).astype("object")
    if logs["activity_type"].isna().any():
        raise ValueError(f"Không khớp tài nguyên trong {module} {presentation}.")
    return logs


def daily_sequences(students, logs):
    # Không có giờ truy cập nên các loại tài nguyên cùng ngày là một tập.
    daily = logs.groupby(["id_student", "date"], sort=True).agg(
        sequence=("activity_type", lambda items: sorted(set(items))),
        daily_clicks=("sum_click", "sum"),
        log_rows=("sum_click", "size"),
    ).reset_index()
    by_student = daily.groupby("id_student", sort=False)
    values = by_student[["date", "sequence", "daily_clicks"]].agg(list)
    result = students[KEY + ["final_result"]].copy()
    for col in values:
        result[col] = [values[col].get(sid, []) for sid in result["id_student"]]
    result = result.rename(columns={"date": "days"})
    result["active_days"] = result["days"].str.len()
    result["total_clicks"] = result["daily_clicks"].map(sum)

    daily["week"] = daily["date"] // 7 + 1
    weekly = daily.groupby(["id_student", "week"], as_index=False).agg(
        clicks=("daily_clicks", "sum"),
        active_days=("date", "size"),
        log_rows=("log_rows", "sum"),
    )
    weekly = weekly.merge(students[KEY], on="id_student", validate="m:1", how="left")
    return result, weekly[KEY + ["week", "clicks", "active_days", "log_rows"]]


def transactions(students, logs, submitted):
    resources = logs.groupby("id_student")["activity_type"].agg(set)
    tests = submitted.groupby("id_student")["assessment_type"].agg(set)
    result = students[KEY + ["final_result"]].copy()
    baskets = []
    for sid, label in zip(result["id_student"], result["final_result"]):
        vle_items = [f"vle={name}" for name in sorted(resources.get(sid, set()))]
        test_items = [f"submit={name}" for name in sorted(tests.get(sid, set()))]
        items = (vle_items or ["no_vle"]) + (test_items or ["no_submission"])
        baskets.append(items + [f"result={label}"])
    result["items"] = baskets
    return result


def features_4w(students, logs, submitted):
    # Chặn mốc thời gian tại đầu hàm để không dùng lượt nhấp hoặc bài nộp sau ngày 27.
    early = logs[logs["date"].between(0, 27)]
    early_sub = submitted[submitted["date_submitted"].between(0, 27)]
    x = students[KEY].set_index("id_student")
    grouped = early.groupby("id_student")
    x["clicks_4w"] = grouped["sum_click"].sum()
    x["days_4w"] = grouped["date"].nunique()
    x["sites_4w"] = grouped["id_site"].nunique()
    x["types_4w"] = grouped["activity_type"].nunique()
    for week in range(1, 5):
        start = (week - 1) * 7
        part = early[early["date"].between(start, start + 6)].groupby("id_student")
        x[f"clicks_w{week}"] = part["sum_click"].sum()
        x[f"days_w{week}"] = part["date"].nunique()
    x["submissions_4w"] = early_sub.groupby("id_student")["id_assessment"].nunique()
    x["submission_days_4w"] = early_sub.groupby("id_student")["date_submitted"].nunique()

    # Chỉ điền 0 cho biến đếm khi không có sự kiện trong cửa sổ.
    x = x.reset_index()
    features = [col for col in x if col not in KEY]
    x[features] = x[features].fillna(0).astype("int64")
    return x[KEY + features], early, early_sub
