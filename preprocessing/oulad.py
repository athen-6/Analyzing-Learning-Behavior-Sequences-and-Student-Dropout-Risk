import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from utils.chung import COURSE, CSV_FILES, KEY, RAW

READ = {"keep_default_na": False, "na_values": ["?", ""]}


def fingerprints():
    hashes = {}
    for name in CSV_FILES:
        with (RAW / name).open("rb") as file:
            hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def read_sources(temp: Path):
    tables = {}
    sizes, missing = [], []
    for name in CSV_FILES:
        if name == "studentVle.csv":
            continue
        table = pd.read_csv(RAW / name, **READ, dtype_backend="numpy_nullable")
        tables[name[:-4]] = table
        sizes.append((name, len(table), len(table.columns), (RAW / name).stat().st_size))
        missing.extend((name, col, count) for col, count in table.isna().sum().items())

    # Chia nhật ký theo lớp trên ổ tạm để không phải nạp toàn bộ vào RAM.
    rows = clicks = 0
    nulls = None
    temp.mkdir(parents=True, exist_ok=True)
    for chunk_id, part in enumerate(
        pd.read_csv(RAW / "studentVle.csv", chunksize=150_000, **READ)
    ):
        rows += len(part)
        clicks += int(part["sum_click"].sum())
        counts = part.isna().sum()
        nulls = counts if nulls is None else nulls + counts
        if counts.any():
            raise ValueError("Nhật ký VLE có ô khuyết. Cần kiểm tra trước khi gộp.")
        # Mỗi khối cần tên tệp riêng để lần ghi sau không ghi đè khối trước.
        table = pa.Table.from_pandas(part, preserve_index=False)
        partition_schema = pa.schema([table.schema.field(name) for name in COURSE])
        partitioning = ds.partitioning(partition_schema, flavor="hive")
        ds.write_dataset(
            table,
            base_dir=temp,
            format="parquet",
            partitioning=partitioning,
            basename_template=f"chunk-{chunk_id:06d}-{{i}}.parquet",
            existing_data_behavior="overwrite_or_ignore",
            file_options=ds.ParquetFileFormat().make_write_options(compression="zstd"),
        )

    sizes.append(("studentVle.csv", rows, len(nulls), (RAW / "studentVle.csv").stat().st_size))
    missing.extend(("studentVle.csv", col, count) for col, count in nulls.items())
    sources = pd.DataFrame(sizes, columns=["file", "rows", "columns", "bytes"])
    nulls = pd.DataFrame(missing, columns=["file", "column", "missing"])
    return tables, sources, nulls, rows, clicks


def join_sources(tables):
    info = tables["studentInfo"]
    reg = tables["studentRegistration"]
    courses = tables["courses"]
    sites = tables["vle"]
    tests = tables["assessments"].rename(columns={"date": "due_date"})
    for frame, key in [(info, KEY), (reg, KEY), (courses, COURSE),
                       (sites, COURSE + ["id_site"]), (tests, ["id_assessment"])]:
        if frame[key].isna().any().any() or frame.duplicated(key).any():
            raise ValueError(f"Khóa thiếu hoặc bị trùng: {key}")

    students = info.merge(reg, on=KEY, how="outer", validate="1:1", indicator=True)
    if not students["_merge"].eq("both").all():
        raise ValueError("Danh sách đăng ký và thông tin sinh viên không khớp.")
    students = students.drop(columns="_merge").merge(
        courses, on=COURSE, how="left", validate="m:1"
    )
    if students["module_presentation_length"].isna().any():
        raise ValueError("Có lượt học không khớp bảng courses.")

    submissions = tables["studentAssessment"].merge(
        tests, how="left", on="id_assessment", validate="m:1"
    )
    keys = pd.MultiIndex.from_frame(students[KEY])
    if not pd.MultiIndex.from_frame(submissions[KEY]).isin(keys).all():
        raise ValueError("Có bài nộp không khớp lượt học hoặc bài đánh giá.")
    if submissions[["date_submitted", "is_banked", "assessment_type"]].isna().any().any():
        raise ValueError("Cần kiểm tra lại thông tin bài nộp.")
    return students, submissions


def read_logs(temp, module, presentation, students, sites):
    folder = temp / f"code_module={module}" / f"code_presentation={presentation}"
    logs = pd.read_parquet(folder)
    if not logs["id_student"].isin(students["id_student"]).all():
        raise ValueError(f"Không khớp lượt học trong {module} {presentation}.")
    # Chỉ tra id_site trong lớp đang xét.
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
    # Tuần đầu bắt đầu ở ngày 0, tuần 4 kết thúc ở ngày 27.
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


def make_cohort(students):
    result = students[KEY + ["final_result"]].copy()
    reg = students["date_registration"]
    left = students["date_unregistration"]
    withdrawn = students["final_result"].eq("Withdrawn")
    if withdrawn.isna().any():
        raise ValueError("Chưa có nhãn cho một số lượt học.")

    # Nếu vướng nhiều điều kiện thì lấy lý do đầu tiên khi đếm.
    flags = {
        "withdrawn_no_date": withdrawn & left.isna(),
        "date_label_conflict": ~withdrawn & left.notna(),
        "unknown_registration": reg.isna(),
        "late_registration": reg.ge(28).fillna(False),
        "left_before_day28": left.lt(28).fillna(False),
    }
    for name, mask in flags.items():
        result[name] = mask.astype(bool)
    result["status"] = np.select(
        [result[name] for name in flags], list(flags), default="eligible"
    )
    result["eligible"] = result["status"].eq("eligible")
    result["withdrawn"] = withdrawn.astype("int8")
    return result
