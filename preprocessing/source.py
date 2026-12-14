import hashlib
from pathlib import Path

import pandas as pd

from utils.paths import CSV_FILES, RAW

COURSE = ["code_module", "code_presentation"]
KEY = COURSE + ["id_student"]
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
    for part in pd.read_csv(RAW / "studentVle.csv", chunksize=150_000, **READ):
        rows += len(part)
        clicks += int(part["sum_click"].sum())
        counts = part.isna().sum()
        nulls = counts if nulls is None else nulls + counts
        if counts.any():
            raise ValueError("Nhật ký VLE có ô khuyết. Cần kiểm tra trước khi gộp.")
        part.to_parquet(temp, partition_cols=COURSE, index=False, compression="zstd")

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
