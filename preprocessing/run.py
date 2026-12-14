import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from preprocessing.behaviour import daily_sequences, features_4w, read_logs, transactions
from preprocessing.cohort import make_cohort
from preprocessing.source import COURSE, KEY, fingerprints, join_sources, read_sources
from utils.paths import ROOT

SEQ = "data/analysis/vy/sequences.parquet"
FULL = "data/analysis/thu/transactions_full.parquet"
EARLY = "data/analysis/thu/transactions_4w.parquet"
FEATURES = "data/analysis/ngoc/features_4w.parquet"
COHORT = "data/analysis/ngoc/cohort_4w.parquet"
WEEKLY = "data/clean/weekly_activity.parquet"
AUDIT = "reports/preprocessing"


def write_parts(folder, frames, writers, stack):
    for name, frame in frames.items():
        table = pa.Table.from_pandas(frame, preserve_index=False)
        if name not in writers:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
            writers[name] = stack.enter_context(writer)
        writers[name].write_table(table)


def process_classes(temp, output, students, sites, submissions):
    records, writers, activity = [], {}, []
    classes = students.groupby(COURSE, sort=True)
    materials = sites.groupby(COURSE)
    # Bài được bảo lưu không phải lần nộp mới trong đợt này.
    real = submissions[submissions["is_banked"].eq(0)].groupby(COURSE)
    with ExitStack() as stack:
        for (module, term), group in classes:
            print(f"Đang xử lý {module} {term}", flush=True)
            subset = materials.get_group((module, term))
            logs = read_logs(temp, module, term, group, subset)
            tests = real.get_group((module, term))
            seq, weekly = daily_sequences(group, logs)
            x, first, first_tests = features_4w(group, logs, tests)
            full = transactions(group, logs, tests)
            early = transactions(group, first, first_tests)
            frames = {SEQ: seq, WEEKLY: weekly, FEATURES: x, FULL: full, EARLY: early}
            write_parts(output, frames, writers, stack)

            by_type = logs.groupby("activity_type", as_index=False).agg(
                log_rows=("sum_click", "size"), clicks=("sum_click", "sum"),
                students=("id_student", "nunique"),
            )
            by_type["code_module"], by_type["code_presentation"] = module, term
            activity.append(by_type)
            records.append({
                "code_module": module, "code_presentation": term,
                "enrolments": len(group), "no_vle": int(seq["active_days"].eq(0).sum()),
                "log_rows": len(logs), "clicks": logs["sum_click"].sum(),
                "repeated_rows": logs.duplicated().sum(),
                "before_start": logs["date"].lt(0).sum(),
                "first_day": logs["date"].min(), "last_day": logs["date"].max(),
                "rows_4w": len(first), "clicks_4w": first["sum_click"].sum(),
                "no_vle_4w": int(x["days_4w"].eq(0).sum()),
                "actual_submissions_4w": len(first_tests),
            })
    totals = pd.concat(activity, ignore_index=True)
    totals.to_parquet(output / "data/clean/activity_totals.parquet", index=False, compression="zstd")
    return pd.DataFrame(records)


def validate(folder, students, rows, clicks, stats, cohort):
    checks = []

    def compare(name, expected, actual):
        checks.append((name, int(expected), int(actual), bool(expected == actual)))
        if expected != actual:
            raise ValueError(f"{name}: cần {expected}, nhận {actual}")

    reference = students.set_index(KEY)["final_result"].sort_index()
    for name in (SEQ, FULL, EARLY, FEATURES, COHORT):
        cols = KEY if name == FEATURES else KEY + ["final_result"]
        table = pd.read_parquet(folder / name, columns=cols).set_index(KEY).sort_index()
        compare(name + " | rows", len(reference), len(table))
        compare(name + " | keys", True, table.index.equals(reference.index))
        if name != FEATURES:
            compare(name + " | labels", True, table["final_result"].equals(reference))

    weekly = pd.read_parquet(folder / WEEKLY)
    compare("VLE rows", rows, stats["log_rows"].sum())
    compare("weekly rows before grouping", rows, weekly["log_rows"].sum())
    compare("VLE clicks", clicks, stats["clicks"].sum())
    compare("weekly clicks", clicks, weekly["clicks"].sum())
    seq = pd.read_parquet(folder / SEQ, columns=["total_clicks", "active_days"])
    compare("sequence clicks", clicks, seq["total_clicks"].sum())
    compare("sequence days", weekly["active_days"].sum(), seq["active_days"].sum())
    x = pd.read_parquet(folder / FEATURES)
    compare("clicks days 0-27", stats["clicks_4w"].sum(), x["clicks_4w"].sum())
    for var in ("clicks", "days"):
        parts = x[[f"{var}_w{week}" for week in range(1, 5)]].sum(axis=1)
        compare(var + " | week mismatches", 0, parts.ne(x[f"{var}_4w"]).sum())
    compare("feature nulls", 0, x.isna().sum().sum())
    compare("invalid features", 0, len(set(x) & (set(cohort) - set(KEY))))
    compare("unresolved eligible", 0, (cohort["eligible"] & (
        cohort["withdrawn_no_date"] | cohort["date_label_conflict"]
    )).sum())
    for name in (FULL, EARLY):
        transactions_df = pd.read_parquet(folder / name)
        invalid = sum(
            len(set(items)) != len(items)
            or [i for i in items if i.startswith("result=")] != [f"result={label}"]
            for items, label in zip(transactions_df["items"], transactions_df["final_result"])
        )
        compare(name + " | invalid baskets", 0, invalid)
    return pd.DataFrame(checks, columns=["check", "expected", "actual", "passed"])


def publish(output):
    paths = [path for path in output.rglob("*") if path.is_file()]
    size = sum(path.stat().st_size for path in paths)
    if shutil.disk_usage(ROOT).free < size + 50 * 1024**2:
        raise OSError(f"Không đủ chỗ an toàn để lưu {size} byte vào thư mục dự án.")
    for path in paths:
        dest = ROOT / path.relative_to(output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copyfile(path, copy)
        copy.replace(dest)
    print(f"Đã lưu {len(paths)} tệp, tổng cộng {size} byte.")


def run():
    start = perf_counter()
    temp_dir = Path(sys.prefix) / "temp"
    with TemporaryDirectory(prefix="oulad-", dir=temp_dir if temp_dir.is_dir() else None) as work:
        temp = Path(work) / "logs"
        output = Path(work) / "output"
        audit = output / AUDIT
        audit.mkdir(parents=True)
        clean = output / "data/clean"
        clean.mkdir(parents=True)
        before = fingerprints()
        tables, sources, missing, rows, clicks = read_sources(temp)
        students, submissions = join_sources(tables)
        cohort = make_cohort(students)
        for name, frame in {
            "enrolments": students, "submissions": submissions,
            "assessments": tables["assessments"], "resources": tables["vle"],
        }.items():
            frame.to_parquet(clean / f"{name}.parquet", index=False, compression="zstd")
        stats = process_classes(temp, output, students, tables["vle"], submissions)
        cohort.to_parquet(output / COHORT, index=False, compression="zstd")
        checks = validate(output, students, rows, clicks, stats, cohort)
        if fingerprints() != before:
            raise ValueError("Tệp gốc thay đổi trong lúc chạy. Chưa xuất kết quả.")
        sources["sha256"] = sources["file"].map(before)
        status = cohort.groupby("status", as_index=False).size().rename(columns={"size": "rows"})
        for name, frame in {
            "sources": sources, "missing": missing, "classes": stats,
            "cohort": status, "checks": checks,
        }.items():
            frame.to_csv(audit / f"{name}.csv", index=False, encoding="utf-8-sig")
        publish(output)
        print(status.to_string(index=False))
        print(f"Đạt {len(checks)} kiểm tra. Thời gian chạy {perf_counter() - start} giây.")


if __name__ == "__main__":
    run()
