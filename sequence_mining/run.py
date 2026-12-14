from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from sequence_mining.algorithms import prefixspan, spade
from utils.paths import ANALYSIS, REPORTS

OUT = REPORTS / "sequence_mining"
SUPPORTS = (0.10, 0.20, 0.30)
MAX_ITEMS = 3


def load_days():
    path = ANALYSIS / "vy/sequences.parquet"
    info = pd.read_parquet(path, columns=["final_result", "active_days"])
    column = pq.read_table(path, columns=["sequence"]).column(0).combine_chunks()
    groups = pc.list_flatten(column)
    words = pc.dictionary_encode(pc.list_flatten(groups))
    names = sorted(words.dictionary.to_pylist())
    if len(names) > 32:
        raise ValueError("Cần kiểu dữ liệu lớn hơn cho tập tài nguyên.")
    # Một bit ứng với một loại tài nguyên, các mục trong ngày không có thứ tự.
    codes = np.array([1 << names.index(x) for x in words.dictionary.to_pylist()], dtype="uint32")
    masks = np.bitwise_or.reduceat(codes[words.indices.to_numpy()], groups.offsets.to_numpy()[:-1])
    sid = pc.list_parent_indices(column).to_numpy()
    order = np.arange(len(sid)) - column.offsets.to_numpy()[sid]
    days = np.zeros((len(info), int(info.active_days.max())), dtype="uint32")
    days[sid, order] = masks
    if not np.array_equal(np.count_nonzero(days, axis=1), info.active_days):
        raise ValueError("Số ngày sau khi mã hóa không khớp.")
    return days, names, info


def describe_patterns(patterns, names, info):
    w = info.final_result.eq("Withdrawn").to_numpy()
    p = info.final_result.isin(["Pass", "Distinction"]).to_numpy()
    rows = []
    for pattern, packed in sorted(patterns.items()):
        matched = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=len(info)).astype(bool)
        label = " → ".join(" + ".join(names[i] for i in group) for group in pattern)
        sw, sp = matched[w].mean(), matched[p].mean()
        rows.append({
            "pattern": label, "items": sum(map(len, pattern)), "days": len(pattern),
            "count": matched.sum(), "support": matched.mean(),
            "count_withdrawn": matched[w].sum(), "support_withdrawn": sw,
            "count_pass_distinction": matched[p].sum(), "support_pass_distinction": sp,
            "gap_pp": (sp - sw) * 100,
        })
    return pd.DataFrame(rows)


def run():
    days, names, info = load_days()
    algos = [("PrefixSpan", prefixspan), ("SPADE", spade)]
    results, timings = [], []
    all_patterns = None
    for support in SUPPORTS:
        limit = ceil(support * len(days))
        reference = None
        for repeat in range(1, 4):
            for name, algo in (algos if repeat % 2 else algos[::-1]):
                start = perf_counter()
                found = algo(days, len(names), limit, MAX_ITEMS)
                elapsed = perf_counter() - start
                print(support, name, repeat, len(found), elapsed, flush=True)
                timings.append([support, limit, name, repeat, elapsed])
                if reference is None:
                    reference = found
                if found != reference:
                    raise ValueError("Hai lần chạy không khớp mẫu hoặc lượt học.")
        if all_patterns is None:
            all_patterns = describe_patterns(reference, names, info)
        selected = all_patterns[all_patterns["count"] >= limit]
        if len(reference) != len(selected):
            raise ValueError("Các ngưỡng support không nhất quán.")
        for name, _ in algos:
            results.append({
                "min_support": support, "min_count": limit, "algorithm": name,
                "patterns": len(reference), "mean_items": selected["items"].mean(),
                "max_items": selected["items"].max(), "mean_days": selected["days"].mean(),
                "max_days": selected["days"].max(), "matched_ids_equal": True,
                **{f"length_{i}": int((selected["items"] == i).sum()) for i in range(1, 4)},
            })
    times = pd.DataFrame(timings, columns=["min_support", "min_count", "algorithm", "run", "seconds"])
    medians = times.groupby(["min_support", "algorithm"], as_index=False).seconds.median()
    summary = pd.DataFrame(results).merge(medians, on=["min_support", "algorithm"])
    groups = info.groupby("final_result").active_days.agg(
        enrolments="size", empty=lambda x: (x == 0).sum(), median_days="median"
    ).reset_index()
    for name, frame in {"patterns": all_patterns, "benchmark": summary,
                        "timings": times, "groups": groups}.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    return summary


if __name__ == "__main__":
    run()
