from functools import lru_cache
from math import ceil
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from matplotlib.ticker import PercentFormatter

from utils.chung import ANALYSIS, RESULT_COLORS, set_style


def extend(pattern, item, same_day):
    if same_day:
        return pattern[:-1] + (pattern[-1] + (item,),)
    return pattern + ((item,),)


def prefixspan(days, n_items, min_count, max_items):
    # Bỏ phần đệm cuối hàng nhưng vẫn đếm cả chuỗi rỗng.
    sizes = np.count_nonzero(days, axis=1)
    end = sizes.cumsum()
    flat = days[days != 0]
    found = {}

    @lru_cache(maxsize=512)
    def positions(mask):
        loc = np.flatnonzero((flat & mask) == mask)
        return np.append(loc, len(flat))

    def grow(prefix, ids, start, last, depth):
        for same_day in ([False, True] if prefix else [False]):
            if same_day:
                # Cùng ngày thì phải xét cả những lần khớp sau.
                begin = start
                group = prefix[-1]
                last_mask = sum(1 << i for i in group)
                candidates = [i for i in frequent if i > group[-1]]
            else:
                begin = last + 1
                last_mask = 0
                candidates = frequent
            for item in candidates:
                loc = positions(last_mask | (1 << item))
                first = loc[np.searchsorted(loc, begin)]
                ok = first < end[ids]
                if np.count_nonzero(ok) < min_count:
                    continue
                matched = ids[ok]
                pattern = extend(prefix, item, same_day)
                support = np.zeros(len(days), dtype=bool)
                support[matched] = True
                found[pattern] = np.packbits(support).tobytes()
                if depth + 1 < max_items:
                    grow(pattern, matched, begin[ok], first[ok], depth + 1)

    frequent = [i for i in range(n_items) if len(positions(1 << i)) - 1 >= min_count]
    start = end - sizes
    grow((), np.arange(len(days)), start, start - 1, 0)
    positions.cache_clear()
    return found


def spade(days, n_items, min_count, max_items):
    # Mỗi hàng là một lượt học, mỗi bit là một ngày có thể kết thúc mẫu.
    found = {}
    width = days.shape[1]
    after = np.packbits(
        np.arange(width)[None, :] > np.arange(width + 1)[:, None], axis=1
    )

    def add(group, prefix, item, same_day, tids, depth):
        present = tids.any(axis=1)
        if np.count_nonzero(present) < min_count:
            return
        pattern = extend(prefix, item, same_day)
        found[pattern] = np.packbits(present).tobytes()
        if depth < max_items:
            group.append((item, same_day, tids, pattern))

    def join_class(group, depth):
        # Hai mẫu cùng tiền tố mới nối được với nhau.
        for x, same_x, tx, pattern in group:
            bits = np.unpackbits(tx, axis=1)
            first = bits.argmax(axis=1)
            first[~tx.any(axis=1)] = width
            later = after[first]
            children = []
            for y, same_y, ty, _ in group:
                if not same_y:
                    add(children, pattern, y, False, ty & later, depth + 1)
                if same_x == same_y and x < y:
                    add(children, pattern, y, True, tx & ty, depth + 1)
            if children:
                join_class(children, depth + 1)

    singles = []
    for i in range(n_items):
        tids = np.packbits((days & (1 << i)) != 0, axis=1)
        add(singles, (), i, False, tids, 1)
    join_class(singles, 1)
    return found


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


def khai_pha_chuoi():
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
    return summary, times, all_patterns, groups


def ve_so_sanh(results):
    set_style()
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
    plt.show()
    plt.close(fig)


def ve_hai_nhom(patterns):
    set_style()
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
    plt.show()
    plt.close(fig)
