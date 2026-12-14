from functools import lru_cache

import numpy as np


def extend(pattern, item, same_day):
    if same_day:
        return pattern[:-1] + (pattern[-1] + (item,),)
    return pattern + ((item,),)


def prefixspan(days, n_items, min_count, max_items):
    # Một vị trí chiếu cho mỗi lượt học. Loại ngày đệm, vẫn giữ lượt học rỗng.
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
                # Thử cả các lần xuất hiện sau của tập cuối, không chỉ ngày khớp đầu tiên.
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
        # Nối các mẫu có chung tiền tố. Nối theo thời gian chỉ lấy ngày sau ngày khớp.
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
