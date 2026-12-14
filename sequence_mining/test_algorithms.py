import unittest
from itertools import combinations, product

import numpy as np

from sequence_mining.algorithms import prefixspan, spade


def brute_force(days, min_count):
    # Liệt kê trực tiếp trên dữ liệu nhỏ để kiểm tra cả hai thuật toán.
    result = {}
    for length in (1, 2, 3):
        for pattern in product(range(1, 8), repeat=length):
            if sum(m.bit_count() for m in pattern) > 3:
                continue
            matches = []
            for row in days.tolist():
                ok = any(
                    all((value & mask) == mask for value, mask in zip(vals, pattern))
                    for vals in combinations(row, length)
                )
                matches.append(ok)
            if sum(matches) >= min_count:
                key = tuple(tuple(i for i in range(3) if m & (1 << i)) for m in pattern)
                result[key] = np.packbits(matches).tobytes()
    return result


class TestSequences(unittest.TestCase):
    def test_same_day_and_later_days(self):
        days = np.zeros((12, 10), dtype=np.uint32)
        days[0, :3] = [1, 3, 5]
        days[1, [0, 9]] = [2, 2]
        days[2:11] = np.random.default_rng(42).integers(1, 8, (9, 10))
        for limit in (1, 5, 11):
            expected = brute_force(days, limit)
            for algo in (prefixspan, spade):
                self.assertEqual(algo(days, 3, limit, 3), expected)
