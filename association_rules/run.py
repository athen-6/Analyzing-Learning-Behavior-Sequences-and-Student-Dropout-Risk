from time import perf_counter

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from preprocessing.source import KEY
from utils.paths import ANALYSIS, REPORTS

OUT = REPORTS / "association_rules"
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
    # Kiểm tra tử số và mẫu số trực tiếp từ giao dịch, kể cả trên nhóm còn học.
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


def run():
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
                    print(scope, support, name, repeat, len(freq), len(rules), elapsed, flush=True)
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
                for part, table in (("sets", sets), ("rules", rules), ("withdrawn", target)):
                    table.to_csv(OUT / f"{part}_{scope}.csv", index=False, encoding="utf-8-sig")
    keys = ["scope", "min_support", "algorithm"]
    times = pd.DataFrame(timings, columns=keys + ["run", "mining_seconds", "total_seconds"])
    medians = times.groupby(keys, as_index=False)[["mining_seconds", "total_seconds"]].median()
    comparison = pd.DataFrame(summary).merge(medians, on=keys)
    times.to_csv(OUT / "timings.csv", index=False)
    comparison.to_csv(OUT / "benchmark.csv", index=False)
    return comparison


if __name__ == "__main__":
    run()
