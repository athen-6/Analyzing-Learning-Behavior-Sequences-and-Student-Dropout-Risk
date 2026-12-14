import numpy as np

from preprocessing.source import KEY


def make_cohort(students):
    result = students[KEY + ["final_result"]].copy()
    reg = students["date_registration"]
    left = students["date_unregistration"]
    withdrawn = students["final_result"].eq("Withdrawn")
    if withdrawn.isna().any():
        raise ValueError("Chưa có nhãn cho một số lượt học.")

    # Các cờ có thể trùng nhau. status chỉ ghi lý do ưu tiên để đếm mỗi lượt một lần.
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
