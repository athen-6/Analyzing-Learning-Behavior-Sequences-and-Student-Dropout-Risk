from time import perf_counter

import joblib
import pandas as pd
from sklearn.metrics import (
    confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from utils.early import FOLDER, SEED, load_early
from utils.paths import REPORTS

OUT = REPORTS / "classification"


def split(x, y, keys):
    # Chỉ lấy lần chia đầu đã định trước, giữ mọi lượt học của mỗi người cùng phía.
    groups = keys["id_student"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(x, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Sinh viên xuất hiện ở cả hai tập.")
    if len(train) + len(test) != len(x):
        raise ValueError("Thiếu lượt học khi chia dữ liệu.")
    details = []
    partition = keys.copy()
    partition["split"] = "train"
    partition.loc[test, "split"] = "test"
    partition.to_parquet(FOLDER / "split.parquet", index=False, compression="zstd")
    for name, idx in [("train", train), ("test", test)]:
        details.append({"split": name, "rows": len(idx), "students": groups.iloc[idx].nunique(),
                        "withdrawn": y.iloc[idx].sum(), "rate": y.iloc[idx].mean()})
    pd.DataFrame(details).to_csv(OUT / "split.csv", index=False)
    return train, test


def run():
    x, y, keys = load_early()
    train, test = split(x, y, keys)
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    results = []
    predictions = keys.iloc[test].copy()
    predictions["withdrawn"] = y.iloc[test]
    for name, model in models.items():
        start = perf_counter()
        model.fit(x.iloc[train], y.iloc[train])
        seconds = perf_counter() - start
        truth = y.iloc[test]
        pred = model.predict(x.iloc[test])
        prob = model.predict_proba(x.iloc[test])[:, 1]
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        assert tp + fn == truth.sum() and tn + fp + fn + tp == len(test)
        results.append({
            "model": name, "precision": precision_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred), "f1": f1_score(truth, pred),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "train_seconds": seconds,
        })
        code = "tree" if name == "Decision Tree" else "nb"
        predictions[f"{code}_pred"] = pred
        predictions[f"{code}_score"] = prob
        joblib.dump(model, FOLDER / f"{code}.joblib")
    predictions.to_parquet(FOLDER / "predictions.parquet", index=False, compression="zstd")
    metrics = pd.DataFrame(results)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(pd.read_csv(OUT / "split.csv").to_string(index=False))
    print(metrics.to_string(index=False))
    return metrics


if __name__ == "__main__":
    run()
