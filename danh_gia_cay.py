import joblib
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from notebooks.ngoc.du_bao import load_early, split, SEED

x, y, keys = load_early()
train, test, chia_tap = split(x, y, keys)

X_train = x.iloc[train]
y_train = y.iloc[train]

X_test = x.iloc[test]
y_test = y.iloc[test]

models = {
    "Decision Tree ban dau": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=50,
        random_state=SEED
    ),

    "Decision Tree cai tien": DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=SEED
    ),

    "Gaussian Naive Bayes": GaussianNB()
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    
    folder = Path("data/analysis/ngoc")
    folder.mkdir(parents=True, exist_ok=True)

    if name == "Decision Tree cai tien":
        joblib.dump(model, folder / "tree_balanced.joblib")

    elif name == "Gaussian Naive Bayes":
        joblib.dump(model, folder / "nb.joblib")

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, pred
        ),
        "precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "f1": f1_score(
            y_test, pred, zero_division=0
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    })

    print("\n", name)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, pred, labels=[0, 1]))

df = pd.DataFrame(results)

print("\n--- KET QUA TREN TAP TEST ---")
print(df.round(4).to_string(index=False))

df.to_csv(
    "reports/decision_tree_comparison.csv",
    index=False
)

print("\nDa luu ket qua.")
