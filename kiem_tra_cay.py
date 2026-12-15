
import pandas as pd
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from notebooks.ngoc.du_bao import load_early, split, SEED

x, y, keys = load_early()
train, test, chia_tap = split(x, y, keys)

X_train = x.iloc[train]
y_train = y.iloc[train]

groups = keys.iloc[train]["id_student"]

print("So mau train:", len(train))
print("So mau test:", len(test))

# Cac tham so can thu nghiem
params = {
    "max_depth": [3, 5, 8, 10],
    "min_samples_leaf": [10, 20, 50, 100],
    "class_weight": [None, "balanced"]
}

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

scoring = {
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    )
}

grid = GridSearchCV(
    DecisionTreeClassifier(random_state=SEED),
    param_grid=params,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=1,
    verbose=2,
    error_score="raise"
)

# Chi tim tham so tren tap train
grid.fit(X_train, y_train, groups=groups)

print("\nTham so tot nhat:")
print(grid.best_params_)

print("\nF1 trung binh tren validation:")
print(grid.best_score_)

results = pd.DataFrame(grid.cv_results_)

cols = [
    "param_max_depth",
    "param_min_samples_leaf",
    "param_class_weight",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_f1"
]

results = results[cols].sort_values(
    "mean_test_f1", ascending=False
)

print("\n5 cau hinh tot nhat:")
print(results.head(5).to_string(index=False))

results.to_csv(
    "reports/decision_tree_tuning.csv",
    index=False
)
