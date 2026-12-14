from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from utils.chung import ANALYSIS, KEY, set_style


FOLDER = ANALYSIS / "ngoc"
SEED = 42


def load_early():
    features = pd.read_parquet(FOLDER / "features_4w.parquet")
    labels = pd.read_parquet(FOLDER / "cohort_4w.parquet")
    data = features.merge(labels[KEY + ["eligible", "withdrawn"]], on=KEY,
                          how="outer", validate="1:1", indicator=True)
    if not data["_merge"].eq("both").all():
        raise ValueError("Bảng đặc trưng và bảng nhãn không khớp.")
    data = data.loc[data.eligible].reset_index(drop=True)
    cols = [c for c in features if c not in KEY]
    x = data[cols]
    if len(cols) != 14 or x.isna().any().any() or (x < 0).any().any():
        raise ValueError("Cần kiểm tra lại 14 biến đếm.")
    return x, data["withdrawn"], data[KEY]


def split(x, y, keys):
    # Một người có thể học nhiều môn nên chia theo mã sinh viên.
    groups = keys["id_student"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train, test = next(splitter.split(x, y, groups))
    if set(groups.iloc[train]) & set(groups.iloc[test]):
        raise ValueError("Sinh viên xuất hiện ở cả hai tập.")
    if len(train) + len(test) != len(x):
        raise ValueError("Thiếu lượt học khi chia dữ liệu.")
    details = []
    for name, idx in [("train", train), ("test", test)]:
        details.append({"split": name, "rows": len(idx), "students": groups.iloc[idx].nunique(),
                        "withdrawn": y.iloc[idx].sum(), "rate": y.iloc[idx].mean()})
    return train, test, pd.DataFrame(details)


def phan_lop(luu_mo_hinh=False):
    x, y, keys = load_early()
    train, test, chia_tap = split(x, y, keys)
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=SEED),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    results = []
    for name, model in models.items():
        start = perf_counter()
        model.fit(x.iloc[train], y.iloc[train])
        seconds = perf_counter() - start
        truth = y.iloc[test]
        pred = model.predict(x.iloc[test])
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        assert tp + fn == truth.sum() and tn + fp + fn + tp == len(test)
        results.append({
            "model": name, "precision": precision_score(truth, pred, zero_division=0),
            "recall": recall_score(truth, pred), "f1": f1_score(truth, pred),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "train_seconds": seconds,
        })
        if luu_mo_hinh:
            file = "tree.joblib" if name == "Decision Tree" else "nb.joblib"
            joblib.dump(model, FOLDER / file)
    return chia_tap, pd.DataFrame(results)


def ve_phan_lop(results):
    set_style()
    labels = ["Không bỏ học", "Bỏ học"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    for ax, row in zip(axes, results.itertuples()):
        cm = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                    vmin=0, vmax=results[["tn", "fp", "fn", "tp"]].to_numpy().max(),
                    ax=ax, annot_kws={"fontsize": 15}, xticklabels=labels, yticklabels=labels)
        ax.set_title(row.model, pad=12)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thực tế")
        ax.tick_params(axis="y", labelrotation=0)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.3), layout="constrained")
    x = np.arange(3)
    for j, row in enumerate(results.itertuples()):
        values = [row.precision, row.recall, row.f1]
        bars = ax.bar(x + (j - 0.5) * 0.36, values, width=0.36, label=row.model)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in values], padding=3, fontsize=10)
    ax.set_xticks(x, ["Precision", "Recall", "F1"])
    ax.set_ylim(0, 0.65)
    ax.set_title("Nhận diện lớp Withdrawn ở ngưỡng mặc định", loc="left", pad=10)
    ax.legend(frameon=False, fontsize=10, ncol=2)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Decision Tree không dự đoán dương tính. Precision được quy ước bằng 0.", labelpad=12)
    plt.show()
    plt.close(fig)


def phan_cum():
    x, y, _ = load_early()
    # Lượt nhấp chênh nhau nhiều nên lấy log(1 + x) trước khi chuẩn hóa.
    z = StandardScaler().fit_transform(np.log1p(x))
    rows = []
    best_score = -np.inf
    with threadpool_limits(limits=1), config_context(working_memory=96):
        for k in range(2, 9):
            start = perf_counter()
            model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
            labels = model.fit_predict(z)
            fit_seconds = perf_counter() - start
            score = silhouette_score(z, labels, metric="euclidean")
            rows.append({"k": k, "inertia": model.inertia_, "silhouette": score,
                         "fit_seconds": fit_seconds, "total_seconds": perf_counter() - start})
            if score > best_score:
                best_score, best_k, chosen = score, k, labels.copy()
    scores = pd.DataFrame(rows)
    scores["selected"] = scores.k.eq(best_k)

    # Đánh số cụm theo trung vị lượt nhấp, từ thấp đến cao.
    order = x.groupby(chosen)["clicks_4w"].median().sort_values().index
    cluster = pd.Series(chosen).map({v: i for i, v in enumerate(order, 1)})
    profile = y.groupby(cluster).agg(rows="size", withdrawn="sum", rate="mean")
    profile.index.name = "cluster"
    for col in ["clicks_4w", "days_4w", "sites_4w", "types_4w", "submissions_4w"]:
        profile[f"median_{col}"] = x.groupby(cluster)[col].median()
    assert profile.rows.sum() == len(x) and profile.withdrawn.sum() == y.sum()
    means = x.groupby(cluster.rename("cluster")).mean()
    return scores, profile.reset_index(), means.reset_index()


def ve_phan_cum(scores, profile):
    set_style()
    best = scores[scores.selected]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, key, title in zip(axes, ["inertia", "silhouette"],
                              ["Tổng bình phương khoảng cách trong cụm", "Silhouette trên toàn bộ lượt học"]):
        ax.plot(scores.k, scores[key], marker="o", linewidth=2)
        ax.scatter(best.k, best[key], s=95, color="#C34928", zorder=3,
                   label=f"k được chọn = {int(best.k.iloc[0])}")
        ax.set_xticks(scores.k)
        ax.set_xlabel("Số cụm k")
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.grid(axis="x", visible=False)
        ax.legend(frameon=False)
        ax.margins(y=0.15)
    plt.show()
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
    labels = [f"Cụm {k}\n(n = {n})" for k, n in zip(profile.cluster, profile.rows)]
    bars = ax.bar(labels, profile.rate, width=0.55, color="#365DA8")
    ax.bar_label(bars, labels=[f"{v:.2%}" for v in profile.rate],
                 label_type="center", color="white", fontweight="bold")
    base = profile.withdrawn.sum() / profile.rows.sum()
    ax.axhline(base, linestyle="--", color="#C34928", label=f"Chung {base:.2%}")
    ax.set_title("Tỷ lệ bỏ học trong từng cụm hành vi", loc="left", pad=10)
    ax.set_xlabel("Cụm xếp theo trung vị số lượt nhấp từ thấp đến cao")
    ax.set_ylim(0, max(profile.rate) * 1.35)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    plt.show()
    plt.close(fig)
