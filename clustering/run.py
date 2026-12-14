from time import perf_counter

import numpy as np
import pandas as pd
from sklearn import config_context
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from utils.early import FOLDER, SEED, load_early
from utils.paths import REPORTS

OUT = REPORTS / "clustering"


def run():
    x, y, keys = load_early()
    # Giữ cả số 0 và các giá trị lớn, giảm ảnh hưởng của thang đo lượt nhấp.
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
            print(k, model.inertia_, score, flush=True)
            if score > best_score:
                best_score, best_k, chosen = score, k, labels.copy()
    scores = pd.DataFrame(rows)
    scores["selected"] = scores.k.eq(best_k)
    scores.to_csv(OUT / "scores.csv", index=False)

    # Đặt số cụm theo trung vị lượt nhấp tăng dần, sau đó mới đối chiếu nhãn.
    order = x.groupby(chosen)["clicks_4w"].median().sort_values().index
    cluster = pd.Series(chosen).map({v: i for i, v in enumerate(order, 1)})
    keys.assign(cluster=cluster).to_parquet(FOLDER / "clusters.parquet", index=False, compression="zstd")
    profile = y.groupby(cluster).agg(rows="size", withdrawn="sum", rate="mean")
    profile.index.name = "cluster"
    for col in ["clicks_4w", "days_4w", "sites_4w", "types_4w", "submissions_4w"]:
        profile[f"median_{col}"] = x.groupby(cluster)[col].median()
    assert profile.rows.sum() == len(x) and profile.withdrawn.sum() == y.sum()
    profile.to_csv(OUT / "profiles.csv")
    x.groupby(cluster.rename("cluster")).mean().to_csv(OUT / "feature_means.csv")
    print(profile.to_string())
    return scores, profile


if __name__ == "__main__":
    run()
