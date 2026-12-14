import pandas as pd

from preprocessing.source import KEY
from utils.paths import ANALYSIS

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
