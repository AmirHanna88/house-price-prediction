"""تحميل بيانات Ames Housing وتنظيفها قبل الـ modeling."""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "SalePrice"
DROP_COLUMNS = ["Order", "PID"]
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "ames_housing.csv"

# عمود MS SubClass متخزن كود رقمي لكنه فعليًا categorical
AS_CATEGORICAL = ["MS SubClass"]


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """تنظيف: حذف أعمدة مش مفيدة، تحويل MS SubClass لـ categorical، ومعالجة الـ outliers."""
    df = df.copy()
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    for col in AS_CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # قاعدة موثقة: البيوت اللي مساحتها أكبر من 4000 قدم مش ممثلة كفاية وبتشوه الانحدار
    before = len(df)
    df = df[df["Gr Liv Area"] <= 4000].reset_index(drop=True)
    df.attrs["dropped_large_houses"] = before - len(df)

    return df


def get_xy(path: str | Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = clean(load_raw(path))
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def to_log_target(y: pd.Series) -> np.ndarray:
    """السعر بيتوزع skewed لليمين، فالـ log بيخلي الموديل الخطي يشتغل أحسن."""
    return np.log1p(y.to_numpy())
