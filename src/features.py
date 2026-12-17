"""تجهيز features للـ regression: imputation، one-hot، و polynomial للـ numeric."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


def split_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, polynomial: bool = False, degree: int = 2) -> ColumnTransformer:
    """الـ numeric بيتعملها scaling (و optional polynomial)، والـ categorical بتتعمل one-hot."""
    numeric, categorical = split_column_types(X)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if polynomial:
        numeric_steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            ("cat", categorical_pipe, categorical),
        ]
    )
