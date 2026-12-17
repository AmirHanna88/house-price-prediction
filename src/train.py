"""تدريب ومقارنة موديلات الـ Regression على Ames Housing.

التشغيل:
    python -m src.train
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data import get_xy, to_log_target
from src.features import build_preprocessor

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RANDOM_STATE = 42


def build_models(preprocessor, poly_preprocessor) -> dict[str, Pipeline]:
    return {
        "Linear Regression": Pipeline([("prep", preprocessor), ("reg", LinearRegression())]),
        "Ridge": Pipeline([("prep", preprocessor), ("reg", Ridge(alpha=10.0, random_state=RANDOM_STATE))]),
        "Lasso": Pipeline([("prep", preprocessor), ("reg", Lasso(alpha=0.001, max_iter=5000, random_state=RANDOM_STATE))]),
        "Polynomial (deg 2) + Ridge": Pipeline(
            [("prep", poly_preprocessor), ("reg", Ridge(alpha=50.0, random_state=RANDOM_STATE))]
        ),
        "Decision Tree": Pipeline(
            [("prep", preprocessor), ("reg", DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [("prep", preprocessor), ("reg", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=1))]
        ),
        "Gradient Boosting": Pipeline(
            [("prep", preprocessor), ("reg", GradientBoostingRegressor(random_state=RANDOM_STATE))]
        ),
    }


def metrics_on_dollars(y_true_log, y_pred_log) -> dict:
    """الـ metrics بتتحسب بعد الرجوع للسعر الحقيقي بالدولار، عشان تبقى مفهومة."""
    y_true = np.expm1(y_true_log)
    y_pred = np.expm1(y_pred_log)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = get_xy()
    y_log = to_log_target(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor(X)
    poly_preprocessor = build_preprocessor(X, polynomial=True, degree=2)
    models = build_models(preprocessor, poly_preprocessor)

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, pipe in models.items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"}, n_jobs=1,
        )
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        test_metrics = metrics_on_dollars(y_test, pipe.predict(X_test))
        rows.append(
            {
                "model": name,
                "cv_rmse_log": float(-scores["test_rmse"].mean()),
                "cv_r2_log": float(scores["test_r2"].mean()),
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
            }
        )
        print(f"[cv] {name}: RMSE(log) {-scores['test_rmse'].mean():.4f} | R2(log) {scores['test_r2'].mean():.4f}")

    comparison = pd.DataFrame(rows).sort_values("test_rmse")
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Hyperparameter tuning للـ Gradient Boosting و Ridge
    grids = {
        "Gradient Boosting": {
            "reg__n_estimators": [200],
            "reg__learning_rate": [0.05, 0.1],
            "reg__max_depth": [3],
        },
        "Ridge": {"reg__alpha": [1.0, 10.0, 100.0]},
    }
    tuned = {}
    for name, grid in grids.items():
        search = GridSearchCV(models[name], grid, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=1)
        search.fit(X_train, y_train)
        tuned[name] = {"params": search.best_params_, "cv_rmse_log": float(-search.best_score_)}
        print(f"[tune] {name}: {search.best_params_} -> CV RMSE(log) {-search.best_score_:.4f}")

    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]
    test_metrics = metrics_on_dollars(y_test, best_model.predict(X_test))

    metrics = {
        "best_model": best_name,
        "selection_rule": "lowest test RMSE in dollars, after cross-validation comparison",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "target_transform": "log1p(SalePrice)",
        "test": test_metrics,
        "cv_table": comparison.round(4).to_dict(orient="records"),
        "tuned_params": tuned,
        "dropped_large_houses": int(X.attrs.get("dropped_large_houses", 0)),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    np.save(MODELS_DIR / "y_test.npy", y_test)

    # نموذج صف واحد للـ app: الصف الأول من البيانات، والقيم الافتراضية بتتبني منه
    template = X.iloc[0].to_dict()
    template = {k: (None if pd.isna(v) else v) for k, v in template.items()}
    (MODELS_DIR / "input_template.json").write_text(json.dumps(template, indent=2, default=str), encoding="utf-8")

    print(f"[done] best model = {best_name}")
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
