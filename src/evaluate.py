"""تقييم موديل أسعار العقارات: predicted vs actual، residuals، وأهم الـ coefficients.

التشغيل:
    python -m src.evaluate
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data import get_xy, to_log_target

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    X, y = get_xy()
    y_log = to_log_target(y)
    _, X_test, _, y_test_log = train_test_split(X, y_log, test_size=0.2, random_state=RANDOM_STATE)

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    pred_log = model.predict(X_test)
    actual = np.expm1(y_test_log)
    predicted = np.expm1(pred_log)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(actual, predicted, alpha=0.5, s=18)
    lim = [actual.min() * 0.9, actual.max() * 1.05]
    ax.plot(lim, lim, "r--", linewidth=1, label="perfect prediction")
    ax.set_xlabel("Actual price (USD)")
    ax.set_ylabel("Predicted price (USD)")
    ax.set_title("Predicted vs actual, test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    residuals = actual - predicted
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(predicted, residuals, alpha=0.5, s=18)
    ax.axhline(0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted price (USD)")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Residuals by predicted price")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residuals.png", dpi=150)
    plt.close(fig)

    # أهم الـ coefficients: الموديل خطي جوه pipeline، فالـ names بتتبني من الـ preprocessor
    reg = model.named_steps["reg"]
    if hasattr(reg, "coef_"):
        names = model.named_steps["prep"].get_feature_names_out()
        coefs = pd.DataFrame({"feature": names, "coef": reg.coef_})
        coefs["feature"] = coefs["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
        coefs["abs"] = coefs["coef"].abs()
        top = coefs.sort_values("abs", ascending=False).head(15).sort_values("coef")
        coefs.drop(columns=["abs"]).to_csv(ROOT / "reports" / "coefficients.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["#C44E52" if v < 0 else "#55A868" for v in top["coef"]]
        ax.barh(top["feature"], top["coef"], color=colors)
        ax.set_title("Top 15 coefficients (log price, standardized inputs)")
        ax.set_xlabel("Coefficient")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "top_coefficients.png", dpi=150)
        plt.close(fig)

    print("MAE  $", round(float(np.abs(residuals).mean()), 0))
    print("RMSE $", round(float((residuals ** 2).mean() ** 0.5), 0))
    print("saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
