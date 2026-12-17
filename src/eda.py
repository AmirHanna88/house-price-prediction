"""رسوم EDA لمشروع أسعار العقارات.

التشغيل:
    python -m src.eda
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.data import clean, load_raw

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    df = clean(load_raw())

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["SalePrice"], kde=True, ax=ax, color="#4C72B0")
    ax.set_title("SalePrice distribution (right-skewed)")
    ax.set_xlabel("SalePrice (USD)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "saleprice_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(np.log1p(df["SalePrice"]), kde=True, ax=ax, color="#55A868")
    ax.set_title("log1p(SalePrice) - what the model actually learns")
    ax.set_xlabel("log1p(SalePrice)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "log_saleprice_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.scatterplot(data=df, x="Gr Liv Area", y="SalePrice", alpha=0.5, ax=ax)
    ax.set_title("Living area vs price (houses above 4000 sqft are dropped)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "area_vs_price.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    order = df.groupby("Overall Qual")["SalePrice"].median().sort_index()
    sns.boxplot(data=df, x="Overall Qual", y="SalePrice", ax=ax, color="#4C72B0")
    ax.set_title("Price by overall material and finish quality")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "price_by_quality.png", dpi=150)
    plt.close(fig)

    # نسبة القيم الناقصة في أهم الأعمدة
    missing = df.isna().mean().sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(missing.index[::-1], missing.values[::-1], color="#C44E52")
    ax.set_title("Top 15 columns by share of missing values")
    ax.set_xlabel("Share missing")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "missing_values.png", dpi=150)
    plt.close(fig)
    print("saved figures to", FIG_DIR)


if __name__ == "__main__":
    main()
