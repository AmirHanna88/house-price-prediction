# House Price Prediction

An end-to-end regression project on the Ames Housing dataset: estimate a house's sale price from its size, quality, location and condition.

The point of the project is not the model alone. It is the full path a regression problem takes: missing data, outliers, a skewed target, feature engineering, seven models compared honestly, regularisation to control overfitting, and an interface that turns the model into an answer.

## Problem

Predict `SalePrice` (USD) for a house described by 79 features: lot, living area, basement, garage, quality ratings, neighbourhood, sale condition and more.

The target is right-skewed (a few very expensive houses), so the model learns `log1p(SalePrice)` and every reported error is converted back to dollars.

## Dataset

- **Ames Housing** (the well-known Kaggle / Dean De Cock version), included at `data/ames_housing.csv`.
- 2,930 rows and 82 columns; after dropping `Order` and `PID` and removing 5 houses with more than 4,000 sqft of living area (a documented outlier rule), 2,925 rows remain.
- Split: 80% train (2,340) / 20% test (585), fixed `random_state=42`.
- `MS SubClass` is a numeric code that is really a category, so it is cast to string before one-hot encoding.

## Preprocessing

One `ColumnTransformer` shared by every model:

- Numeric: median imputation, then standard scaling.
- Categorical: missing values become a literal `"None"` level, then one-hot encoding with `handle_unknown="ignore"`.
- The polynomial variant adds `PolynomialFeatures(degree=2)` to the numeric block before scaling, which is how the "Polynomial + Ridge" model is built.

Because the whole transformer lives inside the pipeline, imputation and encoding are fitted inside each CV fold, so nothing leaks from validation into training.

## Results

5-fold cross-validation on the training split (RMSE on the log target), then a single evaluation on the held-out test set in dollars. Full table in `reports/model_comparison.csv`.

| Model | CV RMSE (log) | CV R² (log) | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| **Ridge (alpha=100)** | 0.1223 | 0.9078 | **$11,510** | **$17,023** | **0.959** |
| Lasso | 0.1222 | 0.9080 | $12,007 | $18,104 | 0.954 |
| Linear Regression | 0.1342 | 0.8889 | $12,015 | $17,622 | 0.956 |
| Gradient Boosting | 0.1287 | 0.8981 | $12,716 | $20,744 | 0.940 |
| Random Forest | 0.1428 | 0.8744 | $14,329 | $23,255 | 0.924 |
| Polynomial (deg 2) + Ridge | 0.1256 | 0.9027 | $12,800 | $27,029 | 0.897 |
| Decision Tree | 0.1994 | 0.7549 | $21,069 | $30,978 | 0.865 |

### What the comparison shows

Ridge wins on test RMSE and matches Lasso on CV. Two things are worth pointing out:

- **Regularisation earns its place.** Plain linear regression is competitive but slightly worse; Ridge with `alpha=100` (chosen by `GridSearchCV`) improves the CV RMSE from 0.1342 to 0.1223, which is what shrinking 280 correlated one-hot columns should do.
- **The polynomial model is the clearest overfitting case in the table.** It has the second-best CV R² and the second-worst test RMSE ($27,029). Degree-2 interactions across 36 numeric features produce roughly 700 columns for 2,340 rows, and the gap between its CV and test error is exactly what that looks like.
- **Trees lose here.** With 2,340 rows and a smooth, mostly additive price relationship, regularised linear models beat forests and boosting. Random Forest is the weakest of the tuned models, and gradient boosting gains nothing over Ridge.

## What drives the price

Largest standardised Ridge coefficients (full list in `reports/coefficients.csv`):

| Feature | Coefficient (log price) |
|---|---:|
| Functional_Sal (salvage condition) | -0.085 |
| Sale Condition_Abnorml | -0.080 |
| MS Zoning_C (all) | -0.078 |
| Neighborhood_GrnHill | +0.076 |
| Heating QC_Po (poor) | -0.076 |
| Neighborhood_Crawfor | +0.074 |
| Overall Qual | +0.073 |
| Functional_Typ (typical) | +0.071 |

The signs are the interesting part: condition problems and abnormal sales pull the price down, while a strong neighbourhood and overall quality pull it up. Because inputs are standardised, the coefficients are comparable to each other.

## Figures

| File | Content |
|---|---|
| `reports/figures/saleprice_distribution.png` | raw SalePrice distribution |
| `reports/figures/log_saleprice_distribution.png` | the log target the model learns |
| `reports/figures/area_vs_price.png` | living area vs price |
| `reports/figures/price_by_quality.png` | price by overall quality |
| `reports/figures/missing_values.png` | columns with the most missing values |
| `reports/figures/predicted_vs_actual.png` | predicted vs actual, test set |
| `reports/figures/residuals.png` | residuals by predicted price |
| `reports/figures/top_coefficients.png` | top 15 standardised coefficients |

## Repository structure

```
house-price-prediction/
├── data/
│   └── ames_housing.csv
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── data.py            # loading, cleaning, outlier rule, log target
│   ├── features.py        # ColumnTransformer (+ optional polynomial block)
│   ├── eda.py             # EDA figures
│   ├── train.py           # 7 models, 5-fold CV, GridSearchCV, selection
│   └── evaluate.py        # residuals, predicted vs actual, coefficients
├── models/
│   ├── best_model.joblib
│   └── input_template.json
├── app/
│   └── streamlit_app.py
├── reports/
│   ├── figures/
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── coefficients.csv
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda
python -m src.train
python -m src.evaluate
streamlit run app/streamlit_app.py
```

`train.py` takes about two minutes on one CPU core and writes `models/best_model.joblib`, `models/input_template.json` and `reports/metrics.json`. The app needs the template file, so run training first.

## Limitations

- 2,925 rows is small. The test RMSE carries real uncertainty, and a single split can flatter or punish a model by a few percent.
- The outlier rule (drop living area above 4,000 sqft) is a modelling choice, not a law; it removes 5 houses and should be revisited if the model is used on luxury properties.
- Ames, Iowa prices are from 2006-2010. Nothing here transfers to another market or another year without retraining.
- The app fills the ~70 fields it does not ask about with one real row's values, so the estimate is a sensitivity check, not a valuation.

## Next steps

- Repeated K-fold (or nested CV) to put an error bar on the comparison.
- Target encoding for `Neighborhood` instead of one-hot, to cut the 280 columns down.
- SHAP values for per-house explanations.

---

النسخة العربية: [README.ar.md](README.ar.md)
