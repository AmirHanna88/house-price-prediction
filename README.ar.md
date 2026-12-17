# التنبؤ بأسعار العقارات (House Price Prediction)

مشروع regression متكامل على بيانات Ames Housing: تقدير سعر بيع بيت من مساحته وجودته وموقعه وحالته.

الفكرة مش الموديل لوحده، الفكرة هي المسار الكامل لمشكلة regression: قيم ناقصة، outliers، target متوزع skewed، feature engineering، مقارنة 7 موديلات بأمانة، regularisation للسيطرة على overfitting، وواجهة بتحوّل الموديل لإجابة.

## المشكلة

توقع `SalePrice` (بالدولار) لبيت موصوف بـ 79 feature: الأرض، مساحة المعيشة، القبو، الجراج، تقييمات الجودة، الحي، وحالة البيع.

السعر متوزع skewed لليمين (شوية بيوت غالية جدًا)، فالموديل بيتعلم `log1p(SalePrice)`، وكل الأخطاء المعلنة بترجع للدولار بعد كده.

## البيانات

- **Ames Housing** (نسخة Kaggle / Dean De Cock المعروفة)، موجودة في `data/ames_housing.csv`.
- 2930 صف و82 عمود؛ بعد حذف `Order` و `PID` واستبعاد 5 بيوت مساحة معيشتهم أكبر من 4000 قدم مربع (قاعدة موثقة للـ outliers)، فبقي 2925 صف.
- التقسيم: 80% تدريب (2340) و20% اختبار (585) بـ `random_state=42`.
- عمود `MS SubClass` متخزن كود رقمي لكنه في الحقيقة categorical، فبيتحول لـ string قبل الـ one-hot encoding.

## الـ Preprocessing

`ColumnTransformer` واحد بيستخدمه كل الموديلات:

- الـ numeric: imputation بالـ median ثم standard scaling.
- الـ categorical: القيم الناقصة بتبقى level اسمه `"None"`، ثم one-hot encoding بـ `handle_unknown="ignore"`.
- نسخة الـ polynomial بتضيف `PolynomialFeatures(degree=2)` على الـ numeric block قبل الـ scaling، ومنها بيتبني موديل "Polynomial + Ridge".

ولأن الـ transformer كله جوه الـ pipeline، الـ imputation والـ encoding بيتحسبوا جوه كل fold من الـ CV، فمفيش تسريب من الـ validation للتدريب.

## النتائج

5-fold cross-validation على جزء التدريب (RMSE على الـ log target)، وبعدها تقييم واحد على الـ test set بالدولار. الجدول الكامل في `reports/model_comparison.csv`.

| الموديل | CV RMSE (log) | CV R² (log) | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| **Ridge (alpha=100)** | 0.1223 | 0.9078 | **$11,510** | **$17,023** | **0.959** |
| Lasso | 0.1222 | 0.9080 | $12,007 | $18,104 | 0.954 |
| Linear Regression | 0.1342 | 0.8889 | $12,015 | $17,622 | 0.956 |
| Gradient Boosting | 0.1287 | 0.8981 | $12,716 | $20,744 | 0.940 |
| Random Forest | 0.1428 | 0.8744 | $14,329 | $23,255 | 0.924 |
| Polynomial (deg 2) + Ridge | 0.1256 | 0.9027 | $12,800 | $27,029 | 0.897 |
| Decision Tree | 0.1994 | 0.7549 | $21,069 | $30,978 | 0.865 |

### اللي المقارنة بتقوله

الـ Ridge كسب في test RMSE ووصل لنفس مستوى الـ Lasso في الـ CV، وفيه تلات ملاحظات:

- **الـ Regularisation استحقت مكانها.** الـ linear regression العادي قريب لكن أسوأ شوية، والـ Ridge بـ `alpha=100` (اللي اختاره `GridSearchCV`) حسّن الـ CV RMSE من 0.1342 لـ 0.1223، وده اللي بيحصل لما تقلّص 280 عمود one-hot مترابطين.
- **موديل الـ polynomial أوضح حالة overfitting في الجدول.** عنده تاني أحسن CV R² وتاني أسوأ test RMSE ($27,029). تفاعلات degree-2 على 36 feature numeric بتطلع حوالي 700 عمود مقابل 2340 صف، والفجوة بين الـ CV والـ test هي شكل المشكلة بالظبط.
- **الـ trees خسرت هنا.** بـ 2340 صف وعلاقة سعرية ناعمة وشبه تجميعية، الموديلات الخطية المنظمة بتغلب الـ forests والـ boosting. الـ Random Forest أضعف الموديلات المضبوطة، والـ gradient boosting مكسبش حاجة على الـ Ridge.

## إيه اللي بيحرّك السعر

أكبر coefficients في الـ Ridge بعد الـ standardisation (القائمة الكاملة في `reports/coefficients.csv`):

| الـ Feature | الـ Coefficient (log price) |
|---|---:|
| Functional_Sal (حالة salvage) | -0.085 |
| Sale Condition_Abnorml | -0.080 |
| MS Zoning_C (all) | -0.078 |
| Neighborhood_GrnHill | +0.076 |
| Heating QC_Po (ضعيف) | -0.076 |
| Neighborhood_Crawfor | +0.074 |
| Overall Qual | +0.073 |
| Functional_Typ (عادي) | +0.071 |

الإشارات هي الجزء المهم: مشاكل الحالة والبيوع غير الطبيعية بتنزّل السعر، والحي القوي والجودة العالية بيرفعوه. وبما إن المدخلات متعملها standardisation، الـ coefficients قابلة للمقارنة مع بعضها.

## الرسوم

| الملف | المحتوى |
|---|---|
| `reports/figures/saleprice_distribution.png` | توزيع السعر الخام |
| `reports/figures/log_saleprice_distribution.png` | الـ log target اللي الموديل بيتعلمه |
| `reports/figures/area_vs_price.png` | المساحة مقابل السعر |
| `reports/figures/price_by_quality.png` | السعر حسب الجودة |
| `reports/figures/missing_values.png` | الأعمدة الأكثر نقصًا |
| `reports/figures/predicted_vs_actual.png` | المتوقع مقابل الحقيقي على الـ test |
| `reports/figures/residuals.png` | الـ residuals حسب السعر المتوقع |
| `reports/figures/top_coefficients.png` | أهم 15 coefficient |

## هيكل المشروع

```
house-price-prediction/
├── data/            # ames_housing.csv
├── notebooks/       # 01_eda.ipynb مشغّل بالنتايج
├── src/             # data.py, features.py, eda.py, train.py, evaluate.py
├── models/          # best_model.joblib + input_template.json
├── app/             # streamlit_app.py
├── reports/         # figures/, metrics.json, model_comparison.csv, coefficients.csv
├── requirements.txt
└── README.md
```

## طريقة التشغيل

```bash
python -m venv .venv
source .venv/bin/activate          # على Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda
python -m src.train
python -m src.evaluate
streamlit run app/streamlit_app.py
```

`train.py` بياخد حوالي دقيقتين على core واحد، وبيكتب `models/best_model.joblib` و `models/input_template.json` و `reports/metrics.json`. الـ app محتاج ملف الـ template، فلازم تشغل التدريب الأول.

## الحدود (Limitations)

- 2925 صف رقم صغير. الـ test RMSE فيه عدم يقين حقيقي، وتقسيم واحد ممكن يظلم موديل أو يجمّله بنسبة بسيطة.
- قاعدة الـ outliers (استبعاد مساحة معيشة أكبر من 4000 قدم) قرار modeling مش قانون؛ بتشيل 5 بيوت ولازم تتراجع لو الموديل هيتستخدم في العقارات الفاخرة.
- أسعار Ames في Iowa من فترة 2006-2010. مفيش حاجة هنا بتنتقل لسوق تاني أو سنة تانية بدون retraining.
- الـ app بيملأ حوالي 70 عمود مش بيسأل عنهم بقيم صف حقيقي واحد، فالنتيجة اختبار حساسية مش تقييم عقاري.

## الخطوات الجاية

- Repeated K-fold (أو nested CV) عشان يبقى للمقارنة هامش خطأ.
- Target encoding للـ `Neighborhood` بدل الـ one-hot، لتقليل 280 عمود.
- SHAP values لشرح قرار كل بيت.

---

English version: [README.md](README.md)
