"""واجهة Streamlit: تقدير سعر بيت من مواصفاته الأساسية.

التشغيل من جذر المشروع:
    streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
TEMPLATE_PATH = ROOT / "models" / "input_template.json"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_template() -> dict:
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


st.title("House Price Prediction")
st.caption("Ames Housing regression - Scikit-learn pipeline. Portfolio project.")

model = load_model()
template = load_template()

st.write("Fill in the main features. Everything else uses typical values from the dataset.")
with st.form("house"):
    col1, col2 = st.columns(2)
    with col1:
        qual = st.slider("Overall quality (1-10)", 1, 10, 6)
        area = st.number_input("Living area (sqft)", 300, 4000, 1500, step=50)
        year = st.number_input("Year built", 1870, 2010, 1990, step=1)
        lot = st.number_input("Lot area (sqft)", 1000, 50000, 9000, step=500)
        garage = st.slider("Garage cars", 0, 4, 2)
    with col2:
        beds = st.slider("Bedrooms above ground", 0, 6, 3)
        baths = st.slider("Full bathrooms above ground", 0, 4, 2)
        neighborhood = st.selectbox(
            "Neighborhood",
            ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "NridgHt", "Gilbert", "Sawyer"],
        )
        central_air = st.selectbox("Central air", ["Y", "N"])
        fireplaces = st.slider("Fireplaces", 0, 3, 0)
    submitted = st.form_submit_button("Estimate price")

if submitted:
    row = dict(template)
    row.update(
        {
            "Overall Qual": qual,
            "Gr Liv Area": area,
            "Year Built": year,
            "Lot Area": lot,
            "Garage Cars": garage,
            "Bedroom AbvGr": beds,
            "Full Bath": baths,
            "Neighborhood": neighborhood,
            "Central Air": central_air,
            "Fireplaces": fireplaces,
        }
    )
    X = pd.DataFrame([row])
    log_price = float(model.predict(X)[0])
    price = float(np.expm1(log_price))
    st.metric("Estimated price", f"${price:,.0f}")
    st.caption(
        "The model is trained on log(SalePrice), and this estimate is the expm1 of the prediction. "
        "Typical test error is around 17,000 USD RMSE, so read it as a range, not a valuation."
    )
