import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(page_title="Breast Cancer Prediction", page_icon="🩺", layout="wide")

# -------------------------------------------------
# Robust paths — works no matter where streamlit is launched from
# -------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "breast cancer dataset.csv")

# -------------------------------------------------
# Load model, scaler, and reference data (cached)
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

@st.cache_data
def load_reference_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in ["id", "Unnamed: 32"] if c in df.columns])
    if df["diagnosis"].dtype == object:
        df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})
    # else: already encoded as 0/1 int, nothing to do
    return df

try:
    model, scaler = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    load_error = str(e)

try:
    ref_df = load_reference_data()
    data_loaded = True
except Exception:
    data_loaded = False
    ref_df = None

# -------------------------------------------------
# Feature groups — matches columns like radius_mean, radius_se, radius_worst
# -------------------------------------------------
BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave points", "symmetry", "fractal_dimension",
]
GROUPS = {
    "Mean": [f"{f}_mean" for f in BASE_FEATURES],
    "Standard Error": [f"{f}_se" for f in BASE_FEATURES],
    "Worst": [f"{f}_worst" for f in BASE_FEATURES],
}
ALL_FEATURES = GROUPS["Mean"] + GROUPS["Standard Error"] + GROUPS["Worst"]

# -------------------------------------------------
# Header
# -------------------------------------------------
st.title("🩺 Breast Cancer Prediction")
st.write(
    "Predicts whether a breast tumor is **benign** or **malignant** from cell nuclei "
    "measurements taken from a digitized image of a fine needle aspirate (FNA). "
    "Trained on the Wisconsin Diagnostic Breast Cancer dataset."
)

if not model_loaded:
    st.error(
        f"Could not load the trained model/scaler from `models/`. "
        f"Make sure `model.pkl` and `scaler.pkl` exist in that folder.\n\nDetails: {load_error}"
    )
    st.stop()

tab_predict, tab_explore, tab_about = st.tabs(["🔍 Predict", "📊 Explore Data", "ℹ️ About"])

# =================================================
# TAB 1 — PREDICTION
# =================================================
with tab_predict:
    st.subheader("Enter tumor measurements")

    mode = st.radio(
        "Input method",
        ["Use a sample from the dataset", "Enter values manually"],
        horizontal=True,
    )

    user_input = {}

    if mode == "Use a sample from the dataset" and data_loaded:
        idx = st.number_input(
            "Row index from dataset", min_value=0, max_value=len(ref_df) - 1, value=0, step=1
        )
        sample = ref_df.iloc[idx]
        actual_label = "Malignant" if sample["diagnosis"] == 1 else "Benign"
        st.caption(f"Actual diagnosis for this row: **{actual_label}**")
        for feature in ALL_FEATURES:
            user_input[feature] = float(sample[feature])
        with st.expander("View raw sample values"):
            st.dataframe(sample[ALL_FEATURES].to_frame(name="Value"))

    else:
        st.caption("Adjust each measurement — grouped by Mean, Standard Error, and Worst values.")
        group_tabs = st.tabs(list(GROUPS.keys()))
        for group_tab, (group_name, features) in zip(group_tabs, GROUPS.items()):
            with group_tab:
                cols = st.columns(2)
                for i, feature in enumerate(features):
                    default_val = (
                        float(ref_df[feature].mean()) if data_loaded else 10.0
                    )
                    min_val = float(ref_df[feature].min()) if data_loaded else 0.0
                    max_val = float(ref_df[feature].max()) if data_loaded else 50.0
                    with cols[i % 2]:
                        user_input[feature] = st.number_input(
                            feature,
                            min_value=0.0,
                            max_value=max_val * 1.5 if data_loaded else 100.0,
                            value=default_val,
                            step=0.01,
                            key=f"input_{feature}",
                        )

    st.markdown("---")

    if st.button("🔬 Predict", type="primary", use_container_width=True):
        input_df = pd.DataFrame([user_input])[ALL_FEATURES]  # enforce correct column order
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]
        proba = model.predict_proba(scaled_input)[0]

        col1, col2 = st.columns([1, 1])

        with col1:
            if prediction == 1:
                st.error(f"### Prediction: Malignant\nConfidence: **{proba[1]*100:.2f}%**")
            else:
                st.success(f"### Prediction: Benign\nConfidence: **{proba[0]*100:.2f}%**")

        with col2:
            proba_df = pd.DataFrame(
                {"Diagnosis": ["Benign", "Malignant"], "Probability": [proba[0], proba[1]]}
            )
            st.bar_chart(proba_df.set_index("Diagnosis"))

        st.info(
            "⚠️ This is a demo tool trained on a public research dataset — it is **not** "
            "a medical device and should never be used for actual diagnosis."
        )

# =================================================
# TAB 2 — EXPLORE DATA
# =================================================
with tab_explore:
    st.subheader("Dataset overview")
    if data_loaded:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total samples", len(ref_df))
        col2.metric("Benign", int((ref_df["diagnosis"] == 0).sum()))
        col3.metric("Malignant", int((ref_df["diagnosis"] == 1).sum()))

        st.write("**Class distribution**")
        dist = ref_df["diagnosis"].map({0: "Benign", 1: "Malignant"}).value_counts()
        st.bar_chart(dist)

        st.write("**Sample data**")
        st.dataframe(ref_df.head(20))

        st.write("**Feature correlation with diagnosis**")
        corr = ref_df.corr(numeric_only=True)["diagnosis"].drop("diagnosis").sort_values(ascending=False)
        st.bar_chart(corr.head(10))
    else:
        st.warning("Dataset not found — place `breast cancer dataset.csv` inside the `data/` folder.")

# =================================================
# TAB 3 — ABOUT
# =================================================
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
        This app demonstrates a machine learning model trained to classify breast tumors
        as **benign** or **malignant** based on 30 numeric features describing cell nuclei
        characteristics, computed from digitized FNA images.

        **Pipeline:**
        1. Data cleaning & exploratory analysis
        2. Feature scaling with `StandardScaler`
        3. Model comparison (Logistic Regression, Random Forest, SVM)
        4. Model selection prioritizing **recall** on the malignant class
        5. Deployment via this Streamlit interface

        **Dataset:** Wisconsin Diagnostic Breast Cancer dataset (UCI Machine Learning Repository)

        ⚠️ Educational project only — not a substitute for professional medical diagnosis.
        """
    )