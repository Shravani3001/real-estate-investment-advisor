import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- LOAD MODELS ----------------
clf_model = joblib.load("models/classification_model.pkl")
reg_model = joblib.load("models/regression_model.pkl")

# Load separate pipelines
columns_clf = joblib.load("models/columns_clf.pkl")
columns_reg = joblib.load("models/columns_reg.pkl")
scaler_clf = joblib.load("models/scaler_clf.pkl")
scaler_reg = joblib.load("models/scaler_reg.pkl")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Real Estate Advisor", layout="wide")

st.title("🏠 Real Estate Investment Advisor")
st.markdown("### Make smarter property investment decisions")

# ---------------- LAYOUT ----------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📍 Property Details")

    city = st.selectbox("City", ["Hyderabad", "Bangalore", "Mumbai"])
    bhk = st.slider("BHK", 1, 5, 2)
    size = st.number_input("Size (SqFt)", 500, 5000, 1000)
    age = st.slider("Age of Property", 0, 30, 5)

with col2:
    st.subheader("🏢 Amenities & Access")

    transport = st.selectbox("Transport Access", ["Low", "Medium", "High"])

    amenities = st.multiselect(
        "Amenities",
        ["Gym", "Pool", "Garden", "Playground", "Lift", "Security"]
    )

# ---------------- FEATURE ENGINEERING ----------------
amenities_count = len(amenities)

# ---------------- INPUT ----------------
input_df = pd.DataFrame([{
    "BHK": bhk,
    "Size_in_SqFt": size,
    "Age_of_Property": age,
    "Amenities_Count": amenities_count,
    "City": city,
    "Transport_Access": transport
}])

# One-hot encoding
input_df = pd.get_dummies(input_df)

# ---------------- PIPELINES ----------------

# -------- Classification --------
input_clf = input_df.reindex(columns=columns_clf, fill_value=0)
input_clf_scaled = scaler_clf.transform(input_clf)

# -------- Regression --------
input_reg = input_df.reindex(columns=columns_reg, fill_value=0)
input_reg_scaled = scaler_reg.transform(input_reg)

# ---------------- PREDICT BUTTON ----------------
if st.button("🔍 Analyze Property"):

    clf_pred = clf_model.predict(input_clf_scaled)[0]
    clf_prob = clf_model.predict_proba(input_clf_scaled)[0][1]

    reg_pred = reg_model.predict(input_reg_scaled)[0]

    st.markdown("---")
    st.subheader("📊 Results")

    r1, r2 = st.columns(2)

    with r1:
        if clf_pred == 1:
            st.success("✅ Good Investment")
        else:
            st.error("❌ Not a Good Investment")

        st.metric("Confidence", f"{clf_prob:.2f}")

    with r2:
        st.metric("💰 Future Price (5 yrs)", f"₹ {reg_pred:.2f} Lakhs")

    # ---------------- VISUAL ----------------
    st.markdown("### 📈 Investment Score")

    score = int(clf_prob * 100)
    st.progress(score)

    st.caption(f"Investment strength: {score}%")