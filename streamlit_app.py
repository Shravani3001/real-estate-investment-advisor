import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------- LOAD MODELS ----------------
clf_model = joblib.load("models/classification_model.pkl")
reg_model = joblib.load("models/regression_model.pkl")
scaler = joblib.load("models/scaler.pkl")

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

base_growth = 0.08
growth_adjustment = (
    (1 if bhk >= 3 else 0) * 0.01 +
    (1 if amenities_count > 2 else 0) * 0.01 +
    (1 if transport == "High" else 0) * 0.01 +
    (1 if age <= 5 else 0) * 0.01
)

# ---------------- INPUT ----------------
input_df = pd.DataFrame([{
    "BHK": bhk,
    "Size_in_SqFt": size,
    "Age_of_Property": age,
    "Amenities_Count": amenities_count
}])

input_df = pd.get_dummies(input_df)

# Align columns
model_columns = joblib.load("models/model_columns.pkl")
input_df = input_df.reindex(columns=model_columns, fill_value=0)

input_scaled = scaler.transform(input_df)

# ---------------- PREDICT BUTTON ----------------
if st.button("🔍 Analyze Property"):

    clf_pred = clf_model.predict(input_scaled)[0]
    clf_prob = clf_model.predict_proba(input_scaled)[0][1]
    reg_pred = reg_model.predict(input_scaled)[0]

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

    # ---------------- EXTRA VISUAL ----------------
    st.markdown("### 📈 Investment Score")

    score = int(clf_prob * 100)

    st.progress(score)

    st.caption(f"Investment strength: {score}%")