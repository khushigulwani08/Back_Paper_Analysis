import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Back Paper Dashboard", layout="wide")

# ---- HEADER ----
st.markdown("<h1 style='text-align:center; color:#4CAF50;'>🎓 Back Paper Analysis System</h1>", unsafe_allow_html=True)

# ---- SIDEBAR ----
st.sidebar.header("📥 Student Input")

attendance = st.sidebar.slider("Attendance (%)", 0, 100, 70)
internal = st.sidebar.slider("Internal Marks", 0, 30, 20)
study = st.sidebar.slider("Study Hours", 0, 10, 3)
backlogs = st.sidebar.slider("Previous Backlogs", 0, 5, 1)
assignment = st.sidebar.slider("Assignment Score", 0, 20, 15)

input_data = [[attendance, internal, study, backlogs, assignment]]

# ---- MAIN DASHBOARD ----
col1, col2, col3 = st.columns(3)

col1.metric("Attendance", f"{attendance}%")
col2.metric("Internal Marks", internal)
col3.metric("Study Hours", study)

# ---- PREDICTION ----
if st.sidebar.button("🚀 Predict"):
    result = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.subheader("🎯 Prediction Result")

    if result[0] == 1:
        st.error(f"⚠️ High Risk of Back Paper ({prob*100:.2f}%)")
    else:
        st.success(f"✅ Likely to Pass ({(1-prob)*100:.2f}%)")

# ---- DATA VISUALS ----
st.subheader("📊 Insights")

df = pd.read_csv("data.csv")

col4, col5 = st.columns(2)

with col4:
    st.write("Attendance Distribution")
    st.bar_chart(df["Attendance"])

with col5:
    st.write("Internal Marks Trend")
    st.line_chart(df["Internal_Marks"])

# ---- TABLE ----
st.subheader("📋 Dataset Preview")
st.dataframe(df)