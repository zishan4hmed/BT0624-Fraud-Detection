
import streamlit as st
import os

st.title("BT0624 Debug Test")

st.write("App.py is executing!")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model files are uploaded directly in the repository root
MODEL_DIR = BASE_DIR

st.write("Project folder:", BASE_DIR)
st.write("Artifact folder:", MODEL_DIR)
st.write("Artifact folder exists:", os.path.exists(MODEL_DIR))

st.write("Files found:")
st.write(os.listdir(MODEL_DIR))

required_files = [
    "random_forest.joblib",
    "xgboost.joblib",
    "logistic_regression.joblib",
    "scaler.joblib",
    "feature_names.joblib"
]

for file in required_files:
    if os.path.exists(os.path.join(MODEL_DIR, file)):
        st.success(f"{file} found")
    else:
        st.error(f"{file} missing")
