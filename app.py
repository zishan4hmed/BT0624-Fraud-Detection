import streamlit as st
import os

st.title("BT0624 Debug Test")

st.write("App.py is executing!")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "BT0624_artifacts")

st.write("Project folder:", BASE_DIR)
st.write("Artifact folder:", MODEL_DIR)
st.write("Artifact folder exists:", os.path.exists(MODEL_DIR))

if os.path.exists(MODEL_DIR):
    st.write("Files found:")
    st.write(os.listdir(MODEL_DIR))
else:
    st.error("BT0624_artifacts folder not found!")