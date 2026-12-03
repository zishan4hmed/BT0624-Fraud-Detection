
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="BT0624 | AI Fraud Detection",
    page_icon="🔐",
    layout="wide"
)

# Streamlit Cloud: all model files are in repository root
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    models = {
        "Original Ensemble": joblib.load(os.path.join(MODEL_DIR, "original_ensemble.joblib")),
        "Random Forest": joblib.load(os.path.join(MODEL_DIR, "random_forest.joblib")),
        "XGBoost": joblib.load(os.path.join(MODEL_DIR, "xgboost.joblib")),
        "Ensemble ROS": joblib.load(os.path.join(MODEL_DIR, "ensemble_ros.joblib")),
        "Random Forest ROS": joblib.load(os.path.join(MODEL_DIR, "random_forest_ros.joblib")),
        "XGBoost ROS": joblib.load(os.path.join(MODEL_DIR, "xgboost_ros.joblib")),
        "Logistic Regression": joblib.load(os.path.join(MODEL_DIR, "logistic_regression.joblib"))
    }
    return models

models = load_models()

scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
features = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
comparison = pd.read_csv(os.path.join(MODEL_DIR, "model_comparison.csv"))

st.title("🔐 AI Fraud Detection System")
st.caption("Fraud Detection in Online Payments using Artificial Intelligence")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Fraud Prediction", "Model Performance", "About Project"]
)

selected_model = st.sidebar.selectbox("Select Model", list(models.keys()))

if page == "Dashboard":

    st.header("Project Overview")

    st.write(
        "AI-powered machine learning system to detect potentially "
        "fraudulent online payment transactions."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Transactions", "284,807")
    c2.metric("Fraud Transactions", "492")
    c3.metric("Legitimate Transactions", "284,315")

    st.subheader("System Modules")

    a, b = st.columns(2)

    a.info("📊 Model Training & Performance Evaluation")
    a.info("🤖 Machine Learning Model Selection")

    b.info("🔍 Transaction Fraud Prediction")
    b.info("📁 CSV Upload & Result Export")

    st.subheader("Available Models")

    st.write(", ".join(models.keys()))

    st.success("Trained models and prediction modules are ready.")

elif page == "Fraud Prediction":

    st.header("Transaction Fraud Prediction")

    st.write("Upload a CSV containing the 30 trained model features.")

    uploaded = st.file_uploader("Upload Transaction CSV", type=["csv"])

    if uploaded:

        data = pd.read_csv(uploaded)

        input_data = data.drop(columns=["Class"], errors="ignore")

        missing = [f for f in features if f not in input_data.columns]

        if missing:

            st.error("Missing required features: " + ", ".join(missing))

        elif st.button("🚀 Analyze Transactions"):

            input_data = input_data[features]

            if input_data.isnull().any().any():

                st.error("CSV contains missing values.")

            elif not np.isfinite(input_data.to_numpy(dtype=float)).all():

                st.error("CSV contains invalid numeric values.")

            else:

                model = models[selected_model]

                model_input = (
                    scaler.transform(input_data)
                    if selected_model == "Logistic Regression"
                    else input_data
                )

                pred = model.predict(model_input)

                prob = model.predict_proba(model_input)[:, 1]

                result = data.copy()

                result["Prediction"] = np.where(
                    pred == 1, "Fraudulent", "Legitimate"
                )

                result["Fraud Probability (%)"] = np.round(prob * 100, 2)

                fraud = int((pred == 1).sum())
                legit = int((pred == 0).sum())

                x, y, z = st.columns(3)

                x.metric("Total Transactions", len(result))
                y.metric("Fraud Detected", fraud)
                z.metric("Legitimate", legit)

                st.subheader("Prediction Results")

                st.dataframe(
                    result.head(100),
                    use_container_width=True
                )

                st.download_button(
                    "📥 Download All Prediction Results",
                    result.to_csv(index=False).encode("utf-8"),
                    "fraud_prediction_results.csv",
                    "text/csv"
                )

                st.subheader("Detection Summary")

                st.bar_chart(
                    pd.DataFrame(
                        {"Transactions": [fraud, legit]},
                        index=["Fraudulent", "Legitimate"]
                    )
                )

elif page == "Model Performance":

    st.header("Machine Learning Performance")

    st.write("Evaluation metrics on the held-out test dataset.")

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Precision, Recall & F1-Score")

    st.bar_chart(
        comparison.set_index("Model")[["Precision", "Recall", "F1-Score"]]
    )

    st.subheader("ROC-AUC Comparison")

    st.bar_chart(
        comparison.set_index("Model")[["ROC-AUC"]]
    )

    st.subheader("PR-AUC Comparison")

    st.bar_chart(
        comparison.set_index("Model")[["PR-AUC"]]
    )

elif page == "About Project":

    st.header("About BT0624")

    st.write("Fraud Detection in Online Payments using AI")

    st.markdown("""
    **Project ID:** BT0624

    **Developed by:** Zishan Ahmad & Pallavi Kumari

    **Guide:** Mr. Vinay Dwivedi

    **Institution:** Galgotias University

    ### Technologies
    - Python
    - Pandas & NumPy
    - Scikit-learn
    - Random Forest
    - XGBoost
    - Logistic Regression
    - Soft Voting Ensemble
    - Streamlit

    ### Objective
    To identify potentially fraudulent transactions using machine learning,
    compare model performance, and provide a transaction analysis interface.

    ### Dataset
    European Credit Card Fraud Detection Dataset.
    """)

st.markdown("---")

st.caption("BT0624 | Capstone Project | Galgotias University")
