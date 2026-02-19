import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import subprocess
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="AutoML Platform", layout="wide")
st.title("🚀 AutoML Training Platform")

tab1, tab2 = st.tabs(["Train Model", "Predict"])

# ================================
# TRAIN TAB
# ================================
with tab1:

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    target = st.text_input("Target column")
    scaler = st.selectbox("Scaler", ["standard", "minmax"])

    # ---- DATASET PREVIEW ----
    if uploaded is not None:
        df_preview = pd.read_csv(uploaded)
        uploaded.seek(0)  # 🔧 reset pointer
        st.subheader("Dataset Preview")
        st.dataframe(df_preview.head())

    # ---- TRAIN BUTTON ----
    if st.button("Train Model"):

        if uploaded is None or target == "":
            st.warning("Upload file and target")
            st.stop()

        os.makedirs("data/raw", exist_ok=True)
        file_path = "data/raw/upload.csv"

        with open(file_path, "wb") as f:
            f.write(uploaded.getvalue())

        cmd = [
            "python",
            "run.py",
            "--csv", file_path,
            "--target", target,
            "--scaler", scaler
        ]

        progress = st.progress(0)
        status = st.empty()
        log_box = st.empty()

        status.text("Starting training...")
        progress.progress(5)

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        log_text = ""

        for line in process.stdout:
            log_text += line
            log_box.text(log_text[-1500:])

            if "Loading dataset" in line:
                progress.progress(10)
                status.text("Loading dataset...")
            elif "Detected" in line:
                progress.progress(20)
                status.text("Detecting problem type...")
            elif "Starting Optuna tuning" in line:
                progress.progress(40)
                status.text("Running Optuna tuning...")
            elif "Best model" in line:
                progress.progress(80)
                status.text("Training best model...")
            elif "Metrics:" in line:
                progress.progress(95)
                status.text("Finalizing results...")

        process.wait()

        progress.progress(100)
        status.text("Training complete!")
        st.success("Training complete!")

        # 🔥 important
        st.rerun()

    # ==========================
    # SHOW RESULTS AFTER TRAIN
    # ==========================
    if os.path.exists("artifacts/results.json"):

        with open("artifacts/results.json") as f:
            res = json.load(f)

        st.subheader("🏆 Best Model")
        st.write(res["model"])

        st.subheader("📊 Metrics")
        st.json(res["metrics"])

    # ---- LEADERBOARD ----
    if os.path.exists("artifacts/leaderboard.csv"):
        st.subheader("📈 Model Leaderboard")
        lb = pd.read_csv("artifacts/leaderboard.csv")
        st.dataframe(lb)

    # ---- FEATURE IMPORTANCE ----
    if os.path.exists("artifacts/plots/feature_importance.png"):
        st.image("artifacts/plots/feature_importance.png", caption="Feature Importance")

    # ---- SHAP ----
    if os.path.exists("artifacts/shap/shap_summary.png"):
        st.image("artifacts/shap/shap_summary.png", caption="SHAP Summary")

    # ---- DIAGNOSTICS ----
    if os.path.exists("artifacts/preds.csv"):
        dfp = pd.read_csv("artifacts/preds.csv")

        st.subheader("🔍 Model Diagnostics")

        if len(dfp["y_true"].unique()) < 20:
            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(dfp["y_true"], dfp["y_pred"])
            fig, ax = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            st.pyplot(fig)
        else:
            fig, ax = plt.subplots()
            sns.scatterplot(x=dfp["y_true"], y=dfp["y_pred"], ax=ax)
            st.pyplot(fig)

    # ---- DOWNLOAD MODEL ----
    if os.path.exists("models/best_model.pkl"):
        with open("models/best_model.pkl", "rb") as f:
            st.download_button("⬇ Download Model", f, "best_model.pkl")


# ================================
# PREDICT TAB
# ================================
with tab2:

    st.subheader("Upload new CSV for prediction")

    pred_file = st.file_uploader("Prediction CSV", type=["csv"], key="pred")

    if st.button("Predict"):

        if pred_file is None:
            st.warning("Upload CSV")
            st.stop()

        path = "data/raw/predict.csv"
        with open(path, "wb") as f:
            f.write(pred_file.getvalue())

        from src.api.predict import predict_csv
        preds = predict_csv(path)

        df = pd.read_csv(path)
        df["prediction"] = preds

        st.dataframe(df.head())

        st.download_button(
            "Download predictions",
            df.to_csv(index=False),
            "predictions.csv"
        )
