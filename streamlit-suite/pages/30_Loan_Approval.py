
import streamlit as st
import pandas as pd
import numpy as np
import os, pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

st.title("💳 Loan Approval - Classifier")
st.write("Use a pre-trained model (`models/loan_model.pkl`) or train a quick baseline from uploaded CSV.")

colA, colB = st.columns(2)
with colA:
    uploaded = st.file_uploader("Upload CSV (with target column)", type=["csv"], key="loan_csv")
with colB:
    target_col = st.text_input("Target column (e.g., `Approved` / `loan_status`)", value="Approved")

model = None
try:
    with open("models/loan_model.pkl", "rb") as f:
        model = pickle.load(f)
        st.success("Loaded pre-trained model from models/loan_model.pkl")
except Exception:
    st.info("No pre-trained model found. You can train a quick baseline below.")

if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.dataframe(data.head(50), use_container_width=True)

    if target_col in data.columns:
        y = data[target_col]
        X = data.drop(columns=[target_col])

        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
            ]
        )

        if st.button("Train Baseline RandomForest"):
            pipe = Pipeline([
                ("pre", pre),
                ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
            ])
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            acc = accuracy_score(y_te, preds)
            st.success(f"Baseline Accuracy: {acc:.3f}")
            st.text(classification_report(y_te, preds))
            if st.button("💾 Save Trained Model"):
                os.makedirs("models", exist_ok=True)
                with open("models/loan_model.pkl", "wb") as f:
                    pickle.dump(pipe, f)
                st.success("Saved to models/loan_model.pkl")

        st.subheader("Make a Prediction (row editor)")
        sample = X.head(1).to_dict(orient="records")[0] if len(X) else {}
        row = st.data_editor(sample, num_rows="dynamic")
        if st.button("Predict", type="primary"):
            if model is None:
                st.error("Load or train a model first.")
            else:
                df = pd.DataFrame(row)
                pred = model.predict(df)[0]
                proba = getattr(model, "predict_proba", lambda x: None)(df)
                st.success(f"Prediction: {pred}")
                if proba is not None:
                    st.write("Probabilities:", proba[0])
    else:
        st.error(f"Target column '{target_col}' not found.")
else:
    st.info("Upload labeled data to train/evaluate, or just load a pre-trained model.")
