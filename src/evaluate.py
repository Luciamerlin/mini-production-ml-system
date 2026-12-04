import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from src.data_pipeline import load_and_split_data

def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    exp_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)
    exp_counts = np.clip(exp_counts, 1e-6, None)
    act_counts = np.clip(act_counts, 1e-6, None)
    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))

def main():
    X_train, _, X_test, y_train, _, y_test = load_and_split_data(random_state=42)
    preprocessor = joblib.load("artifacts/preprocessor.joblib")
    dummy = joblib.load("artifacts/baseline_dummy.joblib")
    logreg = joblib.load("artifacts/baseline_logreg.joblib")
    lgbm = joblib.load("artifacts/churn_lgbm_model.joblib")
    with open("artifacts/model_metadata.json") as f:
        meta = json.load(f)
    thresh = meta["optimal_threshold"]

    X_test_proc = preprocessor.transform(X_test)

    results = []
    models = [
        ("Dummy Baseline (Majority)", dummy, 0.5),
        ("Logistic Regression (Balanced)", logreg, 0.5),
        ("LightGBM (Balanced + Tuned Thresh)", lgbm, thresh),
    ]

    for name, mdl, th in models:
        probs = mdl.predict_proba(X_test_proc)[:, 1]
        preds = (probs >= th).astype(int)
        results.append({
            "Model": name,
            "PR-AUC": round(average_precision_score(y_test, probs), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "F1-Macro": round(f1_score(y_test, preds, average="macro"), 4),
            "Churn Recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "Churn Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Accuracy": round(accuracy_score(y_test, preds), 4),
        })

    df_res = pd.DataFrame(results)
    print("\n=== HELD-OUT TEST SET EVALUATION (N = 1,200) ===")
    print(df_res.to_string(index=False))

    lgbm_probs = lgbm.predict_proba(X_test_proc)[:, 1]
    lgbm_preds = (lgbm_probs >= thresh).astype(int)
    cm = confusion_matrix(y_test, lgbm_preds)
    print("\nLightGBM Confusion Matrix (TN, FP / FN, TP):\n", cm)

    psi_val = compute_psi(X_train["monthly_charges"].dropna().values, X_test["monthly_charges"].dropna().values)
    print(f"\nBaseline PSI (Train vs Test monthly_charges): {psi_val:.5f} (< 0.10 = No Drift)")

if __name__ == "__main__":
    main()
