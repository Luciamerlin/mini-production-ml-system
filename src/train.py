import json
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_curve
from src.data_pipeline import load_and_split_data, build_preprocessor

def find_best_threshold(y_true, y_probs):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1s = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])

def main():
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(random_state=42)

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_val_proc = preprocessor.transform(X_val)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_proc, y_train)

    logreg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    logreg.fit(X_train_proc, y_train)

    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_train_proc, y_train)

    val_probs = lgbm.predict_proba(X_val_proc)[:, 1]
    optimal_threshold = find_best_threshold(y_val, val_probs)

    joblib.dump(preprocessor, "artifacts/preprocessor.joblib")
    joblib.dump(lgbm, "artifacts/churn_lgbm_model.joblib")
    joblib.dump(logreg, "artifacts/baseline_logreg.joblib")
    joblib.dump(dummy, "artifacts/baseline_dummy.joblib")

    metadata = {
        "optimal_threshold": round(optimal_threshold, 4),
        "default_prior_churn_rate": round(float(y_train.mean()), 4),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "test_samples": len(X_test),
        "feature_count_transformed": int(X_train_proc.shape[1]),
    }
    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training Complete. Metadata:", json.dumps(metadata, indent=2))

if __name__ == "__main__":
    main()
