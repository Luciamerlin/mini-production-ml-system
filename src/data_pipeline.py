import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

NUMERIC_COLS = ["tenure_months", "monthly_charges", "total_charges", "support_calls", "contract_length_months", "usage_gb"]
CATEGORICAL_COLS = ["plan_type", "payment_method", "region"]

def generate_telecom_churn_data(n_samples: int = 8000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 72, size=n_samples)
    monthly = rng.normal(72.0, 22.0, size=n_samples).clip(20.0, 150.0)
    total = (tenure * monthly + rng.normal(0, 45, size=n_samples)).clip(20.0, None)
    support_calls = rng.poisson(1.6, size=n_samples)
    contract_len = rng.choice([1, 12, 24], size=n_samples, p=[0.50, 0.30, 0.20])
    usage_gb = rng.gamma(4.0, 8.0, size=n_samples).round(2)
    plan_type = rng.choice(["Basic", "Standard", "Pro", "Enterprise"], size=n_samples, p=[0.35, 0.35, 0.20, 0.10])
    payment_method = rng.choice(["AutoPay_Bank", "Credit_Card", "Electronic_Check", "Mailed_Check"], size=n_samples, p=[0.30, 0.25, 0.30, 0.15])
    region = rng.choice(["South", "West", "North", "East"], size=n_samples)

    logit = (
        -1.8
        - 0.035 * tenure
        + 0.018 * monthly
        + 0.42 * support_calls
        - 0.055 * contract_len
        + np.where(payment_method == "Electronic_Check", 0.65, 0.0)
        + np.where(plan_type == "Basic", 0.30, -0.15)
        + rng.normal(0, 0.35, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churn = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:05d}" for i in range(n_samples)],
        "tenure_months": tenure.astype(float),
        "monthly_charges": monthly.round(2),
        "total_charges": total.round(2),
        "support_calls": support_calls.astype(float),
        "contract_length_months": contract_len.astype(float),
        "usage_gb": usage_gb,
        "plan_type": plan_type,
        "payment_method": payment_method,
        "region": region,
        "churn": churn,
    })

    for col in ["monthly_charges", "usage_gb", "payment_method"]:
        mask = rng.uniform(0, 1, size=n_samples) < 0.02
        df.loc[mask, col] = np.nan

    return df

def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ])

def load_and_split_data(random_state: int = 42):
    df = generate_telecom_churn_data(n_samples=8000, random_state=random_state)
    df.to_csv("data/telecom_churn.csv", index=False)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["churn"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
