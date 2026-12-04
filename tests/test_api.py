from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)

def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"

def test_valid_prediction():
    payload = {
        "customer_id": "CUST_00001",
        "tenure_months": 5.0,
        "monthly_charges": 95.0,
        "total_charges": 475.0,
        "support_calls": 4.0,
        "contract_length_months": 1.0,
        "usage_gb": 15.0,
        "plan_type": "Basic",
        "payment_method": "Electronic_Check",
        "region": "West",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["fallback_used"] is False

def test_missing_and_unseen_category_robustness():
    payload = {
        "customer_id": "CUST_EDGE_01",
        "tenure_months": None,
        "monthly_charges": None,
        "plan_type": "Unknown_VIP_Tier",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200

def test_malformed_schema_rejection():
    bad_payload = {"customer_id": "CUST_BAD", "tenure_months": -50}
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422
