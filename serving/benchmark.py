import time
import numpy as np
from fastapi.testclient import TestClient
from serving.app import app

def run_benchmark(n_requests: int = 300):
    client = TestClient(app)
    sample_payload = {
        "customer_id": "CUST_99999",
        "tenure_months": 8.0,
        "monthly_charges": 92.4,
        "total_charges": 739.2,
        "support_calls": 4.0,
        "contract_length_months": 1.0,
        "usage_gb": 19.5,
        "plan_type": "Basic",
        "payment_method": "Electronic_Check",
        "region": "South",
    }

    for _ in range(15):
        client.post("/predict", json=sample_payload)

    latencies_ms = []
    t_start = time.perf_counter()
    for i in range(n_requests):
        sample_payload["customer_id"] = f"CUST_{i:05d}"
        t0 = time.perf_counter()
        resp = client.post("/predict", json=sample_payload)
        assert resp.status_code == 200
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start

    arr = np.array(latencies_ms)
    print(f"\n=== API EMPIRICAL LATENCY BENCHMARK ({n_requests} Requests) ===")
    print(f"p50 (Median) Latency : {np.percentile(arr, 50):.3f} ms")
    print(f"p95 Latency          : {np.percentile(arr, 95):.3f} ms")
    print(f"p99 Latency          : {np.percentile(arr, 99):.3f} ms")
    print(f"Mean Latency         : {np.mean(arr):.3f} ms")
    print(f"Throughput           : {n_requests / total_sec:.1f} requests/sec")

if __name__ == "__main__":
    run_benchmark(300)
