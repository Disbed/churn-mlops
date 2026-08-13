import random
import statistics
import time

import requests

API_URL = "http://localhost:8000/predict"
NUM_REQUESTS = 200

BASE_PAYLOAD = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


def random_payload() -> dict:
    payload = dict(BASE_PAYLOAD)
    payload["tenure"] = random.randint(0, 72)
    payload["MonthlyCharges"] = round(random.uniform(18, 120), 2)
    payload["TotalCharges"] = round(payload["MonthlyCharges"] * max(payload["tenure"], 1), 2)
    return payload


def run_load_test(num_requests: int = NUM_REQUESTS):
    latencies = []
    errors = 0

    for _ in range(num_requests):
        payload = random_payload()
        start = time.time()
        try:
            response = requests.post(API_URL, json=payload, timeout=5)
            if response.status_code != 200:
                errors += 1
        except requests.RequestException:
            errors += 1
            continue
        latencies.append(time.time() - start)

    latencies.sort()
    avg = statistics.mean(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    maximum = max(latencies)

    print(f"Total de requisições: {num_requests}")
    print(f"Erros: {errors}")
    print(f"Tempo médio de resposta: {avg * 1000:.2f} ms")
    print(f"P95: {p95 * 1000:.2f} ms")
    print(f"Maior tempo observado: {maximum * 1000:.2f} ms")


if __name__ == "__main__":
    run_load_test()
